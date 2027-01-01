# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

import os
from collections.abc import Callable
from math import pi
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

pytest.importorskip("qiskit")

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Instruction

from quport.architecture import MultiQPUArchitecture
from quport.config import MultiQPUConfig
from quport.distributed import DistributedProgram, split_into_qpus


@pytest.mark.parametrize("statement", ["break", "continue"])
def test_distributed_bundle_requires_a_loop_scope_for_jumps(
    tmp_path: Path, statement: str
) -> None:
    from qiskit.circuit import BreakLoopOp, ContinueLoopOp

    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    jump = {"break": BreakLoopOp, "continue": ContinueLoopOp}[statement]
    use_loop = QuantumCircuit(arch.n_phys, 1)
    for nested in (False, True):
        circuit = use_loop.copy_empty_like()
        if nested:
            body = QuantumCircuit(1)
            body.append(jump(1, 0), [0])
            circuit.if_test((circuit.clbits[0], True), body, [0], [])
        else:
            circuit.append(jump(1, 0), [0])
        with pytest.raises(ValueError, match="must appear inside a loop"):
            split_into_qpus(circuit, arch)
        with pytest.raises(ValueError, match="must appear inside a loop"):
            qasm3_text(circuit)
        with pytest.raises(ValueError, match="must appear inside a loop"):
            reassemble_distributed_program(use_loop, {0: circuit}, [], arch)

    with use_loop.for_loop(range(2)):
        with use_loop.if_test((use_loop.clbits[0], True)):
            getattr(use_loop, f"{statement}_loop")()
        use_loop.x(0)
    use_loop.cx(0, arch.block_of_qpu(1).compute[0])
    program = split_into_qpus(use_loop, arch)
    paths = write_distributed_program(program, tmp_path)
    assert f"\n    {statement};" in paths["qpu_0"].read_text(encoding="utf-8")

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit

    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(use_loop, local, program.remote_ops, arch)
    loop, _ = merged.data
    conditional, _ = loop.operation.blocks[0].data
    assert isinstance(conditional.operation.blocks[0].data[0].operation, jump)


def test_split_into_qpus_multiqubit_remote_op_is_deterministic() -> None:
    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    mapped = QuantumCircuit(arch.n_phys)
    mapped.ccx(0, 1, 2)

    program = split_into_qpus(mapped, arch)

    assert len(program.remote_ops) == 1
    remote = program.remote_ops[0]
    assert remote.qpu0 == 0
    assert remote.qpu1 == 1


def test_split_into_qpus_multiqubit_remote_op_prefers_q1_qubit_qpu() -> None:
    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    mapped = QuantumCircuit(arch.n_phys)
    # q0 -> QPU2, q1 -> QPU1, q2 -> QPU0
    mapped.ccx(4, 2, 0)

    program = split_into_qpus(mapped, arch)

    assert len(program.remote_ops) == 1
    remote = program.remote_ops[0]
    assert remote.q0_phys == 4
    assert remote.q1_phys == 2
    assert remote.qpu0 == 2
    assert remote.qpu1 == 1


def test_split_into_qpus_multiqubit_remote_op_fallback_when_q1_local() -> None:
    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    mapped = QuantumCircuit(arch.n_phys)
    # q0 and q1 are on QPU0; q2 is on QPU2.
    mapped.ccx(0, 1, 4)

    program = split_into_qpus(mapped, arch)

    assert len(program.remote_ops) == 1
    remote = program.remote_ops[0]
    assert remote.q0_phys == 0
    assert remote.q1_phys == 4
    assert remote.qpu0 == 0
    assert remote.qpu1 == 2


def test_split_into_qpus_multiqubit_remote_op_adds_barriers_to_participating_qpus() -> (
    None
):
    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    mapped = QuantumCircuit(arch.n_phys)
    # Spans all three QPUs under this configuration.
    mapped.ccx(0, 2, 4)

    program = split_into_qpus(mapped, arch)

    assert len(program.remote_ops) == 1

    expected_barrier_qubit = {0: 0, 1: 2, 2: 4}
    for qpu, phys in expected_barrier_qubit.items():
        local = program.local_circuits[qpu]
        assert local.count_ops().get("barrier", 0) == 1
        barrier_inst = next(
            inst for inst in local.data if inst.operation.name == "barrier"
        )
        assert [local.find_bit(q).index for q in barrier_inst.qubits] == [phys]


def test_split_into_qpus_multiqubit_barrier_is_not_remote_op() -> None:
    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    mapped = QuantumCircuit(arch.n_phys)
    mapped.barrier(0, 2, 4)

    program = split_into_qpus(mapped, arch)

    assert program.remote_ops == []
    expected_barrier_qubit = {0: 0, 1: 2, 2: 4}
    for qpu, phys in expected_barrier_qubit.items():
        local = program.local_circuits[qpu]
        assert local.count_ops().get("barrier", 0) == 1
        barrier_inst = next(
            inst for inst in local.data if inst.operation.name == "barrier"
        )
        assert [local.find_bit(q).index for q in barrier_inst.qubits] == [phys]


def test_split_into_qpus_global_barrier_is_supported() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    mapped = QuantumCircuit(arch.n_phys)
    mapped.barrier()

    program = split_into_qpus(mapped, arch)

    assert program.remote_ops == []
    for qpu in range(cfg.n_qpus):
        assert program.local_circuits[qpu].count_ops().get("barrier", 0) == 1


def test_split_into_qpus_multiqubit_remote_op_preserves_qpu_local_operand_order() -> (
    None
):
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    mapped = QuantumCircuit(arch.n_phys)
    # q0 and q2 on QPU0, q1 on QPU1
    mapped.ccx(0, 3, 1)

    program = split_into_qpus(mapped, arch)

    assert len(program.remote_ops) == 1
    q0_local = program.local_circuits[0]
    barrier_inst = next(
        inst for inst in q0_local.data if inst.operation.name == "barrier"
    )
    assert [q0_local.find_bit(q).index for q in barrier_inst.qubits] == [0, 1]


def test_split_into_qpus_puts_a_zero_qubit_instruction_in_one_program() -> None:
    """No QPU owns it, but it must run once: a copy per program ran it once
    per QPU, and reassembly then dropped every copy."""
    from qiskit.circuit import Instruction

    from quport.distributed import reassemble_distributed_program

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    mapped = QuantumCircuit(arch.n_phys)
    mapped.append(Instruction("global_sync", 0, 0, []), [], [])

    program = split_into_qpus(mapped, arch)

    assert program.remote_ops == []
    assert [
        program.local_circuits[qpu].count_ops().get("global_sync", 0)
        for qpu in range(cfg.n_qpus)
    ] == [1, 0]
    merged = reassemble_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch
    )
    assert merged.count_ops().get("global_sync", 0) == 1


def test_split_into_qpus_preserves_single_qpu_clbit_operations() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    mapped = QuantumCircuit(arch.n_phys, 2)
    mapped.measure(0, 1)

    program = split_into_qpus(mapped, arch)

    assert program.remote_ops == []
    qpu0 = program.local_circuits[0]
    assert qpu0.num_clbits == 2
    measure_inst = next(inst for inst in qpu0.data if inst.operation.name == "measure")
    assert [qpu0.find_bit(q).index for q in measure_inst.qubits] == [0]
    assert [qpu0.find_bit(c).index for c in measure_inst.clbits] == [1]
    assert program.local_circuits[1].count_ops().get("measure", 0) == 0


def test_split_into_qpus_keeps_a_zero_qubit_clbit_instruction_once() -> None:
    from qiskit.circuit import Instruction

    from quport.distributed import reassemble_distributed_program

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    mapped = QuantumCircuit(arch.n_phys, 2)
    mapped.append(Instruction("classical_sync", 0, 1, []), [], [mapped.clbits[1]])

    program = split_into_qpus(mapped, arch)

    assert program.remote_ops == []
    local = program.local_circuits[0]
    inst = next(i for i in local.data if i.operation.name == "classical_sync")
    assert [local.find_bit(c).index for c in inst.clbits] == [1]
    assert not program.local_circuits[1].data
    merged = reassemble_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch
    )
    assert [
        [merged.find_bit(c).index for c in i.clbits]
        for i in merged.data
        if i.operation.name == "classical_sync"
    ] == [[1]]


def test_split_into_qpus_remote_op_preserves_clbit_indices() -> None:
    from qiskit.circuit import Instruction

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    mapped = QuantumCircuit(arch.n_phys, 3)
    mapped.append(
        Instruction("remote_with_clbit", 2, 1, []),
        [mapped.qubits[0], mapped.qubits[2]],
        [mapped.clbits[2]],
    )

    program = split_into_qpus(mapped, arch)

    assert len(program.remote_ops) == 1
    remote = program.remote_ops[0]
    assert remote.qpu0 == 0
    assert remote.qpu1 == 1
    assert remote.clbits == (2,)


def test_split_into_qpus_multiqubit_remote_op_preserves_clbit_indices() -> None:
    from qiskit.circuit import Instruction

    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    mapped = QuantumCircuit(arch.n_phys, 4)
    mapped.append(
        Instruction("remote_multi_with_clbit", 3, 2, []),
        [mapped.qubits[0], mapped.qubits[2], mapped.qubits[4]],
        [mapped.clbits[1], mapped.clbits[3]],
    )

    program = split_into_qpus(mapped, arch)

    assert len(program.remote_ops) == 1
    remote = program.remote_ops[0]
    assert remote.qpu0 == 0
    assert remote.qpu1 == 1
    assert remote.clbits == (1, 3)


@pytest.mark.parametrize(
    ("bad_decay", "message"),
    [
        (0.0, "decay must be within"),
        (-0.5, "decay must be within"),
        (1.01, "decay must be within"),
        (float("nan"), "decay must be finite"),
        (float("inf"), "decay must be finite"),
        (float("-inf"), "decay must be finite"),
        (True, "decay must be numeric, not boolean"),
        (None, "decay must be numeric"),
        (object(), "decay must be numeric"),
    ],
)
def test_temporal_twoq_weights_reject_invalid_decay(
    bad_decay: object, message: str
) -> None:
    from quport.interaction import extract_temporal_twoq_weights

    qc = QuantumCircuit(2)
    qc.cx(0, 1)

    with pytest.raises(ValueError, match=message):
        extract_temporal_twoq_weights(qc, decay=bad_decay)


def test_temporal_twoq_weights_decay_one_matches_uniform_count() -> None:
    from quport.interaction import extract_temporal_twoq_weights

    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.cz(0, 1)

    assert extract_temporal_twoq_weights(qc, decay=1.0) == {(0, 1): 2.0}


def test_temporal_twoq_weights_accumulates_undirected_decayed_weights() -> None:
    from quport.interaction import extract_temporal_twoq_weights

    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.cx(1, 0)
    qc.cz(0, 1)

    assert extract_temporal_twoq_weights(qc, decay=0.5) == {(0, 1): 1.75}


def test_validate_temporal_decay_uses_custom_label() -> None:
    from quport.interaction import validate_temporal_decay

    assert validate_temporal_decay("0.25", label="temporal_decay") == 0.25
    with pytest.raises(ValueError, match="temporal_decay must be within"):
        validate_temporal_decay(2.0, label="temporal_decay")


def test_compile_distributed_rejects_invalid_temporal_decay_for_tpccap() -> None:
    from quport.compiler import compile_distributed

    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        intra_topology="clique",
        inter_topology="switch",
    )
    qc = QuantumCircuit(2)
    qc.cx(0, 1)

    with pytest.raises(ValueError, match="temporal_decay must be within"):
        compile_distributed(qc, cfg, strategy="tpccap", temporal_decay=1.1)


def test_compile_distributed_validates_strategy_before_temporal_decay() -> None:
    from quport.compiler import compile_distributed

    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
    )
    qc = QuantumCircuit(2)

    with pytest.raises(ValueError, match="Unknown strategy"):
        compile_distributed(qc, cfg, strategy="invalid", temporal_decay=1.1)


def test_compile_distributed_ignores_temporal_decay_for_non_tpccap_strategies() -> None:
    from quport.compiler import compile_distributed

    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        intra_topology="clique",
        inter_topology="switch",
    )
    qc = QuantumCircuit(2)
    qc.cx(0, 1)

    # Non-TPCCAP strategies always use uniform interaction weights and should not
    # validate temporal_decay at all.
    result = compile_distributed(qc, cfg, strategy="balanced", temporal_decay=1.1)
    assert result.strategy == "balanced"


def test_compile_distributed_rejects_circuit_larger_than_physical_capacity() -> None:
    from quport.compiler import compile_distributed

    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        inter_topology="switch",
    )
    qc = QuantumCircuit(2)

    with pytest.raises(ValueError, match="exceed physical qubits"):
        compile_distributed(qc, cfg, strategy="balanced")


def test_compile_distributed_exposes_schedule_plan_matching_summary() -> None:
    from quport.compiler import compile_distributed

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        intra_topology="clique",
        inter_topology="switch",
    )
    qc = QuantumCircuit(2)
    qc.cx(0, 1)

    result = compile_distributed(qc, cfg, strategy="balanced", seed=0)

    assert result.schedule_plan.summary == result.schedule
    assert result.schedule_plan.summary.remote_ops == len(result.program.remote_ops)
    assert len(result.schedule_plan.layers) == result.schedule.layers


def test_remote_op_to_dict_is_json_safe_for_symbolic_and_complex_params() -> None:
    import json

    from qiskit.circuit import Parameter

    from quport.distributed import RemoteOp

    theta = Parameter("θ")
    remote = RemoteOp(
        name="remote_parametric",
        q0_phys=0,
        q1_phys=2,
        qpu0=0,
        qpu1=1,
        params=(theta, theta + 1, 1.25, 2 + 3j, ("nested", theta)),
        clbits=(1, 3),
        index=7,
    )

    payload = remote.to_dict()

    json.dumps(payload)
    assert payload["name"] == "remote_parametric"
    assert payload["params"][0] == {"type": "Parameter", "repr": "θ"}
    assert payload["params"][2] == 1.25
    assert payload["params"][3] == {"type": "complex", "real": 2.0, "imag": 3.0}
    assert payload["params"][4][0] == "nested"
    assert payload["clbits"] == [1, 3]


def test_distributed_program_remote_ops_payload_and_writer_are_json_safe(
    tmp_path: Path,
) -> None:
    import json

    from qiskit.circuit import Parameter

    from quport.distributed import write_remote_ops_json

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)
    theta = Parameter("theta")
    mapped = QuantumCircuit(arch.n_phys)
    mapped.crx(theta, 0, 2)

    program = split_into_qpus(mapped, arch)
    payload = program.remote_ops_payload()
    out = tmp_path / "remote_ops.json"
    write_remote_ops_json(program.remote_ops, out)

    assert json.loads(json.dumps(payload)) == json.loads(
        out.read_text(encoding="utf-8")
    )
    assert payload[0]["name"] == "crx"
    assert payload[0]["params"] == [{"type": "Parameter", "repr": "theta"}]


def test_remote_op_to_dict_encodes_nonfinite_bytes_sets_and_mapping_collisions() -> (
    None
):
    import json
    import math

    from quport.distributed import RemoteOp

    remote = RemoteOp(
        name="remote_edge_params",
        q0_phys=0,
        q1_phys=1,
        qpu0=0,
        qpu1=1,
        params=(
            float("nan"),
            float("inf"),
            complex(float("-inf"), math.nan),
            b"abc",
            {"1": "string-key", 1: "integer-key"},
            {3, 1, 2},
        ),
        clbits=(),
        index=0,
    )

    payload = remote.to_dict()
    encoded = json.dumps(payload, allow_nan=False)

    assert "NaN" not in encoded
    assert payload["params"][0] == {"type": "float", "value": "nan"}
    assert payload["params"][1] == {"type": "float", "value": "inf"}
    assert payload["params"][2] == {
        "type": "complex",
        "real": {"type": "float", "value": "-inf"},
        "imag": {"type": "float", "value": "nan"},
    }
    assert payload["params"][3] == {
        "type": "bytes",
        "encoding": "base64",
        "data": "YWJj",
    }
    assert payload["params"][4] == {
        "type": "mapping",
        "entries": [["1", "string-key"], [1, "integer-key"]],
    }
    assert payload["params"][5] == {"type": "set", "items": [1, 2, 3]}


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("name", "", "remote operation name must be a non-empty string"),
        ("q0_phys", -1, "q0_phys must be non-negative"),
        ("q1_phys", True, "q1_phys must be an integer"),
        ("q1_phys", 0, "physical qubits must be distinct"),
        ("qpu0", 1.5, "qpu0 must be an integer"),
        ("qpu1", -1, "qpu1 must be non-negative"),
        ("qpu1", 0, "QPUs must be distinct"),
        ("params", None, "params must be a sequence"),
        ("params", "not-a-sequence", "params must be a sequence"),
        ("clbits", None, "clbits must be a sequence"),
        ("clbits", (False,), "clbit index must be an integer"),
        ("index", -1, "index must be non-negative"),
    ],
)
def test_remote_op_to_dict_rejects_invalid_manifest_fields(
    field: str,
    value: object,
    message: str,
) -> None:
    from quport.distributed import RemoteOp

    kwargs: dict[str, object] = {
        "name": "remote",
        "q0_phys": 0,
        "q1_phys": 1,
        "qpu0": 0,
        "qpu1": 1,
        "params": (),
        "clbits": (),
        "index": 0,
    }
    kwargs[field] = value

    with pytest.raises(ValueError, match=message):
        RemoteOp(**kwargs).to_dict()  # type: ignore[arg-type]


def test_remote_op_to_dict_rejects_cyclic_parameter_containers() -> None:
    from quport.distributed import RemoteOp

    cyclic: list[object] = []
    cyclic.append(cyclic)
    remote = RemoteOp(
        name="remote_cyclic",
        q0_phys=0,
        q1_phys=1,
        qpu0=0,
        qpu1=1,
        params=(cyclic,),
        clbits=(),
        index=0,
    )

    with pytest.raises(ValueError, match="parameters cannot contain cycles"):
        remote.to_dict()


def test_write_remote_ops_json_creates_parent_directories(tmp_path: Path) -> None:
    import json

    from quport.distributed import RemoteOp, write_remote_ops_json

    out = tmp_path / "nested" / "remote_ops.json"
    remote = RemoteOp(
        name="remote",
        q0_phys=0,
        q1_phys=1,
        qpu0=0,
        qpu1=1,
        params=(),
        clbits=(),
        index=0,
    )

    write_remote_ops_json((remote,), out)

    assert json.loads(out.read_text(encoding="utf-8")) == [remote.to_dict()]


def test_write_remote_ops_json_accepts_generators_and_rejects_bad_entries(
    tmp_path: Path,
) -> None:
    from quport.distributed import RemoteOp, write_remote_ops_json

    remote = RemoteOp(
        name="remote",
        q0_phys=0,
        q1_phys=1,
        qpu0=0,
        qpu1=1,
        params=(),
        clbits=(),
        index=0,
    )
    write_remote_ops_json((op for op in (remote,)), tmp_path / "ops.json")

    with pytest.raises(ValueError, match=r"remote_ops\[0\] must be a RemoteOp"):
        write_remote_ops_json((object(),), tmp_path / "bad.json")  # type: ignore[arg-type]


def test_write_distributed_program_exports_qasm_and_remote_manifest(
    tmp_path: Path,
) -> None:
    import json

    from quport.distributed import write_distributed_program

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.cx(0, 1)

    program = split_into_qpus(mapped, arch)
    written = write_distributed_program(program, tmp_path / "bundle")

    assert set(written) == {"qpu_0", "qpu_1", "remote_ops"}
    assert "OPENQASM" in written["qpu_0"].read_text(encoding="utf-8")
    assert "h" in written["qpu_0"].read_text(encoding="utf-8")
    assert "OPENQASM" in written["qpu_1"].read_text(encoding="utf-8")
    payload = json.loads(written["remote_ops"].read_text(encoding="utf-8"))
    assert payload == [program.remote_ops[0].to_dict()]


@pytest.mark.parametrize("records_operands", [False, True])
def test_bundle_recovers_legacy_marker_positions_before_export(
    tmp_path: Path, records_operands: bool
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.quantum_info import Operator

    from quport.distributed import (
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(3, 1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.x(4)
    mapped.barrier(0, 4)
    mapped.barrier(2)
    mapped.barrier(2)
    mapped.ccx(4, 0, 2)
    mapped.cx(0, 4)
    program = split_into_qpus(mapped, arch)
    wide, narrow = program.remote_ops
    wide_operands = wide.operands if records_operands else ()
    legacy_wide = replace(wide, qpu0_marker=None, operands=wide_operands, markers=())
    legacy_narrow = replace(
        narrow, qpu0_marker=None, qpu1_marker=None, operands=(), markers=()
    )
    program.remote_ops[:] = [legacy_wide, legacy_narrow]

    files = write_distributed_program(program, tmp_path)
    records = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert records == [
        replace(wide, operands=wide_operands).to_dict(),
        replace(narrow, operands=()).to_dict(),
    ]
    assert program.remote_ops[0] is legacy_wide
    assert program.remote_ops[1] is legacy_narrow
    # The OpenQASM files have no labels, so only the written positions can
    # identify the barriers when reconstructing the circuit.
    local = {
        qpu: qasm3.loads(files[f"qpu_{qpu}"].read_text(encoding="utf-8"))
        for qpu in program.local_circuits
    }
    saved_ops = [
        replace(
            op,
            qpu0_marker=record["qpu0_marker"],
            qpu1_marker=record["qpu1_marker"],
            markers=tuple((m["qpu"], m["marker"]) for m in record["markers"]),
        )
        for op, record in zip(program.remote_ops, records, strict=True)
    ]
    for reference in (mapped, qasm3.loads(qasm3.dumps(mapped))):
        restored = reassemble_distributed_program(reference, local, saved_ops, arch)
        assert Operator(restored).equiv(Operator(mapped))
    rewritten = write_distributed_program(
        DistributedProgram(local, saved_ops), tmp_path / "resaved"
    )
    assert json.loads(rewritten["remote_ops"].read_text(encoding="utf-8")) == records


def test_bundle_refuses_an_extra_legacy_marker_for_a_two_wire_gate(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    from quport.distributed import remote_barrier_label, write_distributed_program

    arch = _wide_gate_arch(3, 1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 2)
    program = split_into_qpus(mapped, arch)
    (op,) = program.remote_ops
    program.remote_ops[:] = [replace(op, operands=(), markers=())]
    program.local_circuits[2].barrier(4, label=remote_barrier_label(0))
    path = tmp_path / "bundle"
    with pytest.raises(ValueError, match="marker labels on unlisted QPUs"):
        write_distributed_program(program, path)
    assert not path.exists()


def test_bundle_refuses_qubit_declarations_that_change_physical_indices(
    tmp_path: Path,
) -> None:
    from qiskit.circuit import Qubit

    from quport.distributed import (
        qasm3_text,
        remote_barrier_label,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, arch.block_of_qpu(1).compute[0])
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path)
    before = {path: path.read_bytes() for path in files.values()}

    register = QuantumRegister(arch.n_phys - 1, "r")
    circuit = QuantumCircuit()
    circuit.add_bits([register[0], Qubit(), *register[1:]])
    circuit.add_register(register)
    circuit.barrier(register[0], label=remote_barrier_label(0))
    program.local_circuits[0] = circuit

    # A single register declaration would place these register bits together,
    # shifting the loose qubit out of its physical position.
    with pytest.raises(ValueError, match="change the physical qubit indices"):
        qasm3_text(circuit)
    with pytest.raises(ValueError, match="change the physical qubit indices .* QPU 0"):
        write_distributed_program(program, tmp_path)
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("wires", ["loose", "registered", "mixed"])
def test_qasm_declarations_preserve_physical_positions(
    tmp_path: Path, wires: str
) -> None:
    from qiskit.circuit import Qubit
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    mapped = QuantumCircuit()
    if wires == "loose":
        mapped.add_bits([Qubit() for _ in range(4)])
    elif wires == "registered":
        mapped.add_register(QuantumRegister(2, "left"), QuantumRegister(2, "right"))
    else:
        mapped.add_register(QuantumRegister(1, "left"))
        mapped.add_bits([Qubit()])
        mapped.add_register(QuantumRegister(1, "right"))
        mapped.add_bits([Qubit()])
    mapped.x(0)
    mapped.h(1)
    mapped.cx(3, 0)
    mapped.crz(0.375, 1, 2)
    mapped.ry(0.125, 2)

    arch = _wide_gate_arch(2, 1)
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    loaded = _load_qasm_circuit(path)

    def registers(circuit: QuantumCircuit) -> list[tuple[str, list[int]]]:
        return [
            (register.name, [circuit.find_bit(bit).index for bit in register])
            for register in circuit.qregs
        ]

    assert registers(loaded) == registers(mapped)
    assert Operator(loaded) == Operator(mapped)
    program = split_into_qpus(mapped, arch)
    for qpu, local in program.local_circuits.items():
        program.local_circuits[qpu] = mapped.copy_empty_like().compose(local)
    files = write_distributed_program(program, tmp_path / "bundle")
    saved = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    actual = reassemble_distributed_program(loaded, saved, program.remote_ops, arch)
    assert Operator(actual) == Operator(mapped)

    mapped.add_register(ClassicalRegister(1, "flag"))
    with mapped.if_test((mapped.clbits[0], True)):
        mapped.cx(3, 0)
        mapped.h(2)
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    program = split_into_qpus(mapped, arch)
    merged = reassemble_distributed_program(
        loaded, program.local_circuits, program.remote_ops, arch
    )
    scope = merged.data[-1]
    (body,) = scope.operation.blocks
    positions = dict(zip(body.qubits, scope.qubits, strict=True))
    assert [
        tuple(merged.find_bit(positions[bit]).index for bit in item.qubits)
        for item in body.data
    ] == [(3, 0), (2,)]


def test_mixed_classical_declarations_remain_compatible_with_earlier_bundles(
    tmp_path: Path,
) -> None:
    from qiskit.circuit import Clbit
    from qiskit.circuit.classical import expr

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 1)
    flag = ClassicalRegister(1, "flag")
    loose = Clbit()
    mapped = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), flag)
    mapped.add_bits([loose])
    mapped.x(0)
    mapped.measure(0, flag[0])
    mapped.measure(1, loose)
    path = tmp_path / "program.qasm"

    def load(source: str) -> QuantumCircuit:
        path.write_text(source, encoding="utf-8")
        return _load_qasm_circuit(path)

    def earlier_and_current(circuit: QuantumCircuit) -> list[QuantumCircuit]:
        source = qasm3_text(circuit)
        lines = source.splitlines()
        registered = lines.index("bit[1] flag;")
        bare = lines.index("bit _bit1;")
        assert registered < bare
        lines[registered], lines[bare] = lines[bare], lines[registered]
        return [load("\n".join(lines)), load(source)]

    stored = mapped.copy()
    stored.store(loose, expr.logic_not(flag[0]))
    before, after = earlier_and_current(stored)
    assert before.find_bit(before.data[-1].operation.lvalue.var).index == 0
    assert after.find_bit(after.data[-1].operation.lvalue.var).index == 1

    with mapped.if_test(expr.logic_and(flag[0], loose)):
        mapped.cx(0, arch.block_of_qpu(1).compute[0])
    program = split_into_qpus(mapped, arch)
    control = program.remote_ops[0].control
    assert control is not None
    assert dict(control["source_clbits"]) == {0: 1, 1: 0}
    saved = {
        qpu: earlier_and_current(local) for qpu, local in program.local_circuits.items()
    }
    for reference, expected in zip(earlier_and_current(mapped), [1, 0], strict=True):
        for version in range(2):
            merged = reassemble_distributed_program(
                reference,
                {qpu: versions[version] for qpu, versions in saved.items()},
                program.remote_ops,
                arch,
            )
            assert [
                merged.find_bit(item.clbits[0]).index
                for item in merged.data
                if item.operation.name == "measure"
            ] == [expected, 1 - expected]


@pytest.mark.parametrize("interleaved", [False, True])
def test_classical_declarations_retain_legacy_order_when_needed(
    tmp_path: Path, interleaved: bool
) -> None:
    from qiskit.circuit import Clbit

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 1)
    first, second = ClassicalRegister(2, "rx"), ClassicalRegister(1, "ry")
    loose = Clbit()
    mapped = QuantumCircuit(arch.n_phys)
    mapped.add_bits(
        [first[0], loose, first[1], second[0]]
        if interleaved
        else [second[0], loose, *first]
    )
    mapped.add_register(first, second)
    mapped.measure(0, first[0])
    mapped.measure(1, second[0])
    program = split_into_qpus(mapped, arch)
    saved = {}
    for qpu, local in program.local_circuits.items():
        path = tmp_path / f"qpu_{qpu}.qasm"
        source = qasm3_text(local)
        assert [
            line.split()[0] for line in source.splitlines() if line.startswith("bit")
        ] == ["bit", "bit[2]", "bit[1]"]
        path.write_text(source, encoding="utf-8")
        saved[qpu] = _load_qasm_circuit(path)

    merged = reassemble_distributed_program(mapped, saved, [], arch)
    assert [item.clbits for item in merged.data] == [(first[0],), (second[0],)]


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("header", float("nan")),
        ("scalar", float("inf")),
        ("gate", float("-inf")),
        ("delay", float("inf")),
        ("compound duration", float("nan")),
        ("box", float("inf")),
    ],
)
def test_bundle_rejects_nonfinite_openqasm_values_before_publication(
    tmp_path: Path, kind: str, value: float
) -> None:
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.distributed import qasm3_text, write_distributed_program

    previous = QuantumCircuit(1)
    previous.x(0)
    write_distributed_program(DistributedProgram({0: previous}, []), tmp_path)
    contents = {file.name: file.read_bytes() for file in tmp_path.iterdir()}

    invalid = QuantumCircuit(1)
    if kind == "header":
        invalid.global_phase = value
    elif kind == "scalar":
        invalid.append(GlobalPhaseGate(value), [])
    elif kind == "gate":
        invalid.rx(value, 0)
    elif kind == "delay":
        invalid.delay(value, 0, unit="ns")
    elif kind == "compound duration":
        invalid.delay(expr.mul(Duration.ns(1.0), value), 0, unit="expr")
    else:
        with invalid.box(duration=value, unit="ns"):
            invalid.h(0)

    with pytest.raises(ValueError, match="must be a finite real value in OpenQASM 3"):
        qasm3_text(invalid)
    with pytest.raises(ValueError, match="must be a finite real value in OpenQASM 3"):
        write_distributed_program(DistributedProgram({0: invalid}, []), tmp_path)
    assert {file.name: file.read_bytes() for file in tmp_path.iterdir()} == contents


def test_write_distributed_program_can_skip_empty_local_circuits(
    tmp_path: Path,
) -> None:
    from quport.distributed import write_distributed_program

    program = DistributedProgram(
        local_circuits={0: QuantumCircuit(1), 1: QuantumCircuit(1)}, remote_ops=[]
    )
    program.local_circuits[0].x(0)

    written = write_distributed_program(
        program, tmp_path / "bundle", include_empty_circuits=False
    )

    assert set(written) == {"qpu_0", "remote_ops"}
    assert not (tmp_path / "bundle" / "qpu_1.qasm").exists()


def test_sparse_bundle_keeps_empty_programs_with_routing_layouts(
    tmp_path: Path,
) -> None:
    from qiskit import transpile
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        _local_routing_permutation,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=4, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.swap(0, 1)
    mapped.h(3)
    program = split_into_qpus(mapped, arch)
    local = program.local_circuits
    identity = list(range(arch.n_phys))
    local[0] = transpile(local[0], basis_gates=["u", "cx"], optimization_level=2)
    assert not local[0].data
    assert local[0].layout is not None
    assert local[0].layout.initial_index_layout() == identity
    assert local[0].layout.final_index_layout() == [1, 0, *identity[2:]]

    # An idle QPU may also have a sidecar permutation that is canceled by
    # its initial placement. Keep both endpoints even when they coincide.
    placed = [*identity[:4], 5, 4, *identity[6:]]
    local[2] = transpile(local[2], initial_layout=placed, optimization_level=0)
    local[3] = transpile(local[3], initial_layout=identity, optimization_level=0)
    assert not local[2].data and not local[3].data
    permutation = _local_routing_permutation(local, arch)
    assert permutation == [1, 0, 2, 3, 5, 4, 6, 7]
    expected = Operator(mapped)
    live = reassemble_distributed_program(mapped, local, [], arch)
    assert Operator(live).equiv(expected)

    full = write_distributed_program(program, tmp_path)
    sparse = write_distributed_program(program, tmp_path, include_empty_circuits=False)
    assert set(sparse) == {"qpu_0", "qpu_1", "qpu_2", "remote_ops"}
    assert not full["qpu_3"].exists()

    def load(files: dict[str, Path]) -> dict[int, QuantumCircuit]:
        return {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1, 2)}

    saved = load(sparse)
    assert not saved[0].data and not saved[2].data
    rewritten = write_distributed_program(
        DistributedProgram(saved, []), tmp_path, include_empty_circuits=False
    )
    assert rewritten == sparse

    for circuits in (saved, load(rewritten)):
        for declared in (None, permutation):
            restored = reassemble_distributed_program(
                mapped, circuits, [], arch, routing_permutation=declared
            )
            assert Operator(restored).equiv(expected)

    # An older sparse bundle may have omitted a final-only layout program.
    legacy = {qpu: circuit for qpu, circuit in saved.items() if qpu != 0}
    restored_legacy = reassemble_distributed_program(
        mapped, legacy, [], arch, routing_permutation=permutation
    )
    assert Operator(restored_legacy).equiv(expected)


@pytest.mark.parametrize(
    ("program", "include_empty", "message"),
    [
        (object(), True, "program must be a DistributedProgram"),
        (
            DistributedProgram(local_circuits={}, remote_ops=[]),
            1,
            "include_empty_circuits must be a boolean",
        ),
        (
            DistributedProgram(local_circuits={True: QuantumCircuit(1)}, remote_ops=[]),
            True,
            "local circuit QPU id must be an integer",
        ),
        (
            DistributedProgram(local_circuits={0: object()}, remote_ops=[]),
            True,
            r"local_circuits\[0\] must be a QuantumCircuit",
        ),
    ],
)
def test_write_distributed_program_rejects_invalid_inputs(
    tmp_path: Path, program: object, include_empty: object, message: str
) -> None:
    from quport.distributed import write_distributed_program

    with pytest.raises(ValueError, match=message):
        write_distributed_program(
            cast(Any, program),
            tmp_path / "bundle",
            include_empty_circuits=cast(Any, include_empty),
        )


def test_write_distributed_program_accepts_existing_directory_and_pathlike(
    tmp_path: Path,
) -> None:
    from quport.distributed import write_distributed_program

    out_dir = tmp_path / "bundle"
    out_dir.mkdir()
    program = DistributedProgram(local_circuits={0: QuantumCircuit(1)}, remote_ops=[])

    written = write_distributed_program(program, out_dir)

    assert written["qpu_0"] == out_dir / "qpu_0.qasm"
    assert written["remote_ops"] == out_dir / "remote_ops.json"


def test_write_distributed_program_validates_entries_before_sorting_or_writing(
    tmp_path: Path,
) -> None:
    from quport.distributed import write_distributed_program

    program = DistributedProgram(
        local_circuits={"bad": QuantumCircuit(1), 0: QuantumCircuit(1)},  # type: ignore[dict-item]
        remote_ops=[],
    )

    with pytest.raises(ValueError, match="local circuit QPU id must be an integer"):
        write_distributed_program(program, tmp_path / "bundle")

    assert not (tmp_path / "bundle" / "qpu_0.qasm").exists()


@pytest.mark.parametrize(
    ("path", "message"),
    [
        (123, "path must be a filesystem path"),
        (None, "path must be a filesystem path"),
    ],
)
def test_write_distributed_program_rejects_non_path_outputs(
    tmp_path: Path, path: object, message: str
) -> None:
    from quport.distributed import write_distributed_program

    program = DistributedProgram(local_circuits={0: QuantumCircuit(1)}, remote_ops=[])

    with pytest.raises(ValueError, match=message):
        write_distributed_program(program, path)  # type: ignore[arg-type]


def test_write_distributed_program_rejects_output_file_path(tmp_path: Path) -> None:
    from quport.distributed import write_distributed_program

    out_file = tmp_path / "not_a_directory"
    out_file.write_text("already here", encoding="utf-8")
    program = DistributedProgram(local_circuits={0: QuantumCircuit(1)}, remote_ops=[])

    with pytest.raises(ValueError, match="path must be a directory"):
        write_distributed_program(program, out_file)


@pytest.mark.parametrize("path", [123, None])
def test_write_remote_ops_json_rejects_non_path_outputs(path: object) -> None:
    from quport.distributed import write_remote_ops_json

    with pytest.raises(ValueError, match="path must be a filesystem path"):
        write_remote_ops_json([], path)  # type: ignore[arg-type]


def test_write_distributed_program_is_exported_from_package() -> None:
    import quport
    from quport.distributed import write_distributed_program

    assert quport.write_distributed_program is write_distributed_program


@pytest.mark.parametrize(
    ("seed", "message"),
    [
        (-1, "seed must be non-negative"),
        (True, "seed must be a non-negative integer"),
        (1.5, "seed must be a non-negative integer"),
    ],
)
def test_compile_distributed_rejects_invalid_seed(seed: object, message: str) -> None:
    from quport.compiler import compile_distributed

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    qc = QuantumCircuit(1)

    with pytest.raises(ValueError, match=message):
        compile_distributed(qc, cfg, seed=cast(Any, seed))


@pytest.mark.parametrize("strategy", ["balanced", "cluster", "tpccap", "tpccap_sa"])
def test_compile_distributed_completes_for_every_supported_strategy(
    strategy: str,
) -> None:
    """Every advertised strategy must produce a consistent distributed program.

    ``tpccap_sa`` is both the ``compile_distributed`` default and the
    ``compile-dist`` CLI default, so each strategy needs an end-to-end run
    rather than only the argument-validation paths.
    """
    from quport.architecture import MultiQPUArchitecture
    from quport.compiler import compile_distributed
    from quport.metrics import compute_metrics

    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)
    qc = QuantumCircuit(6)
    for control in range(5):
        qc.cx(control, control + 1)
    qc.cx(0, 5)
    qc.cx(1, 4)

    result = compile_distributed(qc, cfg, strategy=strategy, seed=11)

    assert result.strategy == strategy
    assert len(result.partition) == qc.num_qubits
    loads = [result.partition.count(qpu) for qpu in range(cfg.n_qpus)]
    assert max(loads) <= cfg.capacity_per_qpu()
    assert all(0 <= qpu < cfg.n_qpus for qpu in result.partition)

    # One local program per QPU, and remote-op counts agree across every view.
    assert set(result.local_routed) == set(range(cfg.n_qpus))
    assert set(result.program.local_circuits) == set(range(cfg.n_qpus))
    remote_ops = len(result.program.remote_ops)
    assert compute_metrics(result.physical_circuit, arch).remote_2q == remote_ops
    assert result.schedule.remote_ops == remote_ops
    assert result.schedule_plan.summary == result.schedule

    # Diagnostics are reported exactly for the strategies that compute them.
    assert (result.partition_diagnostics is not None) == (
        strategy in ("tpccap", "tpccap_sa")
    )
    assert (result.anneal_diagnostics is not None) == (strategy == "tpccap_sa")


@pytest.mark.parametrize("strategy", ["balanced", "cluster", "tpccap", "tpccap_sa"])
def test_compile_distributed_keeps_local_programs_inside_their_qpu_block(
    strategy: str,
) -> None:
    """Local routing must never place an operation on another QPU's qubits."""
    from quport.architecture import MultiQPUArchitecture
    from quport.compiler import compile_distributed

    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)
    qc = QuantumCircuit(7)
    for control in range(6):
        qc.cx(control, control + 1)

    result = compile_distributed(qc, cfg, strategy=strategy, seed=5)

    for qpu_id, circuit in result.local_routed.items():
        block = arch.block_of_qpu(qpu_id)
        allowed = set(block.compute + block.comm)
        index = {qubit: position for position, qubit in enumerate(circuit.qubits)}
        for instruction in circuit.data:
            if getattr(instruction.operation, "_directive", False):
                continue
            for qubit in instruction.qubits:
                assert index[qubit] in allowed


def test_split_preserves_source_classical_registers() -> None:
    """Local circuits must carry the source circuit's clbits and registers.

    Building them with a fresh anonymous register leaves register-valued
    conditions pointing at a register the local circuit does not contain.
    """
    from qiskit.circuit import Clbit

    from quport.distributed import split_into_qpus

    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=2,
            compute_qubits_per_qpu=2,
            comm_qubits_per_qpu=1,
            intra_topology="clique",
            inter_topology="switch",
        )
    )
    first = ClassicalRegister(2, "alpha")
    second = ClassicalRegister(3, "beta")
    circuit = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), first, second)
    circuit.add_bits([Clbit(), Clbit()])  # loose clbits outside any register
    circuit.h(0)
    circuit.measure(0, first[0])

    program = split_into_qpus(circuit, arch)

    for local in program.local_circuits.values():
        assert list(local.clbits) == list(circuit.clbits)
        assert [reg.name for reg in local.cregs] == ["alpha", "beta"]
        assert local.num_qubits == arch.n_phys


def test_split_handles_conditional_blocks_without_dangling_registers() -> None:
    """An `if_else` inside one QPU must survive splitting, DAG conversion and export."""
    from qiskit import qasm3
    from qiskit.converters import circuit_to_dag

    from quport.distributed import split_into_qpus

    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=2,
            compute_qubits_per_qpu=2,
            comm_qubits_per_qpu=1,
            intra_topology="clique",
            inter_topology="switch",
        )
    )
    creg = ClassicalRegister(1, "c0")
    circuit = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), creg)
    circuit.h(0)
    circuit.measure(0, 0)
    with circuit.if_test((creg, 1)):
        circuit.cx(0, 1)  # both operands live in QPU 0

    program = split_into_qpus(circuit, arch)

    assert program.remote_ops == []
    assert program.local_circuits[0].count_ops()["if_else"] == 1
    for local in program.local_circuits.values():
        circuit_to_dag(local)  # panics on a dangling register reference
        qasm3.dumps(local)


def test_compile_distributed_accepts_circuits_with_control_flow() -> None:
    from qiskit import qasm3

    from quport.compiler import compile_distributed

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology="clique",
        inter_topology="switch",
        optimization_level=0,
    )
    creg = ClassicalRegister(1, "c0")
    circuit = QuantumCircuit(QuantumRegister(4, "q"), creg)
    circuit.h(0)
    circuit.measure(0, 0)
    with circuit.if_test((creg, 1)):
        circuit.cx(0, 1)

    result = compile_distributed(circuit, cfg, strategy="balanced", seed=0)

    assert set(result.local_routed) == {0, 1}
    for local in result.local_routed.values():
        qasm3.dumps(local)


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("conditional", [False, True])
def test_compile_distributed_preserves_a_qasm_typed_loop(
    remote: bool, conditional: bool, tmp_path: Path
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit.classical import expr, types

    from quport.cli import _load_qasm_circuit
    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text, reassemble_distributed_program

    pytest.importorskip("qiskit_qasm3_import")
    index = _uint_loop_index("index")
    circuit = QuantumCircuit(2)
    with circuit.for_loop(range(0, 7, 2), index):
        if conditional:
            with circuit.if_test(expr.equal(index, 2)):
                circuit.cx(0, 1)
        else:
            circuit.cx(0, 1)
    path = tmp_path / "input.qasm"
    path.write_text(qasm3_text(circuit), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    loaded_index = loaded.data[0].operation.params[1]
    assert isinstance(loaded_index, expr.Var)
    assert loaded_index != index

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1 if remote else 2,
        comm_qubits_per_qpu=0 if remote else 1,
        optimization_level=0,
    )
    result = compile_distributed(loaded, cfg, strategy="balanced", seed=0)

    assert [op.name for op in result.routed_remote_ops] == (
        ["for_loop"] if remote else []
    )
    mapped = result.physical_circuit
    programs = result.local_routed
    operations = result.routed_remote_ops
    if remote:
        exported = tmp_path / "mapped.qasm"
        exported.write_text(qasm3_text(mapped), encoding="utf-8")
        mapped = _load_qasm_circuit(exported)
        (operation,) = operations
        payload = json.loads(json.dumps(operation.to_dict()))
        operations = [
            replace(
                operation,
                params=tuple(payload["params"]),
                control=payload["control"],
                source_operands=tuple(payload["source_operands"]),
            )
        ]
    else:
        owner = result.partition[0]
        assert programs[owner].data[0].operation.params[1] == loaded_index
        exported = tmp_path / "local.qasm"
        exported.write_text(qasm3_text(programs[owner]), encoding="utf-8")
        programs = programs | {owner: _load_qasm_circuit(exported)}
        assert programs[owner].data[0].operation.params[1] != loaded_index
    merged = reassemble_distributed_program(
        mapped,
        programs,
        operations,
        MultiQPUArchitecture(cfg),
    )
    values, bound, body = merged.data[0].operation.params
    assert tuple(values) == (0, 2, 4, 6)
    assert bound.type == types.Uint(8)
    assert tuple(body.iter_input_vars()) == (bound,)
    if conditional:
        assert body.data[0].operation.condition == expr.equal(bound, 2)
    else:
        assert body.data[0].operation.name == "cx"


def test_split_preserves_measurements_on_their_own_qpu() -> None:
    from quport.distributed import split_into_qpus

    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=3,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=1,
            intra_topology="clique",
            inter_topology="switch",
        )
    )
    qreg = QuantumRegister(arch.n_phys, "q")
    creg = ClassicalRegister(arch.n_phys, "c")
    circuit = QuantumCircuit(qreg, creg)
    circuit.measure(qreg, creg)

    program = split_into_qpus(circuit, arch)

    total = 0
    for qpu_id, local in program.local_circuits.items():
        block = set(arch.block_of_qpu(qpu_id).compute + arch.block_of_qpu(qpu_id).comm)
        index = {qubit: position for position, qubit in enumerate(local.qubits)}
        for instruction in local.data:
            if instruction.operation.name == "measure":
                total += 1
                assert index[instruction.qubits[0]] in block
    assert total == arch.n_phys


@pytest.mark.parametrize("intra_topology", ["clique", "line", "grid2d"])
def test_split_conserves_every_operation_exactly_once(intra_topology: str) -> None:
    """Splitting must neither drop nor duplicate work.

    Each non-directive operation of the physical circuit has to reappear exactly
    once, either in one QPU's local program or as a remote operation.
    """
    from collections import Counter

    from quport.compiler import compile_distributed
    from quport.distributed import split_into_qpus
    from quport.pipeline import random_benchmark_circuit

    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology=intra_topology,
        inter_topology="ring",
        optimization_level=0,
    )
    arch = MultiQPUArchitecture(cfg)
    physical = compile_distributed(
        random_benchmark_circuit(n_logical=6, depth=4, seed=8),
        cfg,
        seed=8,
        strategy="balanced",
    ).physical_circuit
    program = split_into_qpus(physical, arch)

    def tally(circuit: QuantumCircuit) -> Counter:
        position = {qubit: index for index, qubit in enumerate(circuit.qubits)}
        counts: Counter = Counter()
        for instruction in circuit.data:
            if getattr(instruction.operation, "_directive", False):
                continue
            operands = tuple(position[qubit] for qubit in instruction.qubits)
            counts[(instruction.operation.name, operands)] += 1
        return counts

    expected = tally(physical)
    actual: Counter = Counter()
    for local in program.local_circuits.values():
        actual += tally(local)
    for remote in program.remote_ops:
        actual[(remote.name, (remote.q0_phys, remote.q1_phys))] += 1

    assert actual == expected
    assert sum(expected.values()) > 0


def test_local_routing_preserves_each_local_program_unitary() -> None:
    """Intra-QPU SABRE routing must not change what a local program computes."""
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.distributed import split_into_qpus
    from quport.pipeline import random_benchmark_circuit

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        inter_topology="switch",
        optimization_level=1,
    )
    arch = MultiQPUArchitecture(cfg)
    result = compile_distributed(
        random_benchmark_circuit(n_logical=5, depth=4, seed=6),
        cfg,
        seed=6,
        strategy="balanced",
    )
    program = split_into_qpus(result.physical_circuit, arch)

    compared = 0
    for qpu_id, routed in result.local_routed.items():
        before = program.local_circuits[qpu_id]
        if not before.data:
            continue
        compared += 1
        assert Operator.from_circuit(routed).equiv(Operator(before))
    assert compared > 0


def test_compile_distributed_routes_only_on_per_qpu_coupling_maps() -> None:
    """Local routing must never be handed the global map.

    The no-cross-QPU-SWAP guarantee rests entirely on SABRE seeing only one
    QPU's edges. Passing the global map instead is invisible in the output --
    SABRE simply never finds an inter-QPU route attractive -- so the property is
    asserted structurally rather than behaviourally.
    """
    from unittest.mock import patch

    from quport.compiler import compile_distributed
    from quport.pipeline import random_benchmark_circuit

    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        inter_topology="ring",
        optimization_level=1,
    )
    global_calls = 0
    intra_calls: list[int] = []
    build_global = MultiQPUArchitecture.build_coupling_map
    build_intra = MultiQPUArchitecture.build_intra_coupling_map

    def spy_global(self: MultiQPUArchitecture):  # type: ignore[no-untyped-def]
        nonlocal global_calls
        global_calls += 1
        return build_global(self)

    def spy_intra(self: MultiQPUArchitecture, qpu_id: int):  # type: ignore[no-untyped-def]
        intra_calls.append(qpu_id)
        return build_intra(self, qpu_id)

    with (
        patch.object(MultiQPUArchitecture, "build_coupling_map", spy_global),
        patch.object(MultiQPUArchitecture, "build_intra_coupling_map", spy_intra),
    ):
        compile_distributed(
            random_benchmark_circuit(n_logical=6, depth=5, seed=1),
            cfg,
            seed=1,
            strategy="balanced",
        )

    assert global_calls == 0, "distributed compilation must not build the global map"
    assert sorted(intra_calls) == list(range(cfg.n_qpus))


@pytest.mark.parametrize(
    ("strategy", "expected_mode"),
    [
        ("balanced", "topk"),
        ("cluster", "topk"),
        ("tpccap", "diverse"),
        ("tpccap_sa", "diverse"),
    ],
)
def test_compile_distributed_uses_diverse_comm_selection_for_tpccap(
    strategy: str, expected_mode: str
) -> None:
    """Topology-aware strategies pair with diversity-aware port selection."""
    from unittest.mock import patch

    import quport.compiler as compiler
    from quport.pipeline import random_benchmark_circuit

    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=2,
        intra_topology="line",
        inter_topology="ring",
        optimization_level=0,
    )
    seen: list[str] = []
    original = compiler.compute_layout_hints

    def spy(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        seen.append(str(kwargs.get("comm_mode")))
        return original(*args, **kwargs)  # type: ignore[arg-type]

    with patch.object(compiler, "compute_layout_hints", spy):
        compiler.compile_distributed(
            random_benchmark_circuit(n_logical=6, depth=4, seed=2),
            cfg,
            seed=2,
            strategy=strategy,
        )

    assert seen == [expected_mode]


def test_remote_operation_barriers_both_participating_qpus() -> None:
    """Both sides of a remote operation need an explicit synchronization point."""
    from quport.distributed import split_into_qpus

    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=2,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=1,
            intra_topology="clique",
            inter_topology="switch",
        )
    )
    circuit = QuantumCircuit(arch.n_phys)
    circuit.cx(0, 2)  # QPU0 qubit 0 <-> QPU1 qubit 2

    program = split_into_qpus(circuit, arch)

    assert len(program.remote_ops) == 1
    barriers = {}
    for qpu_id, local in program.local_circuits.items():
        position = {qubit: index for index, qubit in enumerate(local.qubits)}
        barriers[qpu_id] = [
            tuple(position[qubit] for qubit in instruction.qubits)
            for instruction in local.data
            if instruction.operation.name == "barrier"
        ]
    assert barriers[0] == [(0,)]
    assert barriers[1] == [(2,)]


def test_json_safe_set_items_are_sorted_for_reproducible_manifests() -> None:
    """Set ordering must not depend on hash randomisation.

    String sets iterate in a PYTHONHASHSEED-dependent order, so the items are
    sorted before export to keep manifests byte-reproducible across runs.
    """
    from quport.distributed import _json_safe_value

    assert _json_safe_value({"b", "a", "c"}) == {
        "type": "set",
        "items": ["a", "b", "c"],
    }
    assert _json_safe_value(frozenset({3, 1, 2})) == {
        "type": "frozenset",
        "items": [1, 2, 3],
    }


def test_json_safe_mapping_preserves_entries_when_string_keys_repeat() -> None:
    """A mapping that yields a key twice must not silently lose an entry."""
    from collections.abc import Mapping

    from quport.distributed import _json_safe_value

    class RepeatedKeys(Mapping):
        def __iter__(self):  # type: ignore[no-untyped-def]
            return iter(["a", "a"])

        def __len__(self) -> int:
            return 2

        def __getitem__(self, key: object) -> int:
            return 1

        def items(self):  # type: ignore[no-untyped-def]
            return [("a", 1), ("a", 2)]

    assert _json_safe_value(RepeatedKeys()) == {
        "type": "mapping",
        "entries": [["a", 1], ["a", 2]],
    }


def test_zero_qubit_barrier_is_broadcast_to_every_qpu() -> None:
    """A barrier carrying no qubits is a global sync point, not a no-op.

    `split_into_qpus` routes ops by the QPUs their qubits live on; an op with no
    qubits has none, so it has to be replicated onto every local circuit or the
    per-QPU programs lose the synchronization the original circuit expressed.
    """
    from qiskit.circuit import Barrier

    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology="clique",
        inter_topology="switch",
    )
    arch = MultiQPUArchitecture(cfg)

    circuit = QuantumCircuit(arch.n_phys)
    circuit.append(Barrier(0), [], [])

    program = split_into_qpus(circuit, arch)

    assert len(program.local_circuits) == cfg.n_qpus
    for qpu, local in program.local_circuits.items():
        assert [inst.operation.name for inst in local.data] == ["barrier"]
        marked = [local.find_bit(qubit).index for qubit in local.data[0].qubits]
        block = arch.block_of_qpu(qpu)
        assert marked == block.compute + block.comm
    assert program.remote_ops == []


def test_grouping_rejects_mismatched_qubit_and_qpu_lengths() -> None:
    """The operand-order grouping helper pairs the two lists element-wise."""
    from quport.distributed import _group_qubits_by_qpu_in_operand_order

    with pytest.raises(ValueError, match="same length"):
        _group_qubits_by_qpu_in_operand_order([0, 1, 2], [0, 1])


@pytest.mark.parametrize(
    "inter_topology", ["switch", "mesh", "ring", "degree_d", "clos", "fat_tree"]
)
@pytest.mark.parametrize("strategy", ["balanced", "tpccap"])
def test_local_circuits_only_ever_touch_their_own_qpus_qubits(
    inter_topology: str, strategy: str
) -> None:
    """The headline guarantee, asserted on the emitted program rather than the setup.

    `test_compile_distributed_routes_only_on_per_qpu_coupling_maps` pins the
    structural cause -- SABRE only ever sees one QPU's edges. This pins the effect,
    so a violation arriving by any other route is caught too: every instruction in
    local circuit q must touch only q's physical qubits, and every RemoteOp must
    name two genuinely different QPUs.
    """
    from quport.compiler import compile_distributed
    from quport.pipeline import random_benchmark_circuit

    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=2,
        intra_topology="line",
        inter_topology=inter_topology,
        optimization_level=1,
    )
    arch = MultiQPUArchitecture(cfg)
    circuit = random_benchmark_circuit(n_logical=8, depth=8, seed=0)

    program = compile_distributed(circuit, cfg, seed=0, strategy=strategy).program

    owned = {
        qpu: set(arch.block_of_qpu(qpu).compute) | set(arch.block_of_qpu(qpu).comm)
        for qpu in range(cfg.n_qpus)
    }

    for qpu, local in program.local_circuits.items():
        position = {qubit: index for index, qubit in enumerate(local.qubits)}
        for instruction in local.data:
            touched = {position[qubit] for qubit in instruction.qubits}
            assert touched <= owned[qpu], (
                f"local circuit {qpu} touches {sorted(touched - owned[qpu])}, "
                f"which it does not own"
            )

    assert program.remote_ops, "expected this circuit to need remote operations"
    for remote in program.remote_ops:
        assert remote.qpu0 != remote.qpu1
        assert remote.q0_phys in owned[remote.qpu0]
        assert remote.q1_phys in owned[remote.qpu1]


def test_remote_barriers_carry_a_label_naming_their_operation() -> None:
    """The marker label is what lets a routed program be matched to a manifest."""
    from quport.distributed import remote_barrier_label

    cfg = MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    arch = MultiQPUArchitecture(cfg)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 3)
    mapped.cx(1, 4)

    program = split_into_qpus(mapped, arch)

    labels = [
        instruction.operation.label
        for instruction in program.local_circuits[0].data
        if instruction.operation.name == "barrier"
    ]
    assert labels == [remote_barrier_label(0), remote_barrier_label(1)]


def test_labels_do_not_leak_into_emitted_qasm() -> None:
    """Marker labels are transpiler metadata, not part of the program text."""
    from qiskit import qasm3

    cfg = MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    arch = MultiQPUArchitecture(cfg)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 3)

    program = split_into_qpus(mapped, arch)
    source = qasm3.dumps(program.local_circuits[0])

    assert "barrier" in source
    assert "quport_remote" not in source


def test_routed_manifest_follows_qubits_that_local_routing_moved() -> None:
    """Regression: the manifest must match the programs it is shipped with.

    ``split_into_qpus`` records physical qubits as they stand *before* local
    routing. Routing permutes qubits inside a QPU whenever the intra-QPU
    topology is not a clique, so pairing the original manifest with routed
    programs would point a consumer at the wrong qubit. Here routing moves the
    remote operation's operand from physical qubit 0, and the shipped manifest
    has to say where it landed.
    """
    from qiskit import transpile

    from quport.distributed import remap_remote_ops_to_routed

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        basis_gates=("rz", "sx", "x", "cx", "swap"),
    )
    arch = MultiQPUArchitecture(cfg)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 2)
    mapped.cx(0, 3)
    mapped.cx(1, 3)
    mapped.cx(0, 2)
    mapped.cx(0, 4)  # the remote operation, on physical qubit 0 before routing

    program = split_into_qpus(mapped, arch)
    assert [(op.q0_phys, op.q1_phys) for op in program.remote_ops] == [(0, 4)]

    local_routed = {
        qpu: transpile(
            circuit,
            coupling_map=arch.build_intra_coupling_map(qpu),
            initial_layout=list(range(arch.n_phys)),
            basis_gates=list(cfg.basis_gates),
            optimization_level=1,
            layout_method="trivial",
            routing_method="sabre",
            seed_transpiler=0,
        )
        for qpu, circuit in program.local_circuits.items()
    }

    routed_ops = remap_remote_ops_to_routed(program.remote_ops, local_routed)

    # The barrier the transpiler carried along names the truth.
    marker = next(
        instruction
        for instruction in local_routed[0].data
        if instruction.operation.name == "barrier"
    )
    moved_to = local_routed[0].find_bit(marker.qubits[0]).index
    assert moved_to != 0
    assert [(op.q0_phys, op.q1_phys) for op in routed_ops] == [(moved_to, 4)]

    # Everything else about the operation is untouched.
    assert routed_ops[0].index == program.remote_ops[0].index
    assert routed_ops[0].qpu0 == 0
    assert routed_ops[0].qpu1 == 1
    assert routed_ops[0].name == program.remote_ops[0].name


def test_clique_topologies_need_no_remapping() -> None:
    """The default intra topology never permutes, which is why this went unseen."""
    from qiskit import transpile

    from quport.distributed import remap_remote_ops_to_routed

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        intra_topology="clique",
    )
    arch = MultiQPUArchitecture(cfg)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 2)
    mapped.cx(0, 4)

    program = split_into_qpus(mapped, arch)
    local_routed = {
        qpu: transpile(
            circuit,
            coupling_map=arch.build_intra_coupling_map(qpu),
            initial_layout=list(range(arch.n_phys)),
            basis_gates=list(cfg.basis_gates),
            optimization_level=3,
            layout_method="trivial",
            routing_method="sabre",
            seed_transpiler=0,
        )
        for qpu, circuit in program.local_circuits.items()
    }

    assert remap_remote_ops_to_routed(program.remote_ops, local_routed) == list(
        program.remote_ops
    )


def test_remap_reports_a_manifest_that_lost_its_markers() -> None:
    from quport.distributed import remap_remote_ops_to_routed

    cfg = MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    arch = MultiQPUArchitecture(cfg)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 3)

    program = split_into_qpus(mapped, arch)
    stripped = {qpu: QuantumCircuit(arch.n_phys) for qpu in program.local_circuits}

    with pytest.raises(ValueError, match="no marker for remote operation"):
        remap_remote_ops_to_routed(program.remote_ops, stripped)


def test_remap_validates_its_inputs() -> None:
    from quport.distributed import remap_remote_ops_to_routed

    with pytest.raises(ValueError, match="local_routed must be a mapping"):
        remap_remote_ops_to_routed([], [])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be a QuantumCircuit"):
        remap_remote_ops_to_routed([], {0: object()})  # type: ignore[dict-item]


@pytest.mark.parametrize(
    ("qpu", "ordinal", "qubits", "message"),
    [
        (0, 1, [0], "unknown remote operation"),
        (2, 0, [6], "markers on unexpected QPUs"),
        (0, 0, [0, 1, 2], "more than the operation uses"),
    ],
)
def test_remap_rejects_markers_that_do_not_describe_remote_ops(
    qpu: int, ordinal: int, qubits: list[int], message: str
) -> None:
    from quport.distributed import remap_remote_ops_to_routed, remote_barrier_label

    arch = _wide_gate_arch(3, 2)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 3)
    program = split_into_qpus(mapped, arch)
    edited = program.local_circuits[qpu]
    if len(qubits) > 1:
        edited.data.clear()
    edited.barrier(*qubits, label=remote_barrier_label(ordinal))

    with pytest.raises(ValueError, match=message):
        remap_remote_ops_to_routed(program.remote_ops, program.local_circuits)


def test_remap_preserves_endpoint_only_records_for_wide_operations() -> None:
    from dataclasses import replace

    from quport.distributed import remap_remote_ops_to_routed

    arch = _wide_gate_arch(3, 2)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.ccx(0, 3, 6)
    program = split_into_qpus(mapped, arch)
    old_record = replace(program.remote_ops[0], operands=(), markers=())

    remapped = remap_remote_ops_to_routed([old_record], program.local_circuits)

    assert remapped == [old_record]


def test_compile_distributed_ships_a_manifest_matching_its_routed_programs() -> None:
    """End to end: the bundle `compile-dist` writes must be self-consistent."""
    from quport.compiler import compile_distributed
    from quport.pipeline import random_benchmark_circuit

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=4,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        optimization_level=1,
    )
    result = compile_distributed(random_benchmark_circuit(9, 14, 4), cfg, seed=4)

    assert result.program.remote_ops, "the fixture must produce remote operations"
    assert len(result.routed_remote_ops) == len(result.program.remote_ops)
    # A line intra-topology forces routing to permute, so the two manifests
    # must actually differ -- otherwise this test would pass vacuously.
    assert result.routed_remote_ops != result.program.remote_ops

    markers: dict[tuple[int, int], int] = {}
    for qpu, circuit in result.local_routed.items():
        ordinal = 0
        for instruction in circuit.data:
            label = getattr(instruction.operation, "label", None)
            if isinstance(label, str) and label.startswith("quport_remote_"):
                ordinal = int(label.removeprefix("quport_remote_"))
                markers[(ordinal, qpu)] = circuit.find_bit(instruction.qubits[0]).index

    for ordinal, op in enumerate(result.routed_remote_ops):
        assert op.q0_phys == markers[(ordinal, op.qpu0)]
        assert op.q1_phys == markers[(ordinal, op.qpu1)]
        # Both operands still belong to the QPU the operation names.
        arch = MultiQPUArchitecture(cfg)
        assert arch.qpu_of_phys(op.q0_phys) == op.qpu0
        assert arch.qpu_of_phys(op.q1_phys) == op.qpu1


def _wide_gate_arch(n_qpus: int, compute: int) -> MultiQPUArchitecture:
    return MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=n_qpus,
            compute_qubits_per_qpu=compute,
            comm_qubits_per_qpu=1,
            intra_topology="clique",
            inter_topology="switch",
        )
    )


@pytest.mark.parametrize(
    ("n_qpus", "compute", "operands"),
    [
        # Three operands on three QPUs: two of the markers sit on QPUs the
        # two-endpoint manifest never names.
        (3, 1, (0, 2, 4)),
        # Three operands on two QPUs: one marker covers two of them, so the
        # merge has to take them in operand order rather than one per QPU.
        (2, 2, (0, 1, 3)),
    ],
)
def test_wide_remote_operations_survive_the_round_trip(
    n_qpus: int, compute: int, operands: tuple[int, int, int]
) -> None:
    """An operation on three qubits spanning QPUs must reassemble exactly.

    ``split_into_qpus`` supports operations wider than two qubits, marking every
    participating QPU. Reassembly therefore has to rebuild the whole operand
    list from those markers -- the manifest names only two endpoints -- and
    retire every marker, including the ones on QPUs the manifest never mentions.
    """
    from quport.distributed import reassemble_distributed_program
    from quport.protocol import verify_distributed_program

    arch = _wide_gate_arch(n_qpus, compute)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(operands[0])
    mapped.ccx(*operands)
    mapped.h(operands[2])

    program = split_into_qpus(mapped, arch)
    assert len(program.remote_ops) == 1

    merged = reassemble_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch, restore_layout=False
    )

    rebuilt = [
        (
            instruction.operation.name,
            [merged.find_bit(q).index for q in instruction.qubits],
        )
        for instruction in merged.data
    ]
    assert ("ccx", list(operands)) in rebuilt
    assert verify_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch
    )


def test_reassembly_rejects_a_manifest_from_other_programs() -> None:
    """The markers are the record of where routing left an operand.

    A manifest paired with programs it was not written for names a qubit the
    markers put elsewhere. Merging it would silently wire the remote gate to the
    wrong state, so it is reported instead.
    """
    from dataclasses import replace

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 3)

    program = split_into_qpus(mapped, arch)
    stale = [replace(program.remote_ops[0], q1_phys=4)]

    with pytest.raises(ValueError, match="does not match these programs"):
        reassemble_distributed_program(
            mapped, program.local_circuits, stale, arch, restore_layout=False
        )


def test_reassembly_accepts_programs_read_back_from_qasm() -> None:
    """A program reloaded from the shipped QASM must not crash the merge.

    OpenQASM 3 writes a routed program over physical qubits, and reading one
    back gives a circuit carrying a synthetic ``layout`` built from loose
    qubits -- Qiskit's own ``final_index_layout`` raises on it. That layout
    records no routing permutation, because the file never held one, so it has
    to be treated like the missing layout of an unrouted program rather than
    bringing the merge down.
    """
    # Reading OpenQASM 3 back needs an importer no extra installs, so the
    # round trip runs only where it is present. Nothing else in this file
    # depends on it.
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3

    from quport.compiler import compile_distributed
    from quport.distributed import reassemble_distributed_program
    from quport.pipeline import random_benchmark_circuit
    from quport.protocol import verify_distributed_program

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        intra_topology="clique",
        optimization_level=0,
    )
    arch = MultiQPUArchitecture(cfg)
    result = compile_distributed(random_benchmark_circuit(8, 10, 3), cfg, seed=3)
    assert result.routed_remote_ops, "the fixture must produce remote operations"

    # Emitted QASM carries no barrier labels. The manifest positions identify
    # the markers when the physical programs are loaded back.
    reloaded: dict[int, QuantumCircuit] = {}
    for qpu, circuit in result.local_routed.items():
        loaded = qasm3.loads(qasm3.dumps(circuit))
        assert loaded.layout is not None, "the fixture must exercise the bad layout"
        reloaded[qpu] = loaded

    merged = reassemble_distributed_program(
        result.physical_circuit, reloaded, result.routed_remote_ops, arch
    )
    assert merged.size() > 0

    # A clique permutes nothing, so the reloaded programs still describe the
    # mapped circuit exactly.
    assert verify_distributed_program(
        result.physical_circuit, reloaded, result.routed_remote_ops, arch
    )


def _instruction_trace(
    circuit: QuantumCircuit,
) -> list[tuple[str, list[int], list[int]]]:
    return [
        (
            instruction.operation.name,
            [circuit.find_bit(q).index for q in instruction.qubits],
            [circuit.find_bit(c).index for c in instruction.clbits],
        )
        for instruction in circuit.data
    ]


def test_reassembly_keeps_classical_feedforward_across_qpus_in_order() -> None:
    """A bit measured on one QPU and read on another must keep its order.

    Neither program records the other's accesses to a shared classical bit, so
    qubit dataflow alone lets the merge emit the conditional on QPU 0 before
    the measurement on QPU 1 that it reads -- and the later overwrite of that
    bit on QPU 0 before the measurement as well, changing its final value.
    """
    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)  # QPU 0 holds qubits 0-2, QPU 1 holds 3-5
    creg = ClassicalRegister(1, "c")
    mapped = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), creg)
    mapped.h(3)
    mapped.measure(3, 0)
    with mapped.if_test((creg, 1)):
        mapped.x(0)
    mapped.measure(0, 0)

    program = split_into_qpus(mapped, arch)
    merged = reassemble_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch, restore_layout=False
    )

    assert _instruction_trace(merged) == _instruction_trace(mapped)


@pytest.mark.parametrize("persisted", [False, True])
@pytest.mark.parametrize("reader", ["remote operation", "other QPU"])
def test_reassembly_rejects_a_measurement_moved_past_a_cross_qpu_read(
    tmp_path: Path, persisted: bool, reader: str
) -> None:
    from qiskit.circuit import IfElseOp, Measure

    from quport.distributed import (
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.x(0)
    mapped.measure(0, 0)
    with mapped.if_test((mapped.clbits[0], True)):
        if reader == "remote operation":
            mapped.cx(0, other)
        else:
            mapped.x(other)
    with mapped.if_test((mapped.clbits[0], True)):
        mapped.x(0)

    program = split_into_qpus(mapped, arch)
    merged = reassemble_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch
    )
    assert _instruction_trace(merged) == _instruction_trace(mapped)

    # Move the write behind the other reader without changing the number of
    # accesses from either QPU or moving a remote marker in the program.
    local = program.local_circuits[0]
    instructions = list(local.data)
    first, last = (
        index
        for index, item in enumerate(instructions)
        if isinstance(item.operation, Measure | IfElseOp)
    )
    instructions[first], instructions[last] = instructions[last], instructions[first]
    local.data = instructions

    programs = program.local_circuits
    if persisted:
        pytest.importorskip("qiskit_qasm3_import")
        from qiskit import qasm3

        files = write_distributed_program(program, tmp_path)
        programs = {qpu: qasm3.load(files[f"qpu_{qpu}"]) for qpu in programs}

    with pytest.raises(ValueError, match="missing a mapped measurement .* access runs"):
        reassemble_distributed_program(mapped, programs, program.remote_ops, arch)


@pytest.mark.parametrize("persisted", [False, True])
def test_reassembly_rejects_an_added_write_in_a_read_only_run(
    tmp_path: Path, persisted: bool
) -> None:
    from qiskit.circuit import IfElseOp, Measure

    from quport.distributed import (
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.x(0)
    with mapped.if_test((mapped.clbits[0], True)):
        mapped.x(0)
    with mapped.if_test((mapped.clbits[0], False)):
        mapped.cx(0, arch.block_of_qpu(1).compute[0])
    mapped.measure(0, 0)
    program = split_into_qpus(mapped, arch)
    merged = reassemble_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch
    )
    assert merged == mapped

    # The extra measurement overwrites an initially unset bit before the other
    # QPU reads it. The artifact still has its expected later measurement.
    local = program.local_circuits[0]
    reader = next(
        index
        for index, item in enumerate(local.data)
        if isinstance(item.operation, IfElseOp)
    )
    measurement = next(
        item for item in local.data if isinstance(item.operation, Measure)
    )
    local.data[reader] = measurement

    programs = program.local_circuits
    if persisted:
        pytest.importorskip("qiskit_qasm3_import")
        from qiskit import qasm3

        files = write_distributed_program(program, tmp_path)
        programs = {qpu: qasm3.load(files[f"qpu_{qpu}"]) for qpu in programs}

    with pytest.raises(ValueError, match="unexpected measurement .* access runs"):
        reassemble_distributed_program(mapped, programs, program.remote_ops, arch)


def _check_measurement_replay_variants(
    circuit: Callable[[int, bool], QuantumCircuit],
    arch: MultiQPUArchitecture,
    tmp_path: Path,
    reload_programs: bool,
) -> None:
    from quport.distributed import qasm3_text, reassemble_distributed_program

    def reload(circuit: QuantumCircuit, name: str) -> QuantumCircuit:
        if not reload_programs:
            return circuit
        pytest.importorskip("qiskit_qasm3_import")
        from quport.cli import _load_qasm_circuit

        path = tmp_path / f"{name}.qasm"
        path.write_text(qasm3_text(circuit), encoding="utf-8")
        return _load_qasm_circuit(path)

    mapped = reload(circuit(1, False), "mapped")
    for variant, routed, diagnostic in (
        ("retained", circuit(1, False), None),
        ("flattened", circuit(1, True), None),
        ("missing", circuit(0, False), "missing a mapped measurement"),
        (
            "extra",
            circuit(2, False),
            "unexpected measurement|missing a mapped measurement",
        ),
    ):
        program = split_into_qpus(routed, arch)
        local = {
            qpu: reload(body, f"{variant}_{qpu}")
            for qpu, body in program.local_circuits.items()
        }
        assert not program.remote_ops
        if diagnostic is None:
            merged = reassemble_distributed_program(mapped, local, [], arch)
            assert merged.num_qubits == arch.n_phys
        else:
            with pytest.raises(ValueError, match=diagnostic):
                reassemble_distributed_program(mapped, local, [], arch)


@pytest.mark.parametrize("selector", ["if", "switch"])
@pytest.mark.parametrize("layout", ["direct", "box", "loop"])
@pytest.mark.parametrize("reload_programs", [False, True])
def test_reassembly_checks_measurements_in_proven_constant_arms(
    tmp_path: Path, selector: str, layout: str, reload_programs: bool
) -> None:
    from contextlib import nullcontext

    from qiskit.circuit.classical import expr

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]

    def circuit(writes: int, flattened: bool) -> QuantumCircuit:
        qc = QuantumCircuit(arch.n_phys, 2)

        def selected_arm() -> None:
            for _ in range(writes):
                qc.measure(0, 0)
            qc.x(0)

        scope = nullcontext()
        if layout == "box":
            scope = qc.box()
        elif layout == "loop" and not flattened:
            scope = qc.for_loop(range(2))
        with scope:
            if layout == "box" and not flattened:
                with qc.while_loop(expr.logic_not(True)):
                    qc.measure(0, 1)
            if flattened:
                for _ in range(2 if layout == "loop" else 1):
                    selected_arm()
            elif selector == "if":
                with qc.if_test(expr.logic_not(False)) as otherwise:
                    selected_arm()
                with otherwise:
                    qc.measure(0, 1)
            else:
                with qc.switch(expr.add(1, 0)) as case:
                    with case(0):
                        qc.measure(0, 1)
                    with case(case.DEFAULT):
                        selected_arm()
        qc.x(other)
        return qc

    _check_measurement_replay_variants(circuit, arch, tmp_path, reload_programs)


@pytest.mark.parametrize("kind", ["for-break", "for-continue", "while-break"])
@pytest.mark.parametrize("selector", ["direct", "if", "switch"])
@pytest.mark.parametrize("boxed", [False, True])
@pytest.mark.parametrize("reload_programs", [False, True])
def test_reassembly_checks_measurement_counts_before_proven_loop_jumps(
    tmp_path: Path, kind: str, selector: str, boxed: bool, reload_programs: bool
) -> None:
    from contextlib import nullcontext

    from qiskit.circuit.classical import expr

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]

    def circuit(writes: int, flattened: bool) -> QuantumCircuit:
        qc = QuantumCircuit(arch.n_phys, 2)

        def prefix() -> None:
            for _ in range(writes):
                qc.measure(0, 0)
            qc.x(0)

        def exit_loop() -> None:
            prefix()
            if kind == "for-continue":
                qc.continue_loop()
            else:
                qc.break_loop()

        with qc.box() if boxed else nullcontext():
            if flattened:
                for _ in range(3 if kind == "for-continue" else 1):
                    qc.measure(0, 0)
                    prefix()
            else:
                loop = (
                    qc.while_loop(expr.logic_not(False))
                    if kind == "while-break"
                    else qc.for_loop(range(3))
                )
                with loop:
                    qc.measure(0, 0)
                    if selector == "if":
                        with qc.if_test(expr.logic_not(False)) as otherwise:
                            exit_loop()
                        with otherwise:
                            qc.measure(0, 1)
                    elif selector == "switch":
                        with qc.switch(expr.add(1, 0)) as case:
                            with case(0):
                                qc.measure(0, 1)
                            with case(case.DEFAULT):
                                with qc.if_test(expr.lift(True)):
                                    exit_loop()
                    else:
                        exit_loop()
                    qc.measure(0, 1)
        qc.x(other)
        return qc

    _check_measurement_replay_variants(circuit, arch, tmp_path, reload_programs)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("reload_programs", [False, True])
def test_reassembly_ignores_classical_writes_in_empty_unrolled_loops(
    tmp_path: Path, nested: bool, reload_programs: bool
) -> None:
    from qiskit.circuit import BoxOp, Delay
    from qiskit.transpiler.passes import UnrollForLoops

    from quport.distributed import (
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
        write_distributed_program,
    )

    if reload_programs:
        pytest.importorskip("qiskit_qasm3_import")
        from qiskit import qasm3

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    for iterations in (0, 1):
        mapped = QuantumCircuit(arch.n_phys, 1)
        mapped.x(other)
        mapped.measure(other, 0)
        if nested:
            with mapped.box(), mapped.for_loop(range(iterations)):
                mapped.measure(0, 0)
        else:
            with mapped.for_loop(range(iterations)):
                mapped.measure(0, 0)
        with mapped.if_test((mapped.clbits[0], True)):
            mapped.cx(0, other)

        program = split_into_qpus(mapped, arch)
        local = dict(program.local_circuits)
        unroll = UnrollForLoops()
        if nested:
            circuit = local[0].copy_empty_like()
            first, *remaining = local[0].data
            box = first.operation
            assert isinstance(box, BoxOp)
            circuit.append(
                first.replace(operation=box.replace_blocks((unroll(box.blocks[0]),)))
            )
            for instruction in remaining:
                circuit.append(instruction)
            local[0] = circuit
        else:
            local[0] = unroll(local[0])
        ops = remap_remote_ops_to_routed(program.remote_ops, local)
        if reload_programs:
            files = write_distributed_program(
                DistributedProgram(local, ops), tmp_path / str(iterations)
            )
            local = {qpu: qasm3.load(files[f"qpu_{qpu}"]) for qpu in local}

        merged = reassemble_distributed_program(mapped, local, ops, arch)
        statements = []
        for instruction in merged.data:
            if isinstance(instruction.operation, BoxOp):
                statements.extend(
                    item.operation.name
                    for item in instruction.operation.blocks[0].data
                    if not isinstance(item.operation, Delay)
                )
            else:
                statements.append(instruction.operation.name)
        assert statements == ["x", "measure", *(["measure"] * iterations), "if_else"]


@pytest.mark.parametrize(
    "representation", ["structured", "mixed_before", "mixed_after", "unrolled"]
)
@pytest.mark.parametrize("reload_programs", [False, True])
def test_reassembly_orders_unrolled_measurements_on_both_sides_of_remote_read(
    tmp_path: Path, representation: str, reload_programs: bool
) -> None:
    from qiskit.transpiler.passes import UnrollForLoops

    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    other = arch.block_of_qpu(1).compute[0]
    iterations_before = 4 if representation == "mixed_after" else 2
    mapped = QuantumCircuit(arch.n_phys, 2)
    mapped.measure(other, 0)
    with mapped.for_loop(range(iterations_before)):
        mapped.measure(0, 0)
        mapped.measure(1, 0)
        mapped.measure(1, 1)
    with mapped.if_test((mapped.cregs[0], 1)):
        mapped.cx(0, other)
    with mapped.for_loop(range(7)):
        mapped.measure(0, 0)
    mapped.measure(0, 0)

    program = split_into_qpus(mapped, arch)
    local = dict(program.local_circuits)
    if representation != "structured":
        depth = {"mixed_before": 6, "mixed_after": 7, "unrolled": -1}[representation]
        local[0] = UnrollForLoops(max_target_depth=depth)(local[0])
    ops = remap_remote_ops_to_routed(program.remote_ops, local)
    if reload_programs:
        pytest.importorskip("qiskit_qasm3_import")
        from qiskit import qasm3

        files = write_distributed_program(DistributedProgram(local, ops), tmp_path)
        local = {qpu: qasm3.load(files[f"qpu_{qpu}"]) for qpu in local}
        mapped = qasm3.loads(qasm3_text(mapped))

    merged = reassemble_distributed_program(mapped, local, ops, arch)
    trace = _instruction_trace(merged)
    first = [("measure", [other], [0])]
    before_unrolled = representation in {"mixed_before", "unrolled"}
    after_unrolled = representation in {"mixed_after", "unrolled"}
    before = (
        [("measure", [0], [0]), ("measure", [1], [0])] * iterations_before
        if before_unrolled
        else [("for_loop", [0, 1], [0, 1])]
    )
    after = [("measure", [0], [0])] * 7 if after_unrolled else [("for_loop", [0], [0])]
    assert [step for step in trace if 0 in step[2]] == [
        *first,
        *before,
        ("if_else", [0, other], [0, 1]),
        *after,
        ("measure", [0], [0]),
    ]
    if before_unrolled:
        assert [step for step in trace if 1 in step[2]] == [
            ("measure", [1], [1]),
            ("measure", [1], [1]),
            ("if_else", [0, other], [0, 1]),
        ]


@pytest.mark.parametrize(
    ("depth", "before"),
    [(1, ["for_loop"]), (2, ["for_loop"] * 2), (-1, ["measure"] * 6)],
)
@pytest.mark.parametrize("reload_programs", [False, True])
def test_reassembly_orders_nested_loop_writes_before_a_remote_read(
    tmp_path: Path, depth: int, before: list[str], reload_programs: bool
) -> None:
    from qiskit.transpiler.passes import UnrollForLoops

    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 2)
    with mapped.for_loop(range(2)), mapped.for_loop(range(3)):
        mapped.measure(0, 0)
        mapped.measure(1, 1)
    with mapped.if_test((mapped.cregs[0], 1)):
        mapped.cx(0, other)
    mapped.measure(0, 0)
    mapped.measure(1, 1)

    program = split_into_qpus(mapped, arch)
    local = dict(program.local_circuits)
    local[0] = UnrollForLoops(max_target_depth=depth)(local[0])
    ops = remap_remote_ops_to_routed(program.remote_ops, local)
    if reload_programs:
        pytest.importorskip("qiskit_qasm3_import")
        from qiskit import qasm3

        files = write_distributed_program(DistributedProgram(local, ops), tmp_path)
        local = {qpu: qasm3.load(files[f"qpu_{qpu}"]) for qpu in local}
        mapped = qasm3.loads(qasm3_text(mapped))

    merged = reassemble_distributed_program(mapped, local, ops, arch)
    trace = _instruction_trace(merged)
    for bit in range(2):
        assert [name for name, _, bits in trace if bit in bits] == [
            *before,
            "if_else",
            "measure",
        ]


@pytest.mark.parametrize("depth", [2, -1])
@pytest.mark.parametrize("reload_programs", [False, True])
def test_reassembly_orders_boxed_loop_writes_before_a_remote_read(
    tmp_path: Path, depth: int, reload_programs: bool
) -> None:
    from qiskit.transpiler.passes import UnrollForLoops

    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 1)
    with mapped.for_loop(range(2)), mapped.box(), mapped.for_loop(range(3)):
        mapped.measure(0, 0)
    with mapped.if_test((mapped.clbits[0], True)):
        mapped.cx(0, other)
    mapped.measure(0, 0)

    program = split_into_qpus(mapped, arch)
    local = dict(program.local_circuits)
    local[0] = UnrollForLoops(max_target_depth=depth)(local[0])
    ops = remap_remote_ops_to_routed(program.remote_ops, local)
    if reload_programs:
        pytest.importorskip("qiskit_qasm3_import")
        from qiskit import qasm3

        files = write_distributed_program(DistributedProgram(local, ops), tmp_path)
        local = {qpu: qasm3.load(files[f"qpu_{qpu}"]) for qpu in local}
        mapped = qasm3.loads(qasm3_text(mapped))

    merged = reassemble_distributed_program(mapped, local, ops, arch)
    assert [name for name, _, bits in _instruction_trace(merged) if 0 in bits] == [
        "box",
        "box",
        "if_else",
        "measure",
    ]
    for item in merged.data[:2]:
        body = item.operation.blocks[0]
        # Older Qiskit also leaves the inner loop inside a box at depth -1.
        assert UnrollForLoops()(body).count_ops() == {"measure": 3}


@pytest.mark.parametrize("representation", ["retained", "unrolled", "decomposed"])
def test_reassembly_orders_loop_write_definitions_before_a_remote_read(
    representation: str,
) -> None:
    from qiskit.transpiler.passes import UnrollForLoops

    from quport.distributed import (
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
    )

    arch = _wide_gate_arch(2, 2)
    other = arch.block_of_qpu(1).compute[0]
    readout = QuantumCircuit(2, 2, name="readout")
    readout.measure(0, 0)
    readout.measure(1, 0)
    readout.measure(1, 1)
    mapped = QuantumCircuit(arch.n_phys, 2)
    with mapped.for_loop(range(2)):
        mapped.append(readout.to_instruction(), [0, 1], [0, 1])
    with mapped.if_test((mapped.cregs[0], 1)):
        mapped.cx(0, other)
    mapped.measure(0, 0)

    program = split_into_qpus(mapped, arch)
    local = dict(program.local_circuits)
    before = ["for_loop"]
    if representation != "retained":
        local[0] = UnrollForLoops()(local[0])
        before = ["readout"] * 2
    if representation == "decomposed":
        local[0] = local[0].decompose(gates_to_decompose="readout")
        before = ["measure"] * 6
    ops = remap_remote_ops_to_routed(program.remote_ops, local)

    merged = reassemble_distributed_program(mapped, local, ops, arch)
    assert [item.operation.name for item in merged.data] == [
        *before,
        "if_else",
        "measure",
    ]


@pytest.mark.parametrize("difference", [-1, 0, 1])
@pytest.mark.parametrize("reload_programs", [False, True])
def test_reassembly_checks_writes_at_the_boundary_of_a_retained_box(
    tmp_path: Path, difference: int, reload_programs: bool
) -> None:
    from qiskit.circuit import BoxOp
    from qiskit.transpiler.passes import UnrollForLoops

    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 1)
    with mapped.for_loop(range(2)):
        mapped.measure(0, 0)
    with mapped.box(), mapped.for_loop(range(2)):
        mapped.x(0)
        mapped.measure(0, 0)
    with mapped.if_test((mapped.clbits[0], True)):
        mapped.cx(0, other)
    mapped.measure(0, 0)

    program = split_into_qpus(mapped, arch)
    local = dict(program.local_circuits)
    unroll = UnrollForLoops()
    local[0] = unroll(local[0])
    source = local[0].data[2]
    assert isinstance(source.operation, BoxOp)
    body = unroll(source.operation.blocks[0])
    if difference < 0:
        del body.data[-1]
    elif difference > 0:
        body.x(0)
        body.measure(0, 0)
    local[0].data[2] = source.replace(
        operation=source.operation.replace_blocks((body,))
    )
    ops = remap_remote_ops_to_routed(program.remote_ops, local)
    if reload_programs:
        pytest.importorskip("qiskit_qasm3_import")
        from qiskit import qasm3

        files = write_distributed_program(DistributedProgram(local, ops), tmp_path)
        local = {qpu: qasm3.load(files[f"qpu_{qpu}"]) for qpu in local}
        mapped = qasm3.loads(qasm3_text(mapped))

    if difference:
        diagnostic = (
            "missing a mapped measurement"
            if difference < 0
            else "unexpected measurement"
        )
        with pytest.raises(ValueError, match=diagnostic):
            reassemble_distributed_program(mapped, local, ops, arch)
    else:
        merged = reassemble_distributed_program(mapped, local, ops, arch)
        assert [item.operation.name for item in merged.data] == [
            "measure",
            "measure",
            "box",
            "if_else",
            "measure",
        ]


@pytest.mark.parametrize("depth", [1, 2])
def test_reassembly_rejects_an_extra_retained_measurement_loop(depth: int) -> None:
    from qiskit.transpiler.passes import UnrollForLoops

    from quport.distributed import (
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 1)
    with mapped.for_loop(range(2)), mapped.for_loop(range(3)):
        mapped.measure(0, 0)
    with mapped.if_test((mapped.clbits[0], True)):
        mapped.cx(0, other)

    program = split_into_qpus(mapped, arch)
    local = dict(program.local_circuits)
    unrolled = local[0] = UnrollForLoops(max_target_depth=depth)(local[0])
    *loops, marker = unrolled.data
    assert [item.operation.name for item in loops] == ["for_loop"] * depth
    assert marker.operation.name == "barrier"
    ops = remap_remote_ops_to_routed(program.remote_ops, local)
    reassemble_distributed_program(mapped, local, ops, arch)

    unrolled.data.insert(depth, loops[0])
    with pytest.raises(ValueError, match="unexpected measurement"):
        reassemble_distributed_program(mapped, local, ops, arch)


@pytest.mark.parametrize("reload_programs", [False, True])
@pytest.mark.parametrize("selector", ["register", "indexed"])
@pytest.mark.parametrize(
    "change", ["retained", "unrolled", "selector", "order", "extra"]
)
def test_reassembly_preserves_local_feedforward_in_static_loops(
    tmp_path: Path, reload_programs: bool, selector: str, change: str
) -> None:
    from qiskit.circuit import IfElseOp
    from qiskit.circuit.classical import expr
    from qiskit.transpiler.passes import UnrollForLoops

    from quport.distributed import (
        _executed_classical_accesses,
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 2)
    condition = (
        expr.equal(1, mapped.cregs[0])
        if selector == "register"
        else expr.index(mapped.cregs[0], 0)
    )
    with mapped.for_loop(range(2)):
        mapped.measure(0, 0)
        with mapped.if_test(condition) as otherwise:
            mapped.x(1)
        with otherwise:
            mapped.z(1)
        mapped.measure(1, 1)
    with mapped.if_test((mapped.cregs[0], 1)):
        mapped.cx(0, other)
    if change != "extra":
        mapped.measure(0, 0)
        mapped.measure(1, 1)

    program = split_into_qpus(mapped, arch)
    local = dict(program.local_circuits)
    if change != "retained":
        local[0] = UnrollForLoops()(local[0])
    routed = local[0]
    if change == "selector":
        control = routed.data[1]
        operation = control.operation
        assert isinstance(operation, IfElseOp)
        changed = IfElseOp((routed.cregs[0], 0), *operation.blocks)
        routed.data[1] = control.replace(operation=changed)
    elif change == "order":
        control = routed.data[1]
        assert isinstance(control.operation, IfElseOp)
        del routed.data[1]
        routed.data.insert(0, control)
    elif change == "extra":
        control = routed.data[1]
        assert isinstance(control.operation, IfElseOp)
        routed.append(control)

    ops = remap_remote_ops_to_routed(program.remote_ops, local)
    if reload_programs:
        pytest.importorskip("qiskit_qasm3_import")
        from qiskit import qasm3

        files = write_distributed_program(DistributedProgram(local, ops), tmp_path)
        local = {qpu: qasm3.load(files[f"qpu_{qpu}"]) for qpu in local}

    if change in {"selector", "order"}:
        with pytest.raises(ValueError, match="different classical access order"):
            reassemble_distributed_program(mapped, local, ops, arch)
    elif change == "extra":
        with pytest.raises(ValueError, match="unexpected measurement or other access"):
            reassemble_distributed_program(mapped, local, ops, arch)
    else:
        merged = reassemble_distributed_program(mapped, local, ops, arch)
        second = ["if_else", "measure"] if selector == "register" else ["measure"]
        for bit, iteration in zip(
            merged.clbits, (["measure", "if_else"], second), strict=True
        ):
            before = ["for_loop"] if change == "retained" else iteration * 2
            accesses = [
                item
                for item in merged.data
                if bit in _executed_classical_accesses(item)
            ]
            assert [item.operation.name for item in accesses] == [
                *before,
                "if_else",
                "measure",
            ]
            assert merged.qubits[other] in accesses[-2].qubits


def test_reassembly_orders_unrolled_read_only_loop_before_remote_read() -> None:
    from qiskit.transpiler.passes import UnrollForLoops

    from quport.distributed import (
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
    )

    arch = _wide_gate_arch(2, 2)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.measure(other, 0)
    with mapped.for_loop(range(2)):
        with mapped.if_test((mapped.clbits[0], True)) as otherwise:
            mapped.x(0)
        with otherwise:
            mapped.y(0)
    with mapped.if_test((mapped.clbits[0], True)):
        mapped.cx(0, other)
    mapped.measure(0, 0)

    program = split_into_qpus(mapped, arch)
    local = dict(program.local_circuits)
    local[0] = UnrollForLoops()(local[0])
    ops = remap_remote_ops_to_routed(program.remote_ops, local)
    merged = reassemble_distributed_program(mapped, local, ops, arch)

    assert _instruction_trace(merged) == [
        ("measure", [other], [0]),
        ("if_else", [0], [0]),
        ("if_else", [0], [0]),
        ("if_else", [0, other], [0]),
        ("measure", [0], [0]),
    ]


@pytest.mark.parametrize(
    "change", ["remove", "replace", "move", "remove_loop", "remove_identical_loop"]
)
def test_reassembly_rejects_changed_unrolled_measurement_occurrences(
    change: str,
) -> None:
    from qiskit.transpiler.passes import UnrollForLoops

    from quport.distributed import (
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 1)
    with mapped.for_loop(range(2)):
        mapped.measure(0, 0)
    with mapped.if_test((mapped.clbits[0], True)):
        mapped.cx(0, other)
    with mapped.for_loop(range(2 if change == "remove_identical_loop" else 3)):
        mapped.measure(0, 0)
    mapped.measure(0, 0)

    program = split_into_qpus(mapped, arch)
    local = dict(program.local_circuits)
    if change == "remove_identical_loop":
        before, *after = local[0].data
        prefix = local[0].copy_empty_like()
        prefix.append(before)
        unrolled = UnrollForLoops()(prefix)
        for instruction in after:
            unrolled.append(instruction)
    else:
        depth = -1 if change == "move" else 2
        unrolled = UnrollForLoops(max_target_depth=depth)(local[0])
    first, second, *rest = unrolled.data
    assert [item.operation.name for item in unrolled.data[:3]] == [
        "measure",
        "measure",
        "barrier",
    ]
    assert rest[1].operation.name == ("measure" if change == "move" else "for_loop")

    changed = unrolled.copy_empty_like()
    if change not in {"remove_loop", "remove_identical_loop"}:
        changed.append(first)
    if change == "replace":
        with changed.if_test((changed.clbits[0], True)):
            changed.x(0)
    for instruction in rest:
        changed.append(instruction)
    if change == "move":
        changed.append(second)
    local[0] = changed
    ops = remap_remote_ops_to_routed(program.remote_ops, local)

    diagnostic = (
        "contradictory orders"
        if change == "move"
        else "unrolled local for loop.*measurement"
    )
    with pytest.raises(ValueError, match=diagnostic):
        reassemble_distributed_program(mapped, local, ops, arch)


@pytest.mark.parametrize("change", ["add", "remove_direct"])
def test_reassembly_checks_unrolled_measurement_count_in_one_owner_run(
    change: str,
) -> None:
    from qiskit.transpiler.passes import UnrollForLoops

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys, 1)
    with mapped.for_loop(range(2)):
        mapped.measure(0, 0)
    mapped.x(0)
    mapped.measure(0, 0)

    program = split_into_qpus(mapped, arch)
    local = dict(program.local_circuits)
    unrolled = local[0] = UnrollForLoops()(local[0])
    merged = reassemble_distributed_program(mapped, local, program.remote_ops, arch)
    assert merged.count_ops()["measure"] == 3

    if change == "add":
        unrolled.x(0)
        unrolled.measure(0, 0)
        diagnostic = "unexpected measurement"
    else:
        del unrolled.data[-1]
        diagnostic = "missing a mapped measurement"
    with pytest.raises(ValueError, match=diagnostic):
        reassemble_distributed_program(mapped, local, program.remote_ops, arch)


@pytest.mark.parametrize("representation", ["split", "routed", "openqasm"])
def test_reassembly_keeps_implicit_condition_after_its_measurement(
    representation: str,
) -> None:
    from qiskit.circuit import IfElseOp

    from quport.distributed import (
        _hold_cross_qpu_order,
        _release_order_barriers,
        _route_local_program,
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
    )

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.x(3)
    mapped.measure(3, 0)
    mapped.reset(3)
    body = QuantumCircuit(1)
    body.x(0)
    mapped.append(IfElseOp((mapped.clbits[0], 1), body), [0])
    mapped.cx(0, 3)
    mapped.measure(0, 0)
    assert not mapped.data[3].clbits
    program = split_into_qpus(mapped, arch)
    circuits, remote_ops = program.local_circuits, program.remote_ops

    if representation == "routed":
        circuits = {}
        for qpu, (local, label) in _hold_cross_qpu_order(program, mapped, arch).items():
            block = arch.block_of_qpu(qpu)
            routed = _route_local_program(
                local,
                arch.build_intra_coupling_map(qpu),
                block.compute + block.comm,
                order_label=label,
                basis_gates=["cx", "rz", "sx", "x"],
                optimization_level=0,
                layout_method="trivial",
                routing_method="sabre",
                seed_transpiler=0,
            )
            circuits[qpu] = _release_order_barriers(routed, label)
        remote_ops = remap_remote_ops_to_routed(remote_ops, circuits)
    elif representation == "openqasm":
        pytest.importorskip("qiskit_qasm3_import")
        from qiskit import qasm3

        circuits = {
            qpu: qasm3.loads(qasm3.dumps(circuit)) for qpu, circuit in circuits.items()
        }

    merged = reassemble_distributed_program(mapped, circuits, remote_ops, arch)
    order = [instruction.operation.name for instruction in merged.data]
    measurements = [index for index, name in enumerate(order) if name == "measure"]
    assert measurements[0] < order.index("if_else") < measurements[1]
    assert measurements[0] < order.index("reset") < order.index("cx")


@pytest.mark.parametrize("kind", ["expression", "switch", "while"])
def test_reassembly_keeps_implicit_remote_reads_before_overwrites(kind: str) -> None:
    from qiskit.circuit import BreakLoopOp, IfElseOp, SwitchCaseOp, WhileLoopOp
    from qiskit.circuit.classical import expr

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(3, 2)
    mapped = QuantumCircuit(arch.n_phys, 1)
    bit = mapped.clbits[0]
    body = QuantumCircuit(2)
    body.cx(0, 1)
    if kind == "expression":
        operation = IfElseOp(expr.logic_not(bit), body)
    elif kind == "switch":
        operation = SwitchCaseOp(mapped.cregs[0], [(0, body)])
    else:
        body.append(BreakLoopOp(2, 0), body.qubits)
        operation = WhileLoopOp((bit, 0), body)
    mapped.append(operation, [0, 3])
    mapped.x(6)
    mapped.measure(6, 0)
    program = split_into_qpus(mapped, arch)
    assert not program.remote_ops[0].clbits

    merged = reassemble_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch
    )
    order = [instruction.operation.name for instruction in merged.data]
    assert order.index(operation.name) < order.index("measure")


def test_reassembly_rejects_a_condition_reading_an_unknown_classical_bit() -> None:
    from qiskit.circuit import Clbit, IfElseOp

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys, 1)
    body = QuantumCircuit(1)
    body.x(0)
    mapped.append(IfElseOp((mapped.clbits[0], 1), body), [0])
    program = split_into_qpus(mapped, arch)
    local = program.local_circuits[0]
    local.data[0] = local.data[0].replace(operation=IfElseOp((Clbit(), 1), body))

    with pytest.raises(
        ValueError, match="classical bits the mapped circuit does not have"
    ):
        reassemble_distributed_program(
            mapped, program.local_circuits, program.remote_ops, arch
        )


def test_compact_local_routing_keeps_nested_classical_scopes() -> None:
    from quport import compile_distributed
    from quport.distributed import reassemble_distributed_program

    body = QuantumCircuit(1, 2)
    with body.if_test((body.clbits[1], 0)):
        body.x(0)
    input_circuit = QuantumCircuit(4, 4)
    input_circuit.if_test((input_circuit.clbits[3], 1), body, [2], [3, 1])

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        optimization_level=0,
    )
    result = compile_distributed(input_circuit, cfg, seed=0)
    merged = reassemble_distributed_program(
        result.physical_circuit,
        result.local_routed,
        result.routed_remote_ops,
        MultiQPUArchitecture(cfg),
    )

    assert merged == result.physical_circuit
    outer = merged.data[0].operation
    block = outer.blocks[0]
    inner = block.data[0].operation
    assert outer.condition == (merged.clbits[3], 1)
    assert inner.condition == (block.clbits[1], 0)


@pytest.mark.parametrize(
    "kind", ["legacy", "expression", "switch", "while", "nested", "nested operation"]
)
def test_persisted_manifest_detects_changed_remote_control(kind: str) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit import BreakLoopOp, IfElseOp, SwitchCaseOp, WhileLoopOp
    from qiskit.circuit.classical import expr
    from qiskit.circuit.controlflow import CASE_DEFAULT

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)

    def circuit(choice: int) -> QuantumCircuit:
        mapped = QuantumCircuit(arch.n_phys, 4)
        body = QuantumCircuit(2)
        body.cx(0, 1)
        if kind in {"nested", "nested operation"}:
            block = QuantumCircuit(2, 2)
            if kind == "nested":
                block.if_test((block.clbits[1], choice), body, [0, 1], [])
            else:
                control = IfElseOp if choice == 0 else WhileLoopOp
                block.append(control((block.clbits[1], 1), body), [0, 1])
            mapped.if_test((mapped.clbits[3], 1), block, [0, 3], [3, 1])
            return mapped
        bit = mapped.clbits[0]
        if kind == "switch":
            selector = expr.index(mapped.cregs[0], 0)
            operation = SwitchCaseOp(
                selector, [(choice, body), (CASE_DEFAULT, QuantumCircuit(2))]
            )
        elif kind == "while":
            body.append(BreakLoopOp(2, 0), body.qubits)
            operation = WhileLoopOp((bit, choice), body)
        else:
            condition = (
                expr.logic_and(bit, expr.equal(mapped.clbits[1], bool(choice)))
                if kind == "expression"
                else (bit, choice)
            )
            operation = IfElseOp(condition, body)
        mapped.append(operation, [0, 3])
        return mapped

    original = circuit(0)
    program = split_into_qpus(original, arch)
    op = program.remote_ops[0]
    saved = json.loads(json.dumps(op.to_dict()))
    persisted = replace(op, params=tuple(saved["params"]), control=saved["control"])
    assert saved["control"] != split_into_qpus(circuit(1), arch).remote_ops[0].control
    if kind == "switch":
        assert saved["control"]["cases"] == [[0], [None]]

    assert (
        reassemble_distributed_program(
            original, program.local_circuits, [persisted], arch
        )
        == original
    )
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            circuit(1), program.local_circuits, [persisted], arch
        )

    legacy = replace(persisted, control=None, source_operands=())
    assert "control" not in legacy.to_dict()
    assert (
        reassemble_distributed_program(original, program.local_circuits, [legacy], arch)
        == original
    )


@pytest.mark.parametrize("nested", [False, True])
def test_persisted_remote_unused_unsigned_index_checks_its_source_declaration(
    tmp_path: Path, nested: bool
) -> None:
    import json
    from copy import deepcopy
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import ForLoopOp
    from typer import BadParameter

    from quport._qasm_import import _supports_uint_loop_variables
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    loop = "for uint[8] i in [0:2] { cx q[0], q[3]; }"
    statement = f"if (c[0]) {{ {loop} }}" if nested else loop
    source = (
        'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
        f"qubit[{arch.n_phys}] q;\nbit[1] c;\n{statement}\n"
    )
    path = tmp_path / "mapped.qasm"

    def read(qasm: str) -> QuantumCircuit:
        path.write_text(qasm, encoding="utf-8")
        return _load_qasm_circuit(path)

    mapped = read(source)
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (saved,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    control = saved["control"]
    params = saved["params"]
    loop_record = control["nested"][0]["control"] if nested else control
    declaration = {"kind": "loop_index", "type": "Uint", "width": 8}
    assert loop_record["loop_index"] == declaration
    if not nested:
        assert params[1] == declaration
    manifest = replace(program.remote_ops[0], params=tuple(params), control=control)
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    assert reassemble_distributed_program(mapped, local, [manifest], arch) == mapped
    exported = qasm3_text(mapped)
    assert "for uint[8] " in exported
    reloaded = read(exported)
    assert reassemble_distributed_program(reloaded, local, [manifest], arch) == reloaded

    with pytest.raises(BadParameter, match="does not fit its declared unsigned width"):
        read(source.replace("uint[8]", "uint[1]"))

    for changed in (
        source.replace("uint[8]", "uint[7]"),
        source.replace("uint[8]", "int"),
        source.replace("[0:2]", "[0:3]"),
        source.replace("cx q[0]", "rx(i) q[0]; cx q[0]"),
    ):
        with pytest.raises(
            ValueError, match="different classical control|gives parameters"
        ):
            reassemble_distributed_program(read(changed), local, [manifest], arch)

    if not nested and not _supports_uint_loop_variables():
        # A copied declaration cannot authorize a different iteration set.
        changed = mapped.copy()
        (instruction,) = changed.data
        _, binder, body = instruction.operation.params
        changed.data[0] = instruction.replace(
            operation=ForLoopOp(range(4), binder, body)
        )
        altered_control = deepcopy(control)
        altered_control["index_set"]["last"] = 3
        altered = replace(
            manifest,
            params=(altered_control["index_set"], *manifest.params[1:]),
            control=altered_control,
        )
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(changed, local, [altered], arch)
        assert "for uint[8] " not in qasm3_text(changed)


def test_qasm3_text_keeps_an_unused_unsigned_index_through_export_rewrites(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import ClassicalRegister, ForLoopOp, Qubit

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    path = tmp_path / "loop.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; '
        "for uint[8] i in [2:-1:0] { x q; }",
        encoding="utf-8",
    )
    mapped = _load_qasm_circuit(path)
    values, index, body = mapped.data[0].operation.params
    # An idle formal wire needs padding and a colliding name needs a fresh binder.
    body.add_bits([Qubit()])
    circuit = QuantumCircuit(2)
    circuit.add_register(ClassicalRegister(1, index.name))
    circuit.append(ForLoopOp(values, index, body), circuit.qubits)

    source = qasm3_text(circuit)
    assert "for uint[8] quport_loop_index0 in [2:-1:0]" in source
    assert "delay[0dt] q[1];" in source
    assert index.name in source
    assert len(body.data) == 1


def test_persisted_manifest_keeps_remote_uint_loop_indices_in_scope() -> None:
    import json
    from copy import deepcopy
    from dataclasses import replace

    from qiskit.circuit.classical import expr

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)

    def circuit(
        name: str, value: int, *, stop: int, inner_count: int = 2
    ) -> QuantumCircuit:
        index = _uint_loop_index(name)
        mapped = QuantumCircuit(arch.n_phys)
        with mapped.for_loop(range(0, stop, 2), index):
            with mapped.for_loop(range(inner_count)):
                with mapped.if_test(expr.equal(index, value)):
                    mapped.cx(0, 3)
        return mapped

    original = circuit("index", 2, stop=8)
    program = split_into_qpus(original, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    persisted = replace(
        operation, params=tuple(saved["params"]), control=saved["control"]
    )
    index_record = {"kind": "loop_index", "type": "Uint", "width": 8}
    assert saved["params"][1] == index_record
    inner_loop = saved["control"]["nested"][0]["control"]
    condition = inner_loop["nested"][0]["control"]["condition"]
    assert inner_loop["index_set"] == {"start": 0, "last": 1, "step": 1}
    assert condition["left"] == index_record | {"depth": 0}

    # The reloaded circuit has fresh classical identities, and can spell the
    # end of the range differently while still computing the same sequence.
    reloaded = circuit("renamed", 2, stop=7)
    assert reloaded.data[0].operation.params[1] != original.data[0].operation.params[1]
    merged = reassemble_distributed_program(
        reloaded, program.local_circuits, [persisted], arch
    )
    assert merged == reloaded
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            circuit("index", 4, stop=8), program.local_circuits, [persisted], arch
        )
    changed_range = circuit("index", 2, stop=8, inner_count=3)
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            changed_range, program.local_circuits, [persisted], arch
        )
    partial = deepcopy(saved["control"])
    del partial["nested"][0]["control"]["index_set"]
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            reloaded,
            program.local_circuits,
            [replace(persisted, control=partial)],
            arch,
        )
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            reloaded,
            program.local_circuits,
            [replace(persisted, control=None, source_operands=())],
            arch,
        )
    legacy_control = {
        "loop_index": index_record,
        "index_set": {"start": 0, "last": 6, "step": 2},
        "nested": [
            {
                "block": 0,
                "instruction": 0,
                "control": {
                    "nested": [
                        {
                            "block": 0,
                            "instruction": 0,
                            "control": {"condition": condition},
                        }
                    ]
                },
            }
        ],
    }
    legacy = replace(persisted, control=legacy_control, source_operands=())
    for earlier_mapped in (reloaded, changed_range):
        assert (
            reassemble_distributed_program(
                earlier_mapped, program.local_circuits, [legacy], arch
            )
            == earlier_mapped
        )


@pytest.mark.parametrize("uses_parameter", [False, True])
def test_persisted_ordinary_loop_keeps_its_range_through_qasm(
    uses_parameter: bool, tmp_path: Path
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit import ForLoopOp, Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    pytest.importorskip("qiskit_qasm3_import")
    arch = _wide_gate_arch(2, 2)
    index = Parameter("index") if uses_parameter else None

    def circuit(inner_count: int) -> QuantumCircuit:
        gates = QuantumCircuit(2)
        gates.cx(0, 1)
        if index is not None:
            gates.rx(index, 0)
        body = QuantumCircuit(2)
        body.append(ForLoopOp(range(inner_count), None, gates), [0, 1])
        mapped = QuantumCircuit(arch.n_phys)
        mapped.append(ForLoopOp(range(0, 8, 2), index, body), [0, 3])
        return mapped

    original = circuit(2)
    program = split_into_qpus(original, arch)
    (operation,) = program.remote_ops
    payload = json.loads(json.dumps(operation.to_dict()))
    persisted = replace(
        operation, params=tuple(payload["params"]), control=payload["control"]
    )
    assert payload["params"][1] == (
        {"kind": "loop_parameter", "used": True} if uses_parameter else None
    )

    path = tmp_path / "ordinary.qasm"
    path.write_text(qasm3_text(original), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    assert reloaded.data[0].operation.params[1] != index
    assert (
        reassemble_distributed_program(
            reloaded, program.local_circuits, [persisted], arch
        )
        == reloaded
    )
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            circuit(3), program.local_circuits, [persisted], arch
        )

    earlier = replace(
        operation,
        params=tuple(original.data[0].operation.params),
        control=None,
        source_operands=(),
    )
    old_payload = json.loads(json.dumps(earlier.to_dict()))
    earlier = replace(earlier, params=tuple(old_payload["params"]))
    assert (
        reassemble_distributed_program(
            original, program.local_circuits, [earlier], arch
        )
        == original
    )


@pytest.mark.parametrize("uses_parameter", [False, True])
def test_persisted_loop_with_rational_phase_keeps_index_usage(
    uses_parameter: bool, tmp_path: Path
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import RemoteOp, qasm3_text, reassemble_distributed_program

    pytest.importorskip("qiskit_qasm3_import")
    arch = _wide_gate_arch(2, 2)
    index, drive, theta = (Parameter(name) for name in ("index", "drive", "theta"))
    mapped = QuantumCircuit(arch.n_phys, 1)
    with mapped.for_loop(range(1, 3), index):
        mapped.append(GlobalPhaseGate((index if uses_parameter else theta) / drive), [])
        mapped.cx(0, 3)

    program = split_into_qpus(mapped, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    legacy_index = {"kind": "loop_parameter"}
    active = legacy_index | {"used": True}
    expected = active if uses_parameter else None
    assert saved["params"][1] == saved["control"]["loop_index"] == expected
    persisted = replace(
        operation, params=tuple(saved["params"]), control=saved["control"]
    )

    path = tmp_path / "phase.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    assert (
        reassemble_distributed_program(
            reloaded, program.local_circuits, [persisted], arch
        )
        == reloaded
    )
    (reloaded_operation,) = split_into_qpus(reloaded, arch).remote_ops
    reloaded_record = reloaded_operation.to_dict()
    assert (
        reloaded_record["params"][1]
        == reloaded_record["control"]["loop_index"]
        == expected
    )

    def with_index_record(record: object) -> RemoteOp:
        return replace(
            persisted,
            params=(saved["params"][0], record, saved["params"][2]),
            control=saved["control"] | {"loop_index": record},
        )

    if uses_parameter:
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(
                reloaded, program.local_circuits, [with_index_record(None)], arch
            )
    else:
        # Older writers could label the importer's tracked dummy as active.
        legacy = with_index_record(legacy_index)
        segments = [
            {key: value for key, value in segment.items() if key != "symbolic_bindings"}
            for segment in legacy.control["phase_segments"]
        ]
        legacy = replace(legacy, control=legacy.control | {"phase_segments": segments})
        path.write_text(
            "\n".join(
                line
                for line in qasm3_text(mapped).splitlines()
                if "quport: phase binding" not in line
            )
            + "\n",
            encoding="utf-8",
        )
        legacy_reloaded = _load_qasm_circuit(path)
        assert (
            reassemble_distributed_program(
                legacy_reloaded, program.local_circuits, [legacy], arch
            )
            == legacy_reloaded
        )
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(
                reloaded,
                program.local_circuits,
                [replace(legacy, control=persisted.control)],
                arch,
            )


@pytest.mark.parametrize("denominator", ["", "/drive"])
def test_persisted_loop_rejects_index_removal_with_opaque_phase(
    denominator: str, tmp_path: Path
) -> None:
    import json
    from dataclasses import replace

    from quport.cli import _load_qasm_circuit
    from quport.distributed import reassemble_distributed_program

    pytest.importorskip("qiskit_qasm3_import")
    arch = _wide_gate_arch(2, 2)
    path = tmp_path / "phase.qasm"
    qasm = (
        "OPENQASM 3.0;\n"
        'include "stdgates.inc";\n'
        "input float[64] theta;\n"
        "input float[64] drive;\n"
        f"qubit[{arch.n_phys}] q;\n"
        "for int index in [1:2] {\n"
        f"  gphase(index + theta**9{denominator});\n"
        "  cx q[0], q[3];\n"
        "}\n"
    )
    path.write_text(qasm, encoding="utf-8")
    original = _load_qasm_circuit(path)
    program = split_into_qpus(original, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    assert saved["params"][1] == {"kind": "loop_parameter", "used": True}
    assert not any(
        key.endswith("expressions") for key in saved["control"]["phase_segments"][0]
    )
    persisted = replace(
        operation, params=tuple(saved["params"]), control=saved["control"]
    )
    legacy_index = {"kind": "loop_parameter"}
    legacy = replace(
        persisted,
        params=(saved["params"][0], legacy_index, saved["params"][2]),
        control=saved["control"] | {"loop_index": legacy_index},
    )
    assert (
        reassemble_distributed_program(original, program.local_circuits, [legacy], arch)
        == original
    )

    path.write_text(qasm.replace("index + theta", "theta"), encoding="utf-8")
    modified = _load_qasm_circuit(path)
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(
            modified, program.local_circuits, [persisted], arch
        )
    if not denominator:
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(
                modified, program.local_circuits, [legacy], arch
            )


@pytest.mark.parametrize("routed", [False, True])
def test_persisted_remote_control_recovers_formal_operand_order(
    routed: bool, tmp_path: Path
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit import ForLoopOp
    from qiskit.quantum_info import Operator
    from qiskit.transpiler.passes import UnrollForLoops

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        RemoteOp,
        qasm3_text,
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
        write_distributed_program,
    )

    pytest.importorskip("qiskit_qasm3_import")
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        optimization_level=0,
    )
    arch = MultiQPUArchitecture(cfg)

    def source(order: list[int]) -> QuantumCircuit:
        circuit = QuantumCircuit(arch.n_phys)
        circuit.cx(0, 2)
        body = QuantumCircuit(3)
        body.cx(order.index(0), order.index(3))
        body.cx(order.index(2), order.index(0))
        circuit.append(ForLoopOp(range(2), None, body), order)
        return circuit

    def read_source(circuit: QuantumCircuit) -> QuantumCircuit:
        path = tmp_path / "mapped.qasm"
        path.write_text(qasm3_text(circuit), encoding="utf-8")
        return _load_qasm_circuit(path)

    def order(circuit: QuantumCircuit) -> list[int]:
        return [circuit.find_bit(qubit).index for qubit in circuit.data[1].qubits]

    # Choose a formal order different from what this importer reconstructs.
    reloaded_order = order(read_source(source([0, 2, 3])))
    local_order = [phys for phys in reversed(reloaded_order) if phys != 3]
    original_order = local_order + [3] if reloaded_order[0] == 3 else [3] + local_order
    original = source(original_order)
    reloaded = read_source(original)
    assert order(reloaded) == reloaded_order
    assert original_order != reloaded_order

    program = split_into_qpus(original, arch)
    original_operation = program.remote_ops[0]
    local = program.local_circuits
    (operation,) = program.remote_ops
    if routed:
        local = _route_locally(program, cfg)
        (operation,) = remap_remote_ops_to_routed(program.remote_ops, local)
        assert operation.operands != original_operation.operands
    assert operation.source_operands == tuple(original_order)
    assert operation.qpu0 == arch.qpu_of_phys(original_order[0])

    files = write_distributed_program(
        DistributedProgram(local_circuits=local, remote_ops=[operation]),
        tmp_path / "qpus",
    )
    (saved,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert saved["source_operands"] == original_order
    saved["operands"] = tuple((item["qpu"], item["phys"]) for item in saved["operands"])
    saved["markers"] = tuple((item["qpu"], item["marker"]) for item in saved["markers"])
    saved["source_operands"] = tuple(saved["source_operands"])
    manifest = RemoteOp(**saved)
    reloaded_local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in local}
    merged = reassemble_distributed_program(
        reloaded, reloaded_local, [manifest], arch, restore_layout=False
    )
    expected = reassemble_distributed_program(
        original, local, [operation], arch, restore_layout=False
    )
    unroll = UnrollForLoops()
    assert Operator(unroll(merged)).equiv(Operator(unroll(expected)))
    restored = reassemble_distributed_program(reloaded, local, [manifest], arch)
    assert Operator(unroll(restored)).equiv(Operator(unroll(original)))

    # A changed source slot changes the association even within one QPU.
    first, second = [original_order.index(phys) for phys in local_order]
    mismatched_order = list(original_order)
    mismatched_order[first], mismatched_order[second] = (
        mismatched_order[second],
        mismatched_order[first],
    )
    bad_source = replace(manifest, source_operands=tuple(mismatched_order))
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(reloaded, reloaded_local, [bad_source], arch)

    tampered = original.copy_empty_like()
    tampered.append(original.data[0])
    tampered.append(original.data[1].operation, mismatched_order)
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(tampered, reloaded_local, [manifest], arch)

    reversed_marker = list(manifest.operands)
    reversed_marker[first], reversed_marker[second] = (
        reversed_marker[second],
        reversed_marker[first],
    )
    bad_marker = replace(manifest, operands=tuple(reversed_marker))
    with pytest.raises(ValueError, match="does not match these programs"):
        reassemble_distributed_program(reloaded, reloaded_local, [bad_marker], arch)

    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            original, reloaded_local, [replace(manifest, source_operands=())], arch
        )

    assert manifest.control is not None
    legacy = replace(
        manifest,
        source_operands=(),
        control={
            key: manifest.control[key]
            for key in ("operation", "loop_index", "index_set")
        },
    )
    reassemble_distributed_program(original, reloaded_local, [legacy], arch)
    with pytest.raises(ValueError, match="first operands on distinct QPUs"):
        reassemble_distributed_program(reloaded, reloaded_local, [legacy], arch)


@pytest.mark.parametrize("authored_delay", [False, True])
@pytest.mark.parametrize("cross_qpu_body", [False, True])
def test_reassembly_preserves_idle_formal_operands_in_reloaded_loops(
    tmp_path: Path, authored_delay: bool, cross_qpu_body: bool
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Delay, ForLoopOp
    from qiskit.quantum_info import Operator
    from qiskit.transpiler.passes import UnrollForLoops

    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys)
    body = QuantumCircuit(4)
    body.cx(0, 1)
    body.barrier(0, 1)
    if authored_delay:
        body.delay(0, 2)
    operands = [0, 3, 4, 1] if cross_qpu_body else [0, 1, 4, 3]
    source.append(ForLoopOp(range(3), None, body), operands)
    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path)
    (saved,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(program.remote_ops[0], params=tuple(saved["params"]))
    local = {
        qpu: qasm3.loads(files[f"qpu_{qpu}"].read_text(encoding="utf-8"))
        for qpu in program.local_circuits
    }

    exported = qasm3_text(source)
    reloaded = qasm3.loads(exported)
    assert set(reloaded.data[0].qubits) == {reloaded.qubits[i] for i in operands}
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    restored = merged.data[0]
    restored_body = restored.operation.blocks[0]
    padding_wires = [
        merged.find_bit(
            restored.qubits[restored_body.find_bit(item.qubits[0]).index]
        ).index
        for item in restored_body.data
        if isinstance(item.operation, Delay) and item.operation.duration == 0
    ]
    assert set(padding_wires) == set(operands[2:])
    assert len(padding_wires) == 2
    assert len(body.data) == 2 + authored_delay
    assert [item.operation.name for item in restored_body.data] == [
        "cx",
        "barrier",
        "delay",
        "delay",
    ]
    unroll = UnrollForLoops()
    assert Operator(unroll(merged)) == Operator(unroll(source))

    generated = f"delay[0dt] q[{operands[-1]}];"
    changed = qasm3.loads(exported.replace(generated, generated.replace("0dt", "1dt")))
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(changed, local, [manifest], arch)
    shortened = qasm3.loads(exported.replace(generated, ""))
    with pytest.raises(ValueError, match="source_operands do not match"):
        reassemble_distributed_program(shortened, local, [manifest], arch)


def test_qasm3_pads_an_idle_formal_operand_only_once_across_arms() -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3

    from quport.distributed import qasm3_text

    source = QuantumCircuit(3, 1)
    true_body = QuantumCircuit(3, 1)
    false_body = true_body.copy_empty_like()
    true_body.x(0)
    false_body.h(1)
    source.if_else((source.clbits[0], 0), true_body, false_body, [0, 1, 2], [0])

    restored = qasm3.loads(qasm3_text(source)).data[0]
    assert len(restored.qubits) == 3
    first, second = restored.operation.blocks
    assert [item.operation.name for item in first.data] == ["x", "delay"]
    assert [item.operation.name for item in second.data] == ["h"]


def test_persisted_remote_conditional_keeps_an_explicit_empty_else(
    tmp_path: Path,
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3

    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    true_body = QuantumCircuit(3, 1)
    false_body = true_body.copy_empty_like()
    true_body.cx(0, 1)
    source.if_else((source.clbits[0], 1), true_body, false_body, [0, 3, 4], [0])
    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path)
    (saved,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(program.remote_ops[0], params=tuple(saved["params"]))
    local = {
        qpu: qasm3.loads(files[f"qpu_{qpu}"].read_text(encoding="utf-8"))
        for qpu in program.local_circuits
    }

    reloaded = qasm3.loads(qasm3_text(source))
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    (instruction,) = merged.data
    assert {merged.find_bit(qubit).index for qubit in instruction.qubits} == {0, 3, 4}
    _, restored_else = instruction.operation.blocks
    assert not restored_else.data
    assert restored_else.global_phase == 0
    assert not false_body.data


@pytest.mark.parametrize("false_body", ["empty", "scalar identity", "nonzero phase"])
def test_qasm3_preserves_a_qubitless_explicit_else(false_body: str) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3

    from quport.distributed import qasm3_text

    source = QuantumCircuit(0, 1)
    first = QuantumCircuit(0, 1)
    first.global_phase = 0.25
    second = QuantumCircuit(0, 1)
    if false_body == "scalar identity":
        second.append(QuantumCircuit(0).to_gate(), [])
    if false_body == "nonzero phase":
        second.global_phase = 0.125
    source.if_else((source.clbits[0], 1), first, second, [], [0])

    exported = qasm3_text(source)
    assert exported.count("gphase(") == 2
    reloaded = qasm3.loads(exported)
    restored_first, restored_second = reloaded.data[0].operation.blocks
    assert restored_first.global_phase == 0.25
    assert restored_second.global_phase == second.global_phase
    assert not restored_second.data
    assert not reloaded.num_qubits


@pytest.mark.parametrize("with_loose_bit", [False, True])
def test_persisted_remote_control_recovers_classical_operands(
    with_loose_bit: bool, tmp_path: Path
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Clbit, ForLoopOp

    from quport.distributed import (
        RemoteOp,
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)

    def source(read: int = 0, destination: int = 2) -> QuantumCircuit:
        if with_loose_bit:
            circuit = QuantumCircuit(arch.n_phys)
            circuit.add_register(ClassicalRegister(1, "first"))
            circuit.add_register(ClassicalRegister(1, "second"))
            circuit.add_bits([Clbit()])
        else:
            circuit = QuantumCircuit(arch.n_phys, 3)
        order = [2, 0, 1]
        body = QuantumCircuit(2, 3)
        with body.if_test((body.clbits[order.index(read)], 1)):
            body.x(0)
            body.measure(0, order.index(destination))
        body.measure(1, order.index(1))
        body.measure(0, order.index(0))
        body.measure(1, order.index(2))
        circuit.append(ForLoopOp(range(2), None, body), [0, 3], order)
        return circuit

    mapped = source()
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "qpus")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    record["operands"] = [(item["qpu"], item["phys"]) for item in record["operands"]]
    record["markers"] = [(item["qpu"], item["marker"]) for item in record["markers"]]
    manifest = RemoteOp(**record)
    local = {
        qpu: qasm3.loads(files[f"qpu_{qpu}"].read_text(encoding="utf-8"))
        for qpu in program.local_circuits
    }
    reloaded = qasm3.loads(qasm3_text(mapped))
    assert tuple(reloaded.find_bit(bit).index for bit in reloaded.data[0].clbits) != (
        2,
        0,
        1,
    )
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    assert qasm3_text(merged) == qasm3_text(reloaded)

    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            qasm3.loads(qasm3_text(source(read=1))), local, [manifest], arch
        )
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            qasm3.loads(qasm3_text(source(destination=0))), local, [manifest], arch
        )
    with pytest.raises(ValueError, match="names classical bits"):
        reassemble_distributed_program(
            reloaded, local, [replace(manifest, clbits=(0, 2, 1))], arch
        )
    assert manifest.control is not None
    modified = dict(manifest.control)
    first, second, last = modified["source_clbits"]
    modified["source_clbits"] = [[first[0], second[1]], [second[0], first[1]], last]
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            reloaded, local, [replace(manifest, control=modified)], arch
        )


def test_reassembly_preserves_an_operandless_barrier_in_a_remote_loop(
    tmp_path: Path,
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Barrier, ForLoopOp

    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys)
    body = QuantumCircuit(3)
    body.cx(0, 1)
    body.append(Barrier(0), [])
    operands = [0, 3, 1]
    source.append(ForLoopOp(range(3), None, body), operands)
    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path)
    (saved,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    (operation,) = program.remote_ops
    assert saved["control"]["nested"][1] == {
        "block": 0,
        "instruction": 1,
        "control": {"qubits": [[0, 0], [3, 1], [1, 2]], "operation": "barrier"},
    }
    manifest = replace(
        operation, params=tuple(saved["params"]), control=saved["control"]
    )
    local = {
        qpu: qasm3.loads(files[f"qpu_{qpu}"].read_text(encoding="utf-8"))
        for qpu in program.local_circuits
    }

    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    reloaded = qasm3.load(path)
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    (loop,) = merged.data
    restored_body = loop.operation.blocks[0]
    barrier = restored_body.data[1]
    assert isinstance(barrier.operation, Barrier)
    assert [
        merged.find_bit(loop.qubits[restored_body.find_bit(qubit).index]).index
        for qubit in barrier.qubits
    ] == operands

    legacy_control = saved["control"] | {"nested": saved["control"]["nested"][:1]}
    legacy = replace(manifest, control=legacy_control)
    reassemble_distributed_program(source, local, [legacy], arch)

    tampered = qasm3.loads(
        path.read_text(encoding="utf-8").replace(
            "barrier q[0], q[3], q[1];", "barrier q[0], q[1];"
        )
    )
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(tampered, local, [manifest], arch)


@pytest.mark.parametrize(
    ("recorded", "replacement"), [("reset", "barrier"), ("barrier", "reset")]
)
def test_remote_bundle_checks_reset_and_barrier_statements(
    tmp_path: Path, recorded: str, replacement: str
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import ForLoopOp

    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]

    def source(statement: str) -> QuantumCircuit:
        circuit = QuantumCircuit(arch.n_phys, 1)
        body = QuantumCircuit(2, 1)
        body.h(0)
        if statement == "reset":
            body.reset(0)
        else:
            body.barrier(0)
        body.cx(0, 1)
        body.measure(1, 0)
        circuit.append(ForLoopOp(range(2), None, body), [0, other], [0])
        return circuit

    original = source(recorded)
    program = split_into_qpus(original, arch)
    files = write_distributed_program(program, tmp_path)
    (saved,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    root_control = saved["control"]
    statement = root_control["nested"][1]["control"]
    measurement = root_control["nested"][3]["control"]
    assert statement["operation"] == recorded
    assert measurement["operation"] == "measure"
    manifest = replace(
        program.remote_ops[0], params=saved["params"], control=root_control
    )
    local = {
        qpu: qasm3.loads(files[f"qpu_{qpu}"].read_text(encoding="utf-8"))
        for qpu in program.local_circuits
    }
    reloaded = qasm3.loads(qasm3_text(original))
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    assert merged.data[0].operation == reloaded.data[0].operation

    changed = qasm3.loads(qasm3_text(source(replacement)))
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(changed, local, [manifest], arch)

    del statement["operation"]
    del measurement["operation"]
    assert reassemble_distributed_program(reloaded, local, [manifest], arch) == merged


def test_persisted_remote_branch_checks_gate_names_and_numeric_angles(
    tmp_path: Path,
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 1)
    theta = Parameter("theta")
    with mapped.if_test((mapped.clbits[0], True)):
        mapped.cx(0, other)
        mapped.rx(0.125, 0)
        mapped.rx(theta - theta, 0)
        mapped.id(0)
        mapped.ry(theta, 0)

    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path)
    (saved,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert saved["control"]["body_gates"] == [
        {"block": 0, "instruction": 0, "gate": "cx", "angles": []},
        {"block": 0, "instruction": 1, "gate": "rx", "angles": [0.125]},
        {"block": 0, "instruction": 2, "gate": "rx", "angles": [0.0]},
        {"block": 0, "instruction": 3, "gate": "u", "angles": [0.0, 0.0, 0.0]},
        {
            "block": 0,
            "instruction": 4,
            "gate": "ry",
            "angles": [{"affine": [["input_" + "theta".encode().hex(), 1, 1]]}],
        },
    ]
    manifest = replace(
        program.remote_ops[0], params=tuple(saved["params"]), control=saved["control"]
    )
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    original = qasm3_text(mapped)
    path = tmp_path / "mapped.qasm"
    path.write_text(original, encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    assert merged.data[0].operation == reloaded.data[0].operation

    legacy_control = {
        key: value for key, value in saved["control"].items() if key != "body_gates"
    }
    legacy = replace(manifest, control=legacy_control)
    assert reassemble_distributed_program(reloaded, local, [legacy], arch) == merged

    for changed in (
        original.replace("  cx ", "  cz "),
        original.replace("rx(0.125)", "rx(0.25)"),
        original.replace("ry(theta)", "ry(-theta)"),
    ):
        assert changed != original
        path.write_text(changed, encoding="utf-8")
        with pytest.raises(ValueError, match="different classical control"):
            reassemble_distributed_program(
                _load_qasm_circuit(path), local, [manifest], arch
            )


@pytest.mark.parametrize(
    "name",
    [
        "2wrapper",
        "test-gate",
        "cx",
        "quport_gate_arg_custom",
        "quport_gate_arg_\u037e",
        "quport_gate_arg_\u0661",
    ],
)
def test_persisted_remote_gate_keeps_its_definition_through_a_qasm_rename(
    tmp_path: Path, name: str
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        RemoteOp,
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    definition = QuantumCircuit(2, name=name)
    definition.h(0)
    definition.cx(0, 1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.append(definition.to_gate(), [0, arch.block_of_qpu(1).compute[0]])
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    record["operands"] = [(item["qpu"], item["phys"]) for item in record["operands"]]
    record["markers"] = [(item["qpu"], item["marker"]) for item in record["markers"]]
    saved = RemoteOp(**record)
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    source = tmp_path / "mapped.qasm"
    source.write_text(qasm3_text(mapped), encoding="utf-8")
    reloaded = _load_qasm_circuit(source)
    assert reloaded.data[0].operation.name != name

    merged = reassemble_distributed_program(reloaded, local, [saved], arch)
    assert Operator(merged).equiv(Operator(mapped))
    assert len(record["definition_sha256"]) == 64
    with pytest.raises(ValueError, match="names gate"):
        reassemble_distributed_program(
            reloaded, local, [replace(saved, name="different_gate")], arch
        )
    with pytest.raises(ValueError, match="names gate"):
        reassemble_distributed_program(
            reloaded, local, [replace(saved, definition_sha256=None)], arch
        )


@pytest.mark.parametrize("form", ["unbound", "bound", "conditioned"])
def test_persisted_generated_two_wire_phases_verify_alias_and_body(
    tmp_path: Path, form: str
) -> None:
    import json
    import re
    from dataclasses import replace

    import numpy as np
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    physical = [arch.block_of_qpu(1).compute[0], 0]
    theta = Parameter("gain-2" if form == "unbound" else "theta")
    value = 0.125
    scales = (-11, 3, -5, 7)
    conditioned = form == "conditioned"
    source = QuantumCircuit(arch.n_phys, int(conditioned))
    for state, scale in enumerate(scales):
        body = QuantumCircuit(name=f"circuit-{100 + state}", global_phase=scale * theta)
        gate = body.to_gate().control(2, ctrl_state=state, annotated=False)
        if conditioned:
            with source.if_test((source.clbits[0], True)):
                source.append(gate, physical)
        else:
            source.append(gate, physical)
    if form == "bound":
        source = source.assign_parameters({theta: value})

    program = split_into_qpus(source, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    records = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    proofs = (
        [record["control"]["body_gates"][0] for record in records]
        if conditioned
        else records
    )
    assert len({proof["definition_sha256"] for proof in proofs}) == 4
    manifest = [
        replace(
            operation,
            params=tuple(record["params"]),
            control=record.get("control"),
            definition_sha256=record.get("definition_sha256"),
        )
        for operation, record in zip(program.remote_ops, records, strict=True)
    ]
    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)
    path.write_text(original, encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    merged = reassemble_distributed_program(loaded, local, manifest, arch)
    candidates = [merged]
    if merged.parameters:
        assert set(merged.parameters) == set(loaded.parameters)
        path.write_text(qasm3_text(merged), encoding="utf-8")
        candidates.append(_load_qasm_circuit(path))
    angles = (value, 1e-16, 5e-309, float(2**53 + 2)) if merged.parameters else (value,)
    for circuit in candidates:
        for angle in angles:
            bound = (
                circuit.assign_parameters({circuit.parameters[0]: angle})
                if circuit.parameters
                else circuit
            )
            expected_phases = [np.exp(1j * (angle * scale)) for scale in scales]
            tolerance = angle * 1e-12 if angle <= 1e-16 else 1e-14
            if conditioned:
                for state, instruction in enumerate(bound.data):
                    wires = [
                        bound.find_bit(qubit).index for qubit in instruction.qubits
                    ]
                    masks = tuple(1 << wires.index(phys) for phys in physical)
                    active = sum(
                        mask for slot, mask in enumerate(masks) if state >> slot & 1
                    )
                    expected = np.eye(4, dtype=complex)
                    expected[active, active] = expected_phases[state]
                    np.testing.assert_allclose(
                        Operator(instruction.operation.blocks[0]).data,
                        expected,
                        rtol=0,
                        atol=tolerance,
                    )
            else:
                expected = np.diag(
                    [
                        expected_phases[(index >> physical[0] & 1) | (index & 1) << 1]
                        for index in range(1 << bound.num_qubits)
                    ]
                )
                np.testing.assert_allclose(
                    Operator(bound).data, expected, rtol=0, atol=tolerance
                )

    if not conditioned:
        # Existing manifests still describe the original names. An alias
        # needs the saved definition proof before it can be accepted.
        legacy = [replace(operation, definition_sha256=None) for operation in manifest]
        reassemble_distributed_program(source, local, legacy, arch)
        with pytest.raises(ValueError, match="names gate"):
            reassemble_distributed_program(loaded, local, legacy, arch)
        unrelated = [replace(manifest[0], name="unrelated"), *manifest[1:]]
        with pytest.raises(ValueError, match="names gate"):
            reassemble_distributed_program(loaded, local, unrelated, arch)

    changed_angle = (
        original.replace("mcphase(0.375)", "mcphase(0.4375)", 1)
        if form == "bound"
        else original.replace("mcphase(3*", "mcphase(8*", 1)
    )
    changes = [
        changed_angle,
        original.replace("  x _gate_q_1;", "  x _gate_q_0;", 2),
        original.replace("_cccircuit_101_o1(", "_unrelated_controlled_gate("),
    ]
    if form != "bound":
        changes.append(
            re.sub(
                r"mcphase\(3\*(\w+)\)",
                r"mcphase(3*(\1 + 1e16) - 3e16)",
                original,
                count=1,
            )
        )
    message = (
        "different classical control"
        if conditioned
        else "different gate definition|names gate"
    )
    for changed in changes:
        assert changed != original
        path.write_text(changed, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            reassemble_distributed_program(
                _load_qasm_circuit(path), local, manifest, arch
            )


@pytest.mark.parametrize(
    ("original", "other_name"),
    [
        ("rx", "rx_0"),
        ("2gain", "rx_0"),
        ("hot-cold", "rx_0"),
        ("the-angle", "the angle"),
    ],
)
def test_persisted_remote_gate_replays_renamed_symbolic_inputs(
    tmp_path: Path, original: str, other_name: str
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        RemoteOp,
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    first, second = Parameter(original), Parameter(other_name)
    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.rzz(first / 2 + second, 0, arch.block_of_qpu(1).compute[0])
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    record["operands"] = [(item["qpu"], item["phys"]) for item in record["operands"]]
    record["markers"] = [(item["qpu"], item["marker"]) for item in record["markers"]]
    saved = RemoteOp(**record)
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    merged = reassemble_distributed_program(reloaded, local, [saved], arch)
    assert reassemble_distributed_program(mapped, local, [saved], arch) == mapped

    aliases = record["qasm_input_aliases"]
    assert aliases[original] != original
    numbers = {original: 0.125, second.name: 0.5}
    bound = merged.assign_parameters(
        {aliases[name]: value for name, value in numbers.items()}
    )
    assert bound.data[0].operation.params == [0.5625]
    assert Operator(bound).equiv(Operator(mapped.assign_parameters(numbers)))
    legacy = replace(saved, qasm_input_aliases=None)
    assert reassemble_distributed_program(mapped, local, [legacy], arch) == mapped
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(reloaded, local, [legacy], arch)

    swapped = replace(
        saved,
        qasm_input_aliases={
            original: aliases[second.name],
            second.name: aliases[original],
        },
    )
    duplicate = replace(
        saved,
        qasm_input_aliases={
            original: aliases[original],
            second.name: aliases[original],
        },
    )
    if other_name == "the angle":
        # Both source spellings have the same escaped stem. Only the argument
        # comparison identifies the correct association after import.
        swapped.to_dict()
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(reloaded, local, [swapped], arch)
    else:
        with pytest.raises(ValueError, match="input alias"):
            swapped.to_dict()
        with pytest.raises(ValueError, match="input alias"):
            reassemble_distributed_program(reloaded, local, [swapped], arch)
    with pytest.raises(ValueError, match="input alias"):
        duplicate.to_dict()
    with pytest.raises(ValueError, match="input alias"):
        reassemble_distributed_program(reloaded, local, [duplicate], arch)
    missing = replace(saved, qasm_input_aliases={original: aliases[original]})
    with pytest.raises(ValueError, match="input aliases do not match"):
        reassemble_distributed_program(reloaded, local, [missing], arch)

    updated = mapped.copy_empty_like()
    updated.rzz(first + second / 2, 0, arch.block_of_qpu(1).compute[0])
    path.write_text(qasm3_text(updated), encoding="utf-8")
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(_load_qasm_circuit(path), local, [saved], arch)


@pytest.mark.parametrize("share_first", [False, True])
def test_persisted_local_only_bundle_uses_mapped_qasm_input_names(
    tmp_path: Path, share_first: bool
) -> None:
    import json

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    first, second = Parameter("rx"), Parameter("rx_0")
    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys)
    mapped.add_register(ClassicalRegister(1, "rx_0_1"))
    definition = QuantumCircuit(1, name="rx_0")
    definition.h(0)
    mapped.rx(first + second if share_first else first, 0)
    mapped.append(definition.to_gate(), [0])
    mapped.ry(second, other)
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    manifest = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert manifest == []
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    from_qasm = reassemble_distributed_program(reloaded, local, manifest, arch)
    from_live = reassemble_distributed_program(mapped, local, manifest, arch)
    source_input_names = program.qasm_input_names
    assert source_input_names is not None
    assert {p.name for p in local[1].parameters} == {source_input_names[second]}
    assert source_input_names[first] != source_input_names[second]
    values = {first: 0.125, second: 0.75}
    loaded_values = {source_input_names[p]: value for p, value in values.items()}
    bound = from_qasm.assign_parameters(loaded_values)
    assert [item.operation.params for item in bound.data if item.operation.params] == [
        [0.875 if share_first else 0.125],
        [0.75],
    ]
    assert Operator(from_live.assign_parameters(values)).equiv(Operator(bound))
    if share_first:
        partly_bound = local[0].assign_parameters({source_input_names[first]: 0.125})
        replayed = reassemble_distributed_program(
            mapped, {0: partly_bound, 1: local[1]}, manifest, arch
        )
        assert Operator(replayed.assign_parameters({second: 0.75})).equiv(
            Operator(bound)
        )

    changed = local[1].assign_parameters(
        {next(iter(local[1].parameters)): Parameter(source_input_names[first])}
    )
    with pytest.raises(
        ValueError, match="provenance does not match the program inputs"
    ):
        reassemble_distributed_program(
            reloaded, {0: local[0], 1: changed}, manifest, arch
        )


def test_bundle_rejects_a_local_input_outside_the_mapped_namespace(
    tmp_path: Path,
) -> None:
    from qiskit.circuit import Parameter

    from quport.distributed import write_distributed_program

    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.rx(Parameter("rx"), 0)
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path)
    before = {path: path.read_bytes() for path in files.values()}

    program.local_circuits[0].ry(Parameter("unexpected_input"), 0)
    with pytest.raises(
        ValueError, match="no OpenQASM input name for 'unexpected_input'"
    ):
        write_distributed_program(program, tmp_path)
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_reassembly_checks_provenance_for_a_coordinated_input_subset(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import RYGate
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import InverseCancellation

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    first, kept, removed = (Parameter(name) for name in ("rx", "rx_0", "rx_0_1"))
    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys)
    mapped.rx(first, 0)
    mapped.rx(kept, other)
    mapped.ry(removed, other)
    mapped.ry(-removed, other)
    program = split_into_qpus(mapped, arch)
    program.local_circuits[1] = PassManager(
        [InverseCancellation([(RYGate(removed), RYGate(-removed))])]
    ).run(program.local_circuits[1])
    assert list(program.local_circuits[1].parameters) == [kept]
    files = write_distributed_program(program, tmp_path / "bundle")
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    (local_input,) = local[1].parameters
    assert local_input.name == removed.name

    names = program.qasm_input_names
    assert names is not None
    bound = reassemble_distributed_program(mapped, local, [], arch).assign_parameters(
        {first: 0.125, kept: 0.75}
    )
    assert [item.operation.params for item in bound.data] == [[0.125], [0.75]]
    local_bound = local[1].assign_parameters({names[kept]: 0.75})
    partly_bound = reassemble_distributed_program(
        mapped, {0: local[0], 1: local_bound}, [], arch
    ).assign_parameters({first: 0.125})
    assert partly_bound == bound

    rewritten = write_distributed_program(
        DistributedProgram(local, []), tmp_path / "rewritten"
    )
    republished = {
        qpu: _load_qasm_circuit(rewritten[f"qpu_{qpu}"])
        for qpu in program.local_circuits
    }
    restored = reassemble_distributed_program(mapped, republished, [], arch)
    assert restored.assign_parameters({first: 0.125, kept: 0.75}) == bound

    raw = {
        qpu: qasm3.loads(files[f"qpu_{qpu}"].read_text(encoding="utf-8"))
        for qpu in program.local_circuits
    }
    with pytest.raises(
        ValueError, match="cannot uniquely identify local OpenQASM inputs"
    ):
        reassemble_distributed_program(mapped, raw, [], arch)

    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    merged = reassemble_distributed_program(reloaded, local, [], arch)
    bound = merged.assign_parameters({names[first]: 0.125, names[kept]: 0.75})
    assert [item.operation.params for item in bound.data] == [[0.125], [0.75]]


@pytest.mark.parametrize(
    ("original", "added", "added_spelling"),
    [("rx", "fresh gain", "_fresh_gain"), ("!gain", "#gain", "__gain_0")],
)
def test_reexported_coordinated_inputs_allow_edits_and_partial_binding(
    tmp_path: Path, original: str, added: str, added_spelling: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        _QASM_COORDINATED_INPUTS,
        _QASM_COORDINATED_INPUTS_KEY,
        qasm3_text,
        write_distributed_program,
    )

    arch = _wide_gate_arch(1, 1)
    angle, bias = Parameter(original), Parameter("bias")
    mapped = QuantumCircuit(arch.n_phys)
    mapped.rx(angle, 0)
    mapped.rz(bias, 0)
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    edited = _load_qasm_circuit(files["qpu_0"]).assign_parameters({"bias": 0.125})
    (inherited,) = edited.parameters
    fresh = Parameter(added)
    edited.ry(fresh, 0)
    path = tmp_path / "edited.qasm"
    path.write_text(qasm3_text(edited), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    names = dict(reloaded.metadata[_QASM_COORDINATED_INPUTS_KEY])
    assert names == {angle.name: inherited.name, fresh.name: added_spelling}
    bound = reloaded.assign_parameters({names[angle.name]: 0.25, added_spelling: 0.5})
    assert [item.operation.params for item in bound.data] == [[0.25], [0.125], [0.5]]
    assert _QASM_COORDINATED_INPUTS not in qasm3_text(bound)

    explicit = {inherited: inherited.name, fresh: added_spelling}
    path.write_text(qasm3_text(edited, _input_names=explicit), encoding="utf-8")
    explicit_names = dict(
        _load_qasm_circuit(path).metadata[_QASM_COORDINATED_INPUTS_KEY]
    )
    assert explicit_names == {
        inherited.name: inherited.name,
        fresh.name: added_spelling,
    }

    edited.ry(angle, 0)
    with pytest.raises(ValueError, match="coordinated OpenQASM input origins"):
        qasm3_text(edited)


@pytest.mark.parametrize("value", [False, True])
def test_legacy_boolean_register_condition_replays_from_qasm(
    tmp_path: Path, value: bool
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 2)
    register = mapped.cregs[0]
    with mapped.if_test((register, value)):
        mapped.x(0)
    with mapped.while_loop((register, value)):
        mapped.cx(0, other)
        mapped.break_loop()

    source = qasm3_text(mapped)
    assert f"if (c == {int(value)})" in source
    assert f"while (c == {int(value)})" in source
    path = tmp_path / "mapped.qasm"
    path.write_text(source, encoding="utf-8")
    loaded = _load_qasm_circuit(path)

    program = split_into_qpus(mapped, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    assert type(record["control"]["condition"]["right"]["value"]) is int
    remote = replace(program.remote_ops[0], control=record["control"])
    local = {qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in range(2)}
    for circuit in (mapped, loaded):
        reassembled = reassemble_distributed_program(circuit, local, [remote], arch)
        assert reassembled == loaded
    # Historical manifests can retain the SDK's bool payload for this Uint.
    record["control"]["condition"]["right"]["value"] = value
    assert reassemble_distributed_program(loaded, local, [remote], arch) == loaded
    record["control"]["condition"]["right"]["value"] = not value
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(loaded, local, [remote], arch)
    assert all(item.operation.condition[1] is value for item in mapped.data)


@pytest.mark.parametrize("edit", ["malformed", "duplicate", "undeclared", "swapped"])
def test_coordinated_qasm_input_provenance_is_checked(
    tmp_path: Path, edit: str
) -> None:
    import json

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from typer import BadParameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        _QASM_COORDINATED_INPUTS,
        reassemble_distributed_program,
        write_distributed_program,
    )

    first, second = Parameter("the-angle"), Parameter("the angle")
    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.rx(first + 2 * second, 0)
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path)
    path = files["qpu_0"]
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    original = lines[1].removeprefix(_QASM_COORDINATED_INPUTS).strip()
    aliases = json.loads(bytes.fromhex(original).decode("ascii"))
    if edit == "duplicate":
        aliases[1][0] = aliases[0][0]
    elif edit == "undeclared":
        aliases[1][1] = "_the_angle_99"
    elif edit == "swapped":
        aliases[0][0], aliases[1][0] = aliases[1][0], aliases[0][0]
    payload = (
        "invalid" if edit == "malformed" else json.dumps(aliases).encode("ascii").hex()
    )
    lines[1] = f"{_QASM_COORDINATED_INPUTS} {payload}\n"
    path.write_text("".join(lines), encoding="utf-8")
    if edit != "swapped":
        with pytest.raises(BadParameter, match="coordinated OpenQASM input provenance"):
            _load_qasm_circuit(path)
        return

    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    with pytest.raises(ValueError, match="provenance does not match the mapped source"):
        reassemble_distributed_program(mapped, local, [], arch)


def test_coordinated_qasm_replays_an_input_with_an_empty_original_name(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        reassemble_distributed_program,
        write_distributed_program,
    )

    angle = Parameter("")
    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.rx(angle, 0)
    files = write_distributed_program(split_into_qpus(mapped, arch), tmp_path)
    local = _load_qasm_circuit(files["qpu_0"])
    assert [parameter.name for parameter in local.parameters] == ["_"]
    merged = reassemble_distributed_program(mapped, {0: local}, [], arch)
    assert merged.assign_parameters({angle: 0.375}).data[0].operation.params == [0.375]


@pytest.mark.parametrize(
    ("name", "legacy", "modern"),
    [("café", "café", "_caf_"), ("café-shift", "_café_shift", "_caf__shift")],
)
def test_coordinated_qasm_replays_unicode_input_spelling_across_exporters(
    tmp_path: Path, name: str, legacy: str, modern: str
) -> None:
    import json

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        _QASM_COORDINATED_INPUTS,
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    angle = Parameter(name)
    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.rx(angle, 0)
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path)
    path = files["qpu_0"]
    local = _load_qasm_circuit(path)
    merged = reassemble_distributed_program(mapped, {0: local}, [], arch)
    assert merged.assign_parameters({angle: 0.375}).data[0].operation.params == [0.375]

    assert program.qasm_input_names is not None
    current = program.qasm_input_names[angle]
    assert current in (legacy, modern)
    other = modern if current == legacy else legacy
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    provenance = json.dumps([[name, other]]).encode("ascii").hex()
    path.write_text(
        lines[0]
        + f"{_QASM_COORDINATED_INPUTS} {provenance}\n"
        + "".join(lines[2:]).replace(current, other),
        encoding="utf-8",
    )
    alternate = _load_qasm_circuit(path)
    assert reassemble_distributed_program(mapped, {0: alternate}, [], arch) == merged
    path.write_text(qasm3_text(alternate), encoding="utf-8")
    republication = _load_qasm_circuit(path)
    assert (
        reassemble_distributed_program(mapped, {0: republication}, [], arch) == merged
    )

    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(mapped).replace(current, other), encoding="utf-8")
    reloaded = _load_qasm_circuit(mapped_path)
    replayed = reassemble_distributed_program(reloaded, {0: alternate}, [], arch)
    assert replayed.assign_parameters({other: 0.375}).data[0].operation.params == [
        0.375
    ]


def test_coordinated_qasm_refuses_a_shared_alternate_unicode_spelling(
    tmp_path: Path,
) -> None:
    import json

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        _QASM_COORDINATED_INPUTS,
        reassemble_distributed_program,
        write_distributed_program,
    )

    first, second = Parameter("café-shift"), Parameter("café shift")
    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.rx(first, 0)
    mapped.rx(second, arch.block_of_qpu(1).compute[0])
    program = split_into_qpus(mapped, arch)
    assert program.qasm_input_names is not None
    current = program.qasm_input_names[first]
    alternate = (
        "_caf__shift"
        if "_café_shift" in program.qasm_input_names.values()
        else "_café_shift"
    )
    files = write_distributed_program(program, tmp_path)
    path = files["qpu_0"]
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    data = json.dumps([[first.name, alternate]]).encode("ascii").hex()
    path.write_text(
        lines[0]
        + f"{_QASM_COORDINATED_INPUTS} {data}\n"
        + "".join(lines[2:]).replace(current, alternate),
        encoding="utf-8",
    )
    local = _load_qasm_circuit(path)
    with pytest.raises(ValueError, match="provenance does not match the mapped source"):
        reassemble_distributed_program(mapped, {0: local}, [], arch)


@pytest.mark.parametrize(
    "name",
    ["case", "default", "false", "im", "nop", "readonly", "switch", "true", "void"],
)
def test_qasm_circuit_escapes_reserved_identifiers_missing_from_qiskit(
    name: str,
) -> None:
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Parameter

    from quport.distributed import qasm3_text, reassemble_distributed_program

    angle = Parameter(name)
    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.rzz(angle, 0, arch.block_of_qpu(1).compute[0])
    source = qasm3_text(mapped)
    current = qasm3.loads(source)
    (current_input,) = current.parameters
    assert current_input.name == f"quport_input_{name.encode().hex()}"

    program = split_into_qpus(mapped, arch)
    (record,) = program.remote_ops
    legacy_alias = f"{name}_0"
    legacy = replace(record, qasm_input_aliases={name: legacy_alias})
    assert legacy.to_dict()["qasm_input_aliases"] == {name: legacy_alias}
    reloaded = qasm3.loads(source.replace(current_input.name, legacy_alias))
    merged = reassemble_distributed_program(
        reloaded, program.local_circuits, [legacy], arch
    )
    assert merged == reloaded


def test_persisted_bundle_rebinds_independently_exported_local_inputs(
    tmp_path: Path,
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    first, second = Parameter("rx"), Parameter("rx_0")
    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys)
    mapped.rx(second, other)
    mapped.rzz(first / 2 + second, 0, other)
    program = split_into_qpus(mapped, arch)
    legacy = DistributedProgram(program.local_circuits, program.remote_ops)
    files = write_distributed_program(legacy, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    aliases = record["qasm_input_aliases"]
    saved = replace(
        program.remote_ops[0],
        params=tuple(record["params"]),
        qasm_input_aliases=aliases,
    )
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    (local_input,) = local[1].parameters
    assert local_input.name == aliases[first.name] != aliases[second.name]

    merged = reassemble_distributed_program(reloaded, local, [saved], arch)
    assert tuple(merged.parameters) == tuple(reloaded.parameters)
    bound = merged.assign_parameters(
        {aliases[first.name]: 0.125, aliases[second.name]: 0.5}
    )
    assert [item.operation.params for item in bound.data] == [[0.5], [0.5625]]
    assert Operator(bound).equiv(
        Operator(mapped.assign_parameters({first: 0.125, second: 0.5}))
    )

    normalized = split_into_qpus(reloaded, arch)
    normalized_files = write_distributed_program(normalized, tmp_path / "normalized")
    normalized_local = {
        qpu: _load_qasm_circuit(normalized_files[f"qpu_{qpu}"])
        for qpu in normalized.local_circuits
    }
    assert (
        reassemble_distributed_program(reloaded, normalized_local, [saved], arch)
        == merged
    )

    invented = local[1].assign_parameters({local_input: Parameter("unexpected_input")})
    with pytest.raises(ValueError, match="cannot uniquely identify"):
        reassemble_distributed_program(
            reloaded, {0: local[0], 1: invented}, [saved], arch
        )


def test_reassembly_rejects_conflicting_remote_input_aliases(tmp_path: Path) -> None:
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    first, second = Parameter("the-angle"), Parameter("the angle")
    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    other = arch.block_of_qpu(1).compute[0]
    mapped.rzz(first + 2 * second, 0, other)
    mapped.rzz(first, 0, other)
    program = split_into_qpus(mapped, arch)
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    reassemble_distributed_program(
        reloaded, program.local_circuits, program.remote_ops, arch
    )

    original, later = program.remote_ops
    assert later.qasm_input_aliases is not None
    # Both raw spellings can emit the same escaped stem. This second record
    # would be valid on its own but gives the first record's input another name.
    changed = replace(
        later,
        params=(second,),
        qasm_input_aliases={second.name: later.qasm_input_aliases[first.name]},
    )
    changed.to_dict()
    with pytest.raises(ValueError, match="conflicting OpenQASM input aliases"):
        reassemble_distributed_program(
            reloaded, program.local_circuits, [original, changed], arch
        )


@pytest.mark.parametrize("kind", ["constant", "direct-symbol", "empty-name"])
def test_persisted_remote_gate_replays_effective_arguments(
    tmp_path: Path, kind: str
) -> None:
    import json
    from dataclasses import replace
    from math import inf, nextafter

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    parameter = Parameter("" if kind == "empty-name" else "2gain")
    argument = parameter - parameter + 0.125 if kind == "constant" else parameter + 0.0
    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.rzz(argument, 0, arch.block_of_qpu(1).compute[0])
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    saved = replace(
        program.remote_ops[0],
        params=tuple(record["params"]),
        qasm_input_aliases=record.get("qasm_input_aliases"),
    )
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    merged = reassemble_distributed_program(reloaded, local, [saved], arch)
    assert program.qasm_input_names is not None
    emitted = program.qasm_input_names[parameter]
    if kind == "constant":
        assert record["params"] == [0.125]
        assert "qasm_input_aliases" not in record
        assert merged.data[0].operation.params == [0.125]
        changed = replace(saved, qasm_input_aliases={parameter.name: emitted})
        with pytest.raises(ValueError, match="aliases do not match"):
            reassemble_distributed_program(reloaded, local, [changed], arch)
        changed = replace(saved, params=(nextafter(0.125, inf),))
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(reloaded, local, [changed], arch)
    else:
        assert record["params"] == [{"type": "Parameter", "repr": parameter.name}]
        assert record["qasm_input_aliases"] == {parameter.name: emitted}
    legacy = replace(
        saved,
        params=({"type": "ParameterExpression", "repr": str(argument)},),
        qasm_input_aliases={parameter.name: emitted},
    )
    assert reassemble_distributed_program(reloaded, local, [legacy], arch) == merged
    expected = mapped.assign_parameters({parameter: 0.375})
    bound = merged if kind == "constant" else merged.assign_parameters({emitted: 0.375})
    assert Operator(bound).equiv(Operator(expected))
    live = reassemble_distributed_program(mapped, local, [saved], arch)
    assert Operator(live.assign_parameters({parameter: 0.375})).equiv(
        Operator(expected)
    )


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("division", [False, True])
def test_qasm_preserves_binary64_symbolic_gate_coefficients(
    tmp_path: Path, remote: bool, division: bool
) -> None:
    import json
    from dataclasses import replace
    from math import inf, nextafter

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    theta = Parameter("2gain")
    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]

    def source(coefficient: float) -> QuantumCircuit:
        circuit = QuantumCircuit(arch.n_phys)
        angle = theta / coefficient if division else coefficient * theta
        if remote:
            circuit.rzz(angle, 0, other)
        else:
            circuit.rx(angle, 0)
        return circuit

    coefficient = nextafter(0.125, inf)
    native = source(coefficient)
    program = split_into_qpus(native, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    records = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    manifest = [
        replace(op, params=tuple(record["params"]))
        for op, record in zip(program.remote_ops, records, strict=True)
    ]
    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(native), encoding="utf-8")
    mapped = _load_qasm_circuit(path)
    saved = reassemble_distributed_program(mapped, local, manifest, arch)
    live = reassemble_distributed_program(native, local, manifest, arch)
    expected = native.assign_parameters({theta: 1.0}).data[0].operation.params
    assert live.assign_parameters({theta: 1.0}).data[0].operation.params == expected
    (emitted,) = saved.parameters
    assert saved.assign_parameters({emitted: 1.0}).data[0].operation.params == expected

    if remote:
        changed = source(0.125)
        assert (
            changed.assign_parameters({theta: 1.0}).data[0].operation.params != expected
        )
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(changed, local, manifest, arch)


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("form", ["subtracted-sum", "quotient-offset"])
def test_saved_gate_argument_preserves_grouped_arithmetic(
    tmp_path: Path, remote: bool, form: str
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    a, b, c = map(Parameter, ("a", "b", "c"))
    if form == "subtracted-sum":
        argument = a - (b + c)
        bindings = {"a": 0.125, "b": 1e16, "c": -1e16}
    else:
        argument = (a + b + 1) / 3
        bindings = {"a": 1e16, "b": 2.0}

    arch = _wide_gate_arch(2, 1)
    native = QuantumCircuit(arch.n_phys)
    if remote:
        native.rzz(argument, 0, arch.block_of_qpu(1).compute[0])
    else:
        native.rx(argument, 0)
    expected = native.assign_parameters(bindings).data[0].operation.params

    program = split_into_qpus(native, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    records = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    manifest = [
        replace(op, params=tuple(record["params"]))
        for op, record in zip(program.remote_ops, records, strict=True)
    ]
    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(native), encoding="utf-8")
    mapped = _load_qasm_circuit(path)
    assert mapped.assign_parameters(bindings).data[0].operation.params == expected
    for source in (native, mapped):
        restored = reassemble_distributed_program(source, local, manifest, arch)
        assert restored.assign_parameters(bindings).data[0].operation.params == expected

    if remote and form == "subtracted-sum":
        changed = replace(
            manifest[0], params=({"type": "ParameterExpression", "repr": "a - b - c"},)
        )
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(mapped, local, [changed], arch)


@pytest.mark.parametrize("base", [1e20, -1e20, -(2**63)])
def test_saved_gate_arguments_preserve_wide_float_literals(
    tmp_path: Path, base: float | int
) -> None:
    import json
    from dataclasses import replace
    from math import inf, nextafter

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    theta = Parameter("theta")
    coefficient = base if isinstance(base, int) else nextafter(base, inf)
    arch = _wide_gate_arch(2, 1)
    native = QuantumCircuit(arch.n_phys)
    native.rx(coefficient * theta, 0)
    native.rzz(theta + coefficient, 0, arch.block_of_qpu(1).compute[0])

    program = split_into_qpus(native, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    manifest = [replace(program.remote_ops[0], params=tuple(record["params"]))]
    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    text = qasm3_text(native)
    if isinstance(base, int):
        assert f"{base}.0" not in text
    path.write_text(text, encoding="utf-8")
    mapped = _load_qasm_circuit(path)

    def angles(circuit: QuantumCircuit) -> list[float]:
        bound = circuit.assign_parameters({"theta": -float(base)})
        return [float(item.operation.params[0]) for item in bound.data]

    expected = angles(native)
    assert angles(mapped) == expected
    for source in (native, mapped):
        merged = reassemble_distributed_program(source, local, manifest, arch)
        assert angles(merged) == expected


@pytest.mark.parametrize("kind", ["local", "remote", "definition"])
@pytest.mark.parametrize("form", ["function", "power", "signed-zero"])
def test_saved_gate_math_reloads_exact_bound_angles(
    tmp_path: Path, kind: str, form: str
) -> None:
    import json
    from dataclasses import replace
    from math import copysign

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from typer import BadParameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    a, b, c, base = map(Parameter, ("a", "b", "c", "base"))
    if form == "function":
        argument = (a * (b * c)).sin()
        bindings = {"a": 1e16, "b": 0.1, "c": 0.1}
    elif form == "power":
        argument = (a - (b + c)) ** 2
        bindings = {"a": 0.125, "b": 1e16, "c": -1e16}
    else:
        argument = (base**a).assign(base, -0.0)
        bindings = {"a": 3}

    arch = _wide_gate_arch(2, 1)
    native = QuantumCircuit(arch.n_phys)
    other = arch.block_of_qpu(1).compute[0]
    if kind == "definition":
        body = QuantumCircuit(2, name="rotation")
        body.rzz(argument, 0, 1)
        native.append(body.to_gate(), [0, other])
    elif kind == "remote":
        native.rzz(argument, 0, other)
    else:
        native.rx(argument, 0)

    def bound_angle(circuit: QuantumCircuit) -> float:
        operation = circuit.assign_parameters(bindings).data[0].operation
        if kind == "definition":
            operation = operation.definition.data[0].operation
        angle = float(operation.params[0])
        if form == "signed-zero":
            assert copysign(1.0, angle) == -1.0
        return angle

    expected = bound_angle(native)
    program = split_into_qpus(native, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    records = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    manifest = [
        replace(op, params=tuple(record["params"]))
        for op, record in zip(program.remote_ops, records, strict=True)
    ]
    if kind == "remote":
        (parameter,) = records[0]["params"]
        spelling = parameter["repr"]
        manifest[0] = replace(
            manifest[0], params=({**parameter, "repr": f"({spelling})"},)
        )
    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    text = qasm3_text(native)
    path.write_text(text, encoding="utf-8")
    mapped = _load_qasm_circuit(path)
    assert bound_angle(mapped) == expected
    for source in (native, mapped):
        restored = reassemble_distributed_program(source, local, manifest, arch)
        assert bound_angle(restored) == expected

    if kind == "remote" and form == "function":
        altered = {**parameter, "repr": spelling.replace("sin(", "cos(")}
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(
                mapped, local, [replace(manifest[0], params=(altered,))], arch
            )
        path.write_text(text.replace("sin(", "unknown_math("), encoding="utf-8")
        with pytest.raises(BadParameter, match="FunctionCall"):
            _load_qasm_circuit(path)
        path.write_text(text + "rzz(sin(a)) q[0], q[1];\n", encoding="utf-8")
        with pytest.raises(BadParameter, match="FunctionCall"):
            _load_qasm_circuit(path)


@pytest.mark.parametrize(
    ("method", "spellings"),
    [("abs", ("Abs", "abs")), ("conjugate", ("conjugate", "conj"))],
)
def test_persisted_remote_functions_accept_both_sdk_names(
    tmp_path: Path, method: str, spellings: tuple[str, str]
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    # A function alias must never change an identifier used as an input.
    theta = Parameter(spellings[0])
    arch = _wide_gate_arch(2, 1)
    native = QuantumCircuit(arch.n_phys)
    native.rzz(getattr(theta, method)(), 0, arch.block_of_qpu(1).compute[0])
    program = split_into_qpus(native, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    (parameter,) = record["params"]
    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(native), encoding="utf-8")
    mapped = _load_qasm_circuit(path)
    manifest = replace(
        program.remote_ops[0], qasm_input_aliases=record.get("qasm_input_aliases")
    )
    expected = 0.375 if method == "abs" else -0.375
    for spelling in spellings:
        saved = replace(
            manifest, params=({**parameter, "repr": f"{spelling}({theta.name})"},)
        )
        for source in (native, mapped):
            result = reassemble_distributed_program(source, local, [saved], arch)
            (restored_theta,) = result.parameters
            bound = result.assign_parameters({restored_theta: -0.375})
            assert bound.data[0].operation.params == [expected]

    other_spellings = [f"sin({theta.name})", f"{spellings[0]}({spellings[1]})"]
    if method == "abs":
        other_spellings.extend(("Ａbs(Abs)", "Abs(Ａbs)"))
    for spelling in other_spellings:
        changed = replace(manifest, params=({**parameter, "repr": spelling},))
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(mapped, local, [changed], arch)


@pytest.mark.parametrize(
    ("form", "binding"), [("sum", 0.0), ("difference", 0.0), ("product", 1.0)]
)
def test_persisted_remote_gate_accepts_alternate_sdk_operand_order(
    tmp_path: Path, form: str, binding: float
) -> None:
    import ast
    import json
    from dataclasses import replace
    from math import inf, nextafter

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    theta = Parameter("rx")
    coefficient = nextafter(0.125, inf)
    arch = _wide_gate_arch(2, 1)
    native = QuantumCircuit(arch.n_phys)
    argument = {
        "sum": theta + coefficient,
        "difference": theta - coefficient,
        "product": theta * coefficient,
    }[form]
    native.rzz(argument, 0, arch.block_of_qpu(1).compute[0])
    program = split_into_qpus(native, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    (parameter,) = record["params"]
    expression = ast.parse(parameter["repr"], mode="eval").body
    assert isinstance(expression, ast.BinOp)
    if form == "difference":
        alternate = (
            f"-{coefficient!r} + rx"
            if isinstance(expression.op, ast.Sub)
            else f"rx - {coefficient!r}"
        )
    else:
        operator = "+" if form == "sum" else "*"
        alternate = (
            f"{ast.unparse(expression.right)} {operator} {ast.unparse(expression.left)}"
        )
    assert alternate != parameter["repr"]
    manifest = replace(
        program.remote_ops[0],
        params=({**parameter, "repr": alternate},),
        qasm_input_aliases=record["qasm_input_aliases"],
    )
    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(native), encoding="utf-8")
    expected = [-coefficient if form == "difference" else coefficient]
    for mapped in (native, _load_qasm_circuit(path)):
        restored = reassemble_distributed_program(mapped, local, [manifest], arch)
        (restored_input,) = restored.parameters
        bound = restored.assign_parameters({restored_input: binding})
        assert bound.data[0].operation.params == expected

    changed = [
        alternate.replace(repr(coefficient), "0.125"),
        alternate.replace("rx", "other_input"),
    ]
    if form == "difference":
        changed.append(f"{coefficient!r} - rx")
    for spelling in changed:
        wrong = replace(manifest, params=({**parameter, "repr": spelling},))
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(native, local, [wrong], arch)


@pytest.mark.parametrize(
    ("angle", "axis", "different_axis"),
    [
        ("theta", "phi", "ｐhi"),
        ("theta", "τ", "𝜏"),
        ("import", "async", "class"),
        ("True", "False", "None"),
    ],
)
def test_persisted_remote_gate_accepts_a_negated_product_in_a_sum(
    tmp_path: Path, angle: str, axis: str, different_axis: str
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    theta, phi = Parameter(angle), Parameter(axis)
    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.rzz(1.25 * theta - 0.5 * phi, 0, arch.block_of_qpu(1).compute[0])
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    (parameter,) = record["params"]
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    names = program.qasm_input_names
    assert names is not None
    values = {names[theta]: 0.5, names[phi]: 0.125}

    for spelling in (
        parameter["repr"],
        f"(-0.5)*{axis} + 1.25*{angle}",
        f"1.25*{angle} - 0.5*{axis}",
    ):
        remote = replace(
            program.remote_ops[0], params=({**parameter, "repr": spelling},)
        )
        merged = reassemble_distributed_program(reloaded, local, [remote], arch)
        bound = merged.assign_parameters(values)
        assert bound.data[0].operation.params == [0.5625]

    for spelling in (
        f"0.5*{axis} + 1.25*{angle}",
        f"(-0.5)*{different_axis} + 1.25*{angle}",
        f"(-0.5)*quport_keyword_0 + 1.25*{angle}",
    ):
        wrong = replace(
            program.remote_ops[0], params=({**parameter, "repr": spelling},)
        )
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(reloaded, local, [wrong], arch)


@pytest.mark.parametrize("scale", ["bare", "double", "half"])
def test_persisted_remote_gate_replays_after_a_secondary_input_cancels(
    tmp_path: Path, scale: str
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    kept, canceled = Parameter("2keep"), Parameter("3gone")
    argument = {"bare": kept, "double": 2 * kept, "half": kept / 2}[scale] + (
        canceled - canceled
    )
    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.rzz(argument, 0, arch.block_of_qpu(1).compute[0])
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    saved = replace(
        program.remote_ops[0],
        params=tuple(record["params"]),
        qasm_input_aliases=record["qasm_input_aliases"],
    )
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    merged = reassemble_distributed_program(reloaded, local, [saved], arch)
    names = program.qasm_input_names
    assert names is not None
    assert record["qasm_input_aliases"] == {kept.name: names[kept]}
    assert record["params"][0]["type"] == (
        "Parameter" if scale == "bare" else "ParameterExpression"
    )
    assert [parameter.name for parameter in merged.parameters] == [names[kept]]

    legacy = replace(
        saved,
        params=({"type": "ParameterExpression", "repr": str(argument)},),
        qasm_input_aliases={kept.name: names[kept], canceled.name: names[canceled]},
    )
    assert reassemble_distributed_program(reloaded, local, [legacy], arch) == merged
    live = reassemble_distributed_program(mapped, local, [legacy], arch)
    values = {kept: 0.375, canceled: 0.625}
    expected = Operator(mapped.assign_parameters(values))
    assert Operator(live.assign_parameters(values, strict=False)).equiv(expected)
    assert Operator(merged.assign_parameters({names[kept]: 0.375})).equiv(expected)

    invented = "4invented"
    wrong = replace(
        legacy,
        qasm_input_aliases={
            kept.name: names[kept],
            invented: f"quport_input_{invented.encode().hex()}",
        },
    )
    with pytest.raises(ValueError, match="aliases do not match"):
        reassemble_distributed_program(reloaded, local, [wrong], arch)


def test_persisted_remote_gate_replays_a_standalone_vector_input(
    tmp_path: Path,
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import ParameterVector

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    angle = ParameterVector("angle", 3)[2]
    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.rzz(angle, 0, arch.block_of_qpu(1).compute[0])
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert record["params"] == [{"type": "ParameterVectorElement", "repr": "angle[2]"}]
    saved = replace(
        program.remote_ops[0],
        params=tuple(record["params"]),
        qasm_input_aliases=record["qasm_input_aliases"],
    )
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    merged = reassemble_distributed_program(reloaded, local, [saved], arch)
    alias = record["qasm_input_aliases"][angle.name]
    assert merged.assign_parameters({alias: 0.125}).data[0].operation.params == [0.125]
    assert reassemble_distributed_program(mapped, local, [saved], arch) == mapped

    wrong = replace(
        saved, params=({"type": "ParameterVectorElement", "repr": "angle[1]"},)
    )
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(reloaded, local, [wrong], arch)


@pytest.mark.parametrize("precision", ["decimal", "full"])
def test_persisted_remote_gate_reloads_an_exact_closed_argument(
    tmp_path: Path, precision: str
) -> None:
    import json
    from dataclasses import replace
    from math import inf, nextafter

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Gate, Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        RemoteOp,
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    theta = Parameter("theta")
    angle = (
        (theta + 1).bind({theta: 0.125})
        if precision == "decimal"
        else theta.cos().bind({theta: 0.7})
    )
    definition = QuantumCircuit(2)
    definition.rx(angle, 0)
    definition.cx(0, 1)
    gate = Gate("2wrapper", 2, [angle])
    gate.definition = definition
    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.append(gate, [0, arch.block_of_qpu(1).compute[0]])

    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    record["operands"] = [(item["qpu"], item["phys"]) for item in record["operands"]]
    record["markers"] = [(item["qpu"], item["marker"]) for item in record["markers"]]
    saved = RemoteOp(**record)
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    operation = reloaded.data[0].operation
    assert operation.params == [float(angle)]
    assert operation.definition.data[0].operation.params == [float(angle)]
    expected = reassemble_distributed_program(reloaded, local, [saved], arch)
    assert record["params"] == [float(angle)]

    def legacy_parameter(value: float) -> RemoteOp:
        return replace(
            saved, params=({"type": "ParameterExpression", "repr": repr(value)},)
        )

    legacy = legacy_parameter(float(angle))
    assert reassemble_distributed_program(reloaded, local, [legacy], arch) == expected
    changed = legacy_parameter(nextafter(float(angle), inf))
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(reloaded, local, [changed], arch)


@pytest.mark.parametrize("changed", ["definition", "unsupported"])
def test_persisted_remote_gate_checks_its_portable_definition(
    tmp_path: Path, changed: str
) -> None:
    import json

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        RemoteOp,
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    theta = Parameter("theta")

    def source(*, mutate: bool = False) -> QuantumCircuit:
        definition = QuantumCircuit(2, name="wrapped")
        if changed == "unsupported":
            definition.rxx(0.125, 0, 1)
        if mutate:
            definition.ry(theta, 0)
        else:
            definition.rx(theta, 0)
        definition.cx(0, 1)
        mapped = QuantumCircuit(arch.n_phys)
        mapped.append(definition.to_gate(), [0, arch.block_of_qpu(1).compute[0]])
        return mapped.assign_parameters({theta: 0.125})

    mapped = source()
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    record["operands"] = [(item["qpu"], item["phys"]) for item in record["operands"]]
    record["markers"] = [(item["qpu"], item["marker"]) for item in record["markers"]]
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"

    def reload(circuit: QuantumCircuit) -> QuantumCircuit:
        path.write_text(qasm3_text(circuit), encoding="utf-8")
        return _load_qasm_circuit(path)

    reloaded = reload(mapped)
    saved = RemoteOp(**record)
    assert reassemble_distributed_program(reloaded, local, [saved], arch) == reloaded
    if changed == "unsupported":
        assert "definition_sha256" not in record
        return

    with pytest.raises(ValueError, match="different gate definition"):
        reassemble_distributed_program(
            reload(source(mutate=True)), local, [saved], arch
        )
    record.pop("definition_sha256")
    legacy = RemoteOp(**record)
    assert reassemble_distributed_program(reloaded, local, [legacy], arch) == reloaded


@pytest.mark.parametrize(
    ("name", "collision", "width"),
    [
        ("unitary", False, 2),
        ("authored_matrix", False, 2),
        ("matrix+angle", True, 2),
        ("cx", False, 2),
        ("diagonal", True, 2),
        ("unitary", False, 3),
        ("matrix+angle", True, 3),
        ("diagonal", True, 4),
    ],
)
def test_saved_native_unitary_verifies_matrix_and_body(
    tmp_path: Path, name: str, collision: bool, width: int
) -> None:
    import json
    from dataclasses import replace

    import numpy as np
    from qiskit.circuit import Gate
    from qiskit.circuit.library import CXGate, UnitaryGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(width, 1)
    wires = [arch.block_of_qpu(qpu).compute[0] for qpu in [1, 0, *range(2, width)]]
    matrix = np.exp(0.125j) * np.kron(np.eye(1 << (width - 2)), CXGate().to_matrix())
    source = QuantumCircuit(arch.n_phys)
    if collision:
        local_gate = Gate(name, 1, [])
        local_gate.definition = QuantumCircuit(1)
        local_gate.definition.z(0)
        source.append(local_gate, [0])
    native = UnitaryGate(matrix)
    native.name = name
    native.definition = QuantumCircuit(width)
    native.definition.z(0)
    source.append(native, wires)
    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    assert isinstance(operation.params[0], np.ndarray)
    np.testing.assert_array_equal(operation.params[0], matrix)

    paths = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    assert record["name"] == name
    assert len(record["operands"]) == width
    manifest = replace(operation, params=tuple(record["params"]))
    assert manifest.definition_sha256 is not None
    assert record["unitary_body_sha256"] == operation.unitary_body_sha256
    decoded = [
        [complex(value["real"], value["imag"]) for value in row]
        for row in manifest.params[0]
    ]
    np.testing.assert_array_equal(decoded, matrix)
    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)
    path.write_text(original, encoding="utf-8")
    restored = _load_qasm_circuit(path)
    if collision or name == "cx":
        assert restored.data[-1].operation.name != name

    legacy = replace(operation, definition_sha256=None, unitary_body_sha256=None)
    legacy_params = tuple(legacy.to_dict()["params"])
    assert legacy_params[0]["type"] == "ndarray"
    claims = [
        (source, operation),
        (source, replace(legacy, params=legacy_params)),
        (restored, operation),
        (restored, manifest),
    ]
    if name == "unitary" and width == 2:
        claims.append((restored, replace(manifest, unitary_body_sha256=None)))
    for circuit, claim in claims:
        merged = reassemble_distributed_program(circuit, local, [claim], arch)
        np.testing.assert_allclose(
            Operator(merged).data, Operator(source).data, rtol=0, atol=1e-12
        )

    with pytest.raises(ValueError, match="names gate|gives parameters"):
        reassemble_distributed_program(restored, local, [legacy], arch)
    with pytest.raises(ValueError, match="names gate"):
        reassemble_distributed_program(
            restored, local, [replace(manifest, name="another_gate")], arch
        )
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(
            source, local, [replace(operation, params=(np.exp(1e-13j) * matrix,))], arch
        )
    if width > 2:
        wrong_width = replace(manifest, params=(np.eye(4, dtype=complex),))
        with pytest.raises(ValueError, match="matching the operand count"):
            wrong_width.to_dict()
        with pytest.raises(ValueError, match="matching the operand count"):
            reassemble_distributed_program(restored, local, [wrong_width], arch)

    changed_matrix = [
        [{**value, "real": -value["real"], "imag": -value["imag"]} for value in row]
        for row in manifest.params[0]
    ]
    with pytest.raises(ValueError, match="different gate definition"):
        reassemble_distributed_program(
            restored, local, [replace(manifest, params=(changed_matrix,))], arch
        )
    changed = original.replace("cx ", "cz ", 1)
    assert changed != original
    path.write_text(changed, encoding="utf-8")
    with pytest.raises(ValueError, match="different gate definition"):
        reassemble_distributed_program(
            _load_qasm_circuit(path), local, [manifest], arch
        )


@pytest.mark.parametrize("name", ["unitary", "authored_matrix"])
def test_native_unitary_replays_a_different_portable_synthesis(
    tmp_path: Path, name: str
) -> None:
    import json
    from dataclasses import replace

    import numpy as np
    from qiskit.circuit.library import CXGate, UnitaryGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        RemoteOp,
        _portable_gate_definition_digest,
        _unitary_definition_digest,
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    operands = [0, arch.block_of_qpu(1).compute[0]]
    matrix = CXGate().to_matrix()
    native = QuantumCircuit(arch.n_phys)
    gate = UnitaryGate(matrix)
    gate.name = name
    native.append(gate, operands)
    program = split_into_qpus(native, arch)
    (operation,) = program.remote_ops

    # Model another exporter with a different decomposition of the same matrix.
    body = QuantumCircuit(2, name=name)
    body.h(1)
    body.cz(0, 1)
    body.h(1)
    body.x(0)
    body.x(0)
    portable = QuantumCircuit(arch.n_phys)
    portable.append(body.to_gate(), operands)
    body_digest = _portable_gate_definition_digest(portable.data[0].operation)
    assert body_digest is not None and body_digest != operation.unitary_body_sha256
    definition_digest = _unitary_definition_digest(body_digest, matrix)
    program.remote_ops[0] = replace(
        operation, definition_sha256=definition_digest, unitary_body_sha256=body_digest
    )
    paths = write_distributed_program(program, tmp_path / "portable")
    (saved,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(program.remote_ops[0], params=tuple(saved["params"]))
    locals_by_qpu = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "portable.qasm"
    text = qasm3_text(portable)
    path.write_text(text, encoding="utf-8")
    loaded = _load_qasm_circuit(path)

    def replay(circuit: QuantumCircuit, claim: RemoteOp) -> QuantumCircuit:
        return reassemble_distributed_program(circuit, locals_by_qpu, [claim], arch)

    legacy = replace(manifest, unitary_body_sha256=None)
    expected = Operator(native).data
    claims = [(native, manifest), (loaded, manifest)]
    if name == "unitary":
        claims.append((loaded, legacy))
    for circuit, claim in claims:
        np.testing.assert_allclose(
            Operator(replay(circuit, claim)).data, expected, rtol=0, atol=1e-12
        )
    with pytest.raises(ValueError, match="different gate definition"):
        replay(native, legacy)

    for circuit in (native, loaded):
        with pytest.raises(ValueError, match="different gate definition"):
            replay(circuit, replace(manifest, unitary_body_sha256="0" * 64))
        with pytest.raises(ValueError, match="unitary_body_sha256 requires"):
            replay(circuit, replace(manifest, definition_sha256=None))
    with pytest.raises(ValueError, match="gives parameters"):
        replay(native, replace(manifest, params=(-matrix,)))

    # The portable body claim still verifies the actual loaded definition.
    changed = text.replace("x _gate_q_0;", "z _gate_q_0;")
    assert changed != text
    path.write_text(changed, encoding="utf-8")
    changed_circuit = _load_qasm_circuit(path)
    np.testing.assert_allclose(
        Operator(changed_circuit).data, expected, rtol=0, atol=1e-12
    )
    with pytest.raises(ValueError, match="different gate definition"):
        replay(changed_circuit, manifest)

    unchecked = QuantumCircuit(arch.n_phys)
    nonunitary = np.eye(4, dtype=complex) * 0.5
    unchecked_gate = UnitaryGate(nonunitary, check_input=False)
    unchecked_gate.name = name
    unchecked.append(unchecked_gate, operands)
    nonunitary_claim = replace(
        manifest,
        params=(nonunitary,),
        definition_sha256=_unitary_definition_digest(body_digest, nonunitary),
    )
    with pytest.raises(ValueError, match="different gate definition"):
        replay(unchecked, nonunitary_claim)


def test_split_skips_digest_for_unchecked_nonunitary_matrix() -> None:
    import numpy as np
    from qiskit.circuit.library import UnitaryGate

    arch = _wide_gate_arch(2, 1)
    source = QuantumCircuit(arch.n_phys)
    source.append(
        UnitaryGate(np.eye(4) * 1e308, check_input=False),
        [0, arch.block_of_qpu(1).compute[0]],
    )
    (operation,) = split_into_qpus(source, arch).remote_ops
    assert operation.definition_sha256 is None
    assert operation.to_dict()["params"][0]["type"] == "ndarray"


@pytest.mark.parametrize("mutation", ["primitive", "operand", "phase"])
@pytest.mark.parametrize("scope", ["for", "box"])
def test_persisted_remote_control_checks_custom_gate_definitions(
    tmp_path: Path, mutation: str, scope: str
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from numpy import allclose
    from numpy.testing import assert_allclose
    from qiskit.circuit import BoxOp, ForLoopOp
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]

    def source(change: str = "") -> QuantumCircuit:
        inner = QuantumCircuit(2, name="inner")
        if change == "primitive":
            inner.x(0)
        else:
            inner.h(1 if change == "operand" else 0)
        inner.cx(0, 1)
        if change == "phase":
            inner.global_phase = 0.125
        outer = QuantumCircuit(2, name="2wrapper")
        outer.append(inner.to_gate(), [1, 0])
        outer.rx(0.125, 0)
        body = QuantumCircuit(2)
        body.append(outer.to_gate(), [0, 1])
        body.z(0)
        circuit = QuantumCircuit(arch.n_phys)
        region = (
            ForLoopOp(range(1), None, body)
            if scope == "for"
            else BoxOp(body, duration=5, unit="ns")
        )
        circuit.append(region, [0, other])
        return circuit

    mapped = source()
    program = split_into_qpus(mapped, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    control = record["control"]
    custom, standard = control["body_gates"]
    assert custom["block"] == custom["instruction"] == 0
    assert len(custom["definition_sha256"]) == 64
    assert standard == {"block": 0, "instruction": 1, "gate": "z", "angles": []}
    (live,) = program.remote_ops
    manifest = replace(live, params=record["params"], control=control)
    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"

    def reload(circuit: QuantumCircuit) -> QuantumCircuit:
        path.write_text(qasm3_text(circuit), encoding="utf-8")
        return _load_qasm_circuit(path)

    reloaded = reload(mapped)
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    original_body = mapped.data[0].operation.blocks[0]
    actual_body = merged.data[0].operation.blocks[0]
    assert actual_body.data[0].operation.name != "2wrapper"
    assert_allclose(
        Operator(actual_body).data, Operator(original_body).data, atol=1e-15, rtol=0
    )
    assert reassemble_distributed_program(reloaded, local, [live], arch) == merged

    changed = reload(source(mutation))
    assert not allclose(
        Operator(changed.data[0].operation.blocks[0]).data, Operator(original_body).data
    )
    with pytest.raises(ValueError, match="different .*body gates"):
        reassemble_distributed_program(changed, local, [manifest], arch)

    (modified,) = split_into_qpus(source(mutation), arch).remote_ops
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(
            reloaded, local, [replace(live, params=modified.params)], arch
        )

    control["body_gates"] = [standard]
    assert reassemble_distributed_program(reloaded, local, [manifest], arch) == merged


@pytest.mark.parametrize("nested", [False, True])
def test_persisted_remote_control_checks_bound_custom_gate_arguments(
    tmp_path: Path, nested: bool
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import ForLoopOp, Parameter
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]

    def source(angle: float) -> QuantumCircuit:
        theta = Parameter("theta")
        definition = QuantumCircuit(1, name="bound_rotation")
        definition.rx(theta, 0)
        gate = definition.to_gate()
        if nested:
            outer = QuantumCircuit(1, name="bound_wrapper")
            outer.append(gate, [0])
            outer.z(0)
            gate = outer.to_gate()
        body = QuantumCircuit(2)
        body.append(gate, [0])
        body.cx(0, 1)
        circuit = QuantumCircuit(arch.n_phys)
        circuit.append(ForLoopOp(range(1), None, body), [0, other])
        return circuit.assign_parameters({theta: angle})

    mapped = source(0.125)
    body = mapped.data[0].operation.blocks[0]
    bound = body.data[0].operation
    assert bound.params == [0.125]
    assert not bound.definition.parameters
    program = split_into_qpus(mapped, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    control = record["control"]
    custom, standard = control["body_gates"]
    assert custom["block"] == custom["instruction"] == 0
    assert len(custom["definition_sha256"]) == 64
    manifest = replace(program.remote_ops[0], params=record["params"], control=control)
    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"

    def reload(circuit: QuantumCircuit) -> QuantumCircuit:
        path.write_text(qasm3_text(circuit), encoding="utf-8")
        return _load_qasm_circuit(path)

    reloaded = reload(mapped)
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    assert Operator(merged.data[0].operation.blocks[0]).equiv(Operator(body))

    changed = reload(source(0.75))
    assert not Operator(changed.data[0].operation.blocks[0]).equiv(Operator(body))
    with pytest.raises(ValueError, match="different .*body gates"):
        reassemble_distributed_program(changed, local, [manifest], arch)

    control["body_gates"] = [standard]
    assert reassemble_distributed_program(reloaded, local, [manifest], arch) == merged


@pytest.mark.parametrize("phase", [0.0, 0.125])
def test_live_remote_for_replays_a_bare_gate_index(
    tmp_path: Path, phase: float
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit import ForLoopOp, Parameter
    from qiskit.quantum_info import Operator
    from qiskit.transpiler.passes import UnrollForLoops

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    index = Parameter("i")

    def source(
        *, scale: int = 1, free_input: bool = False, body_phase: float = phase
    ) -> QuantumCircuit:
        body = QuantumCircuit(2, global_phase=body_phase)
        body.rz(index if scale == 1 else scale * index, 0)
        if free_input:
            body.rz(Parameter("external_angle"), 1)
        body.cx(0, 1)
        circuit = QuantumCircuit(arch.n_phys)
        circuit.append(ForLoopOp(range(1, 3), index, body), [other, 0])
        return circuit

    mapped = source()
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (live,) = program.remote_ops
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert record["control"]["body_gates"][0]["angles"] == [
        {"affine": [["loop_0", 1, 1]]}
    ]
    saved = replace(live, params=tuple(record["params"]), control=record["control"])
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    assert loaded.data[0].operation.params[1] != index
    unroll = UnrollForLoops()
    expected = Operator(unroll(mapped)).data
    for remote in (live, saved):
        merged = reassemble_distributed_program(loaded, local, [remote], arch)
        np.testing.assert_allclose(
            Operator(unroll(merged)).data, expected, rtol=0, atol=1e-15
        )

    changed = source(scale=2)
    for altered in (changed, source(free_input=True), source(body_phase=phase + 0.25)):
        (other_claim,) = split_into_qpus(altered, arch).remote_ops
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(
                loaded, local, [replace(live, params=other_claim.params)], arch
            )
    path.write_text(qasm3_text(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="different .*body gates"):
        reassemble_distributed_program(_load_qasm_circuit(path), local, [saved], arch)
    path.write_text(qasm3_text(source(body_phase=phase + 0.25)), encoding="utf-8")
    with pytest.raises(ValueError, match="different .*scalar phase"):
        reassemble_distributed_program(_load_qasm_circuit(path), local, [saved], arch)


@pytest.mark.parametrize("scale", [3.0, 3, 0.375])
def test_remote_for_replays_the_literal_scale_of_large_indices(
    tmp_path: Path, scale: float | int
) -> None:
    import json
    from copy import deepcopy
    from dataclasses import replace

    from qiskit.circuit import ForLoopOp, Parameter, ParameterExpression
    from qiskit.transpiler.passes import UnrollForLoops

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    index = Parameter("i")

    def circuit(angle: ParameterExpression) -> QuantumCircuit:
        body = QuantumCircuit(2, global_phase=0.125)
        body.rz(angle, 0)
        body.cx(0, 1)
        mapped = QuantumCircuit(arch.n_phys)
        mapped.append(
            ForLoopOp(range(2**53 + 1, 2**53 + 3), index, body),
            [0, arch.block_of_qpu(1).compute[0]],
        )
        return mapped

    mapped = circuit(index * scale)
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (live,) = program.remote_ops
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    claim = record["control"]["body_gates"][0]["angles"][0]
    assert claim["literal_scale_kind"] == type(scale).__name__
    saved = replace(live, params=tuple(record["params"]), control=record["control"])
    old_control = deepcopy(record["control"])
    del old_control["body_gates"][0]["angles"][0]["literal_scale_kind"]
    legacy = replace(saved, control=old_control)
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    source = qasm3_text(mapped)
    assert f"rz({scale!r}*i)" in source
    path.write_text(source, encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    assert loaded.data[0].operation.params[1] != index

    def angles(circuit: QuantumCircuit) -> list[float]:
        return [
            item.operation.params[0]
            for item in UnrollForLoops()(circuit).data
            if item.operation.name == "rz"
        ]

    for remote in (live, saved, legacy):
        merged = reassemble_distributed_program(loaded, local, [remote], arch)
        assert angles(loaded) == angles(merged) == angles(mapped)

    grouped = circuit((index + 0.5) * scale - scale / 2)
    (other_claim,) = split_into_qpus(grouped, arch).remote_ops
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(
            loaded, local, [replace(live, params=other_claim.params)], arch
        )

    if scale == 3:
        alternate_scale = int(scale) if isinstance(scale, float) else float(scale)
        changed = circuit(index * alternate_scale)
        assert angles(changed) != angles(mapped)
        path.write_text(qasm3_text(changed), encoding="utf-8")
        changed_reload = _load_qasm_circuit(path)
        for altered in (changed, changed_reload):
            with pytest.raises(ValueError, match="gives parameters"):
                reassemble_distributed_program(altered, local, [live], arch)
        with pytest.raises(ValueError, match="different .*body gates"):
            reassemble_distributed_program(changed_reload, local, [saved], arch)


@pytest.mark.parametrize("nested", [False, True])
def test_persisted_remote_loop_checks_affine_gate_bindings(
    tmp_path: Path, nested: bool
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import ForLoopOp, Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]

    def source(
        name: str = "rx", scale: float = 0.5, inner_scale: int = 2
    ) -> QuantumCircuit:
        outer_index, inner_index = Parameter("i"), Parameter("j")
        free_angle = Parameter(name)
        angle = free_angle * scale + outer_index + 0.25
        body = QuantumCircuit(2)
        if nested:
            inner = QuantumCircuit(2)
            inner.rx(angle + inner_scale * inner_index, 0)
            inner.ry(free_angle * outer_index, 0)
            inner.cx(0, 1)
            body.append(ForLoopOp(range(2), inner_index, inner), body.qubits)
        else:
            body.rx(angle, 0)
            body.ry(free_angle * outer_index, 0)
            body.cx(0, 1)
        circuit = QuantumCircuit(arch.n_phys)
        circuit.append(ForLoopOp(range(2), outer_index, body), [0, other])
        return circuit

    mapped = source()
    program = split_into_qpus(mapped, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    control = record["control"]
    body_control = control["nested"][0]["control"] if nested else control
    gate = body_control["body_gates"][0]
    (saved_angle,) = gate["angles"]
    expected = [["", 1, 4], ["input_" + "rx_0".encode().hex(), 1, 2]]
    expected.extend(
        [["loop_0", 2, 1], ["loop_1", 1, 1]] if nested else [["loop_0", 1, 1]]
    )
    assert saved_angle == {"affine": expected}
    assert body_control["body_gates"][1]["angles"] == [None]
    manifest = replace(program.remote_ops[0], params=record["params"], control=control)
    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"

    def reload(circuit: QuantumCircuit) -> QuantumCircuit:
        path.write_text(qasm3_text(circuit), encoding="utf-8")
        return _load_qasm_circuit(path)

    reassemble_distributed_program(mapped, local, [manifest], arch)
    reloaded = reload(mapped)
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    assert merged.data[0].operation == reloaded.data[0].operation

    alternatives = [source(scale=-0.5), source(name="other")]
    if nested:
        alternatives.append(source(inner_scale=3))
    for changed in alternatives:
        with pytest.raises(ValueError, match="different .*body gates"):
            reassemble_distributed_program(reload(changed), local, [manifest], arch)

    gate["angles"] = [None]
    assert reassemble_distributed_program(reloaded, local, [manifest], arch) == merged


@pytest.mark.parametrize(("nested", "scale"), [(False, 3), (True, -3)])
def test_saved_control_gate_checks_the_literal_scale_shape(
    tmp_path: Path, nested: bool, scale: int
) -> None:
    import json
    import re
    from contextlib import nullcontext
    from copy import deepcopy
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    parameter = Parameter("index" if nested else "theta")
    source = QuantumCircuit(arch.n_phys, 1)
    with source.for_loop(range(2), parameter) if nested else nullcontext():
        with source.if_test((source.clbits[0], True)):
            source.rx(parameter * scale, 0)
            source.cx(0, other)

    program = split_into_qpus(source, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    (saved,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0], params=tuple(saved["params"]), control=saved["control"]
    )

    def angle_claim(control: dict[str, Any]) -> dict[str, Any]:
        if nested:
            control = control["nested"][0]["control"]
        return control["body_gates"][0]["angles"][0]

    assert angle_claim(saved["control"])["literal_scale"] is True
    assert "literal_scale_kind" not in angle_claim(saved["control"])
    old_control = deepcopy(saved["control"])
    del angle_claim(old_control)["literal_scale"]
    legacy = replace(manifest, control=old_control)

    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    source_text = qasm3_text(source)

    def load_argument(text: str) -> QuantumCircuit:
        changed = re.sub(r"\brx\([^\n]*\)(?= \w)", f"rx({text})", source_text, count=1)
        path.write_text(changed, encoding="utf-8")
        return _load_qasm_circuit(path)

    value = 1 if nested else 0.125

    def bound_angle(circuit: QuantumCircuit) -> float:
        body = circuit.data[0].operation.blocks[0]
        if nested:
            body = body.data[0].operation.blocks[0]
        (angle,) = body.data[0].operation.params
        (argument,) = angle.parameters
        return float(angle.bind({argument: value}))

    path.write_text(source_text, encoding="utf-8")
    recorded = reassemble_distributed_program(
        _load_qasm_circuit(path), local, [manifest], arch
    )
    assert bound_angle(recorded) == scale * value
    for text in (f"{scale}.0*{parameter.name}", f"{parameter.name}*{scale}.0"):
        loaded = load_argument(text)
        for claim in (manifest, legacy):
            replay = reassemble_distributed_program(loaded, local, [claim], arch)
            assert bound_angle(replay) == scale * value

    changed = load_argument(f"{scale}.0*({parameter.name} + 1e16) - ({scale * 1e16})")
    assert bound_angle(changed) == 0.0
    (changed_record,) = split_into_qpus(changed, arch).remote_ops
    assert "literal_scale" not in angle_claim(changed_record.to_dict()["control"])
    with pytest.raises(ValueError, match="different .*body gates"):
        reassemble_distributed_program(changed, local, [manifest], arch)

    identity = load_argument(f"1.0*{parameter.name}")
    (identity_record,) = split_into_qpus(identity, arch).remote_ops
    assert "literal_scale" not in angle_claim(identity_record.to_dict()["control"])
    assert bound_angle(identity) == value


@pytest.mark.parametrize(
    ("indices", "scale"),
    [
        (range(2**53 + 1, 2**53 + 3), 3),
        (range(2**53 + 1, 2**53 + 3), 3.0),
        ((2**24 + 1, 2**24 + 3), 2**40 + 1),
        ((3, 5), float(-(2**62) + 1024)),
    ],
)
def test_saved_literal_scale_tracks_the_legacy_loop_through_a_conditional(
    tmp_path: Path, indices: range | tuple[int, ...], scale: int | float
) -> None:
    import json
    import math
    from copy import deepcopy
    from dataclasses import replace

    from qiskit.circuit import ForLoopOp, Parameter

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)

    def circuit(multiplier: int | float) -> QuantumCircuit:
        index = Parameter("index")
        body = QuantumCircuit(2, 1)
        with body.if_test((body.clbits[0], False)):
            body.rz(index * multiplier, 0)
            body.cx(0, 1)
        mapped = QuantumCircuit(arch.n_phys, 1)
        mapped.append(
            ForLoopOp(indices, index, body),
            [0, arch.block_of_qpu(1).compute[0]],
            [0],
        )
        return mapped

    def angles(mapped: QuantumCircuit) -> list[float]:
        values, index, body = mapped.data[0].operation.params
        (branch,) = body.data[0].operation.blocks
        return [
            branch.assign_parameters({index: value}).data[0].operation.params[0]
            for value in values
        ]

    def angle_claim(control: dict[str, Any]) -> dict[str, Any]:
        return control["nested"][0]["control"]["body_gates"][0]["angles"][0]

    mapped = circuit(scale)
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (live,) = program.remote_ops
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    angle = angle_claim(record["control"])
    assert angle["affine"] == [["loop_0", int(scale), 1]]
    assert angle["literal_scale_kind"] == type(scale).__name__
    manifest = replace(live, params=tuple(record["params"]), control=record["control"])
    old_control = deepcopy(record["control"])
    del angle_claim(old_control)["literal_scale_kind"]
    legacy = replace(manifest, control=old_control)
    old_null_control = deepcopy(record["control"])
    old_null_control["nested"][0]["control"]["body_gates"][0]["angles"][0] = None
    legacy_null = replace(manifest, control=old_null_control)
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    for proof in (manifest, legacy, legacy_null):
        merged = reassemble_distributed_program(loaded, local, [proof], arch)
        assert angles(loaded) == angles(merged) == angles(mapped)

    changed = circuit(int(scale) if isinstance(scale, float) else float(scale))
    if isinstance(indices, range):
        assert angles(changed) != angles(mapped)
    path.write_text(qasm3_text(changed), encoding="utf-8")
    loaded_changed = _load_qasm_circuit(path)
    with pytest.raises(ValueError, match="different .*body gates"):
        reassemble_distributed_program(loaded_changed, local, [manifest], arch)
    if isinstance(scale, float) and abs(scale) > 2**53:
        changed_coefficient = circuit(math.nextafter(scale, 0.0))
        path.write_text(qasm3_text(changed_coefficient), encoding="utf-8")
        with pytest.raises(ValueError, match="different .*body gates"):
            reassemble_distributed_program(
                _load_qasm_circuit(path), local, [manifest], arch
            )


def test_persisted_control_rejects_a_boolean_wire_index() -> None:
    import json
    from dataclasses import replace

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys, 2)
    with mapped.if_test((mapped.clbits[1], 1)):
        mapped.cx(0, 3)
    program = split_into_qpus(mapped, arch)
    op = program.remote_ops[0]
    saved = json.loads(json.dumps(op.to_dict()))
    saved["control"]["condition"]["index"] = True
    invalid = replace(op, params=tuple(saved["params"]), control=saved["control"])

    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(mapped, program.local_circuits, [invalid], arch)


@pytest.mark.parametrize("phase_form", ["scope", "instruction", "definition", "signed"])
def test_persisted_remote_control_accepts_folded_scalar_phases(
    phase_form: str, tmp_path: Path
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import IfElseOp
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys, 1)
    body = QuantumCircuit(2, global_phase=0.25 if phase_form == "scope" else 0)
    if phase_form == "instruction":
        body.append(GlobalPhaseGate(0.25), [])
    elif phase_form == "signed":
        body.append(GlobalPhaseGate(-1e-17), [])
    elif phase_form == "definition":
        scalar = QuantumCircuit(name="scalar", global_phase=0.125)
        scalar.append(GlobalPhaseGate(0.125), [])
        body.append(scalar.to_gate(), [])
    body.cx(0, 1)
    mapped.append(IfElseOp((mapped.clbits[0], True), body), [0, 3])

    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (saved,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert saved["control"]["phase_segments"] == [
        {
            "entry": 0.0 if phase_form == "signed" else 0.25,
            "entry_residuals": [-1e-17] if phase_form == "signed" else [],
            "after_exits": [],
            "raw_entry": None,
            "symbolic_bindings": {},
        }
    ]
    assert saved["control"]["nested"][0]["instruction"] == 0
    manifest = replace(
        program.remote_ops[0], params=tuple(saved["params"]), control=saved["control"]
    )
    local = {
        qpu: _load_qasm_circuit(str(files[f"qpu_{qpu}"]))
        for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    original = qasm3_text(mapped)
    path.write_text(original, encoding="utf-8")
    reloaded = _load_qasm_circuit(str(path))
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    assert qasm3_text(merged) == qasm3_text(reloaded)
    merged_body = merged.data[0].operation.blocks[0]
    if phase_form == "signed":
        assert any(
            type(item.operation) is GlobalPhaseGate
            and item.operation.params[0] == -1e-17
            for item in merged_body.data
        )
    else:
        assert merged_body.global_phase == 0.25

    # Numeric phase metadata is checked even though the persisted body's
    # parameter entry is a drawing that cannot be compared as source code.
    changed = (
        original.replace("  gphase(-1e-17);\n", "")
        if phase_form == "signed"
        else original.replace("0.125", "0.5", 1).replace("0.25", "0.5", 1)
    )
    assert changed != original
    path.write_text(changed, encoding="utf-8")
    with pytest.raises(ValueError, match="different classical control or scalar phase"):
        reassemble_distributed_program(
            _load_qasm_circuit(str(path)), local, [manifest], arch
        )

    legacy_control = {
        key: value
        for key, value in saved["control"].items()
        if key
        not in {"body_gates", "phase_segments", "phase_encoding", "deferred_phases"}
    }
    legacy_control["nested"] = [
        saved["control"]["nested"][0] | {"instruction": len(body.data) - 1}
    ]
    legacy = replace(manifest, control=legacy_control)
    assert reassemble_distributed_program(mapped, local, [legacy], arch) == mapped


@pytest.mark.parametrize("terms", [(1.0, 1e-17, -1.0), (-0.1,)])
def test_persisted_remote_numeric_phase_keeps_exact_entry_sum(
    terms: tuple[float, ...], tmp_path: Path
) -> None:
    import json
    import math
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    with source.if_test((source.clbits[0], True)):
        for phase in terms:
            source.append(GlobalPhaseGate(phase), [])
        source.cx(0, 3)

    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    control = saved["control"]
    assert control["phase_encoding"] == 2
    manifest = replace(operation, params=tuple(saved["params"]), control=control)
    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)
    path.write_text(original, encoding="utf-8")
    reloaded = _load_qasm_circuit(str(path))
    reassemble_distributed_program(reloaded, program.local_circuits, [manifest], arch)

    if len(terms) > 1:
        assert control["phase_segments"][0]["entry"] == 1e-17
        path.write_text(original.replace("  gphase(1e-17);\n", ""), encoding="utf-8")
        with pytest.raises(
            ValueError, match="different classical control or scalar phase"
        ):
            reassemble_distributed_program(
                _load_qasm_circuit(str(path)), program.local_circuits, [manifest], arch
            )
    else:
        # QuPort c043 recorded the wrapped entry before exposing its correction.
        legacy = {
            key: value for key, value in control.items() if key != "phase_encoding"
        }
        legacy["phase_segments"] = [
            {"entry": terms[0] % math.tau, "entry_residuals": [], "after_exits": []}
        ]
        reassemble_distributed_program(
            reloaded, program.local_circuits, [replace(manifest, control=legacy)], arch
        )


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("symbolic", [False, True])
def test_persisted_remote_raw_phase_rejects_a_different_turn_count(
    tmp_path: Path, combined: bool, symbolic: bool
) -> None:
    import json
    import math
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    phase = math.tau if combined else math.ldexp(math.tau, 50)
    angles = (math.pi, math.pi) if combined else (phase,)
    with source.if_test((source.clbits[0], True)):
        if symbolic:
            source.append(GlobalPhaseGate(Parameter("theta")), [])
        for angle in angles:
            source.append(GlobalPhaseGate(angle), [])
        source.cx(0, 3)

    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    control = saved["control"]
    (segment,) = control["phase_segments"]
    assert segment["entry"] == ("symbolic" if symbolic else 0.0)
    assert segment["raw_entry"] == list(phase.as_integer_ratio())
    manifest = replace(operation, params=tuple(saved["params"]), control=control)
    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)
    path.write_text(original, encoding="utf-8")
    reloaded = _load_qasm_circuit(str(path))
    merged = reassemble_distributed_program(
        reloaded, program.local_circuits, [manifest], arch
    )
    body = merged.data[0].operation.blocks[0]
    assert any(
        type(item.operation) is GlobalPhaseGate and item.operation.params == [phase]
        for item in body.data
    )

    different = original.replace(f"gphase({angles[0]});", "gphase(0.0);")
    assert different != original
    path.write_text(different, encoding="utf-8")
    changed = _load_qasm_circuit(str(path))
    with pytest.raises(ValueError, match="different classical control or scalar phase"):
        reassemble_distributed_program(
            changed, program.local_circuits, [manifest], arch
        )

    old_control = control | {
        "phase_segments": [
            {key: value for key, value in segment.items() if key != "raw_entry"}
        ]
    }
    legacy_control = {k: v for k, v in old_control.items() if k != "phase_encoding"}
    legacy_control["phase_segments"] = [
        {
            k: v
            for k, v in old_control["phase_segments"][0].items()
            if k not in {"expressions", "symbolic_bindings"}
        }
    ]
    for legacy in (old_control, legacy_control):
        old_manifest = replace(manifest, control=legacy)
        reassemble_distributed_program(
            changed, program.local_circuits, [old_manifest], arch
        )


@pytest.mark.parametrize("symbolic", [False, True])
def test_persisted_remote_entry_detects_added_raw_phase(
    tmp_path: Path, symbolic: bool
) -> None:
    import json
    import math
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    with source.if_test((source.clbits[0], True)):
        if symbolic:
            source.append(GlobalPhaseGate(Parameter("theta")), [])
        source.cx(0, 3)
    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    control = saved["control"]
    (segment,) = control["phase_segments"]
    assert segment["raw_entry"] is None
    if not symbolic:
        assert segment["symbolic_bindings"] == {}
    manifest = replace(operation, params=tuple(saved["params"]), control=control)
    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)
    path.write_text(original, encoding="utf-8")
    reassemble_distributed_program(
        _load_qasm_circuit(path), program.local_circuits, [manifest], arch
    )

    edited = original.replace("  cx ", f"  gphase({math.ldexp(math.tau, 50)});\n  cx ")
    assert edited != original
    path.write_text(edited, encoding="utf-8")
    changed = _load_qasm_circuit(path)
    with pytest.raises(ValueError, match="different classical control or scalar phase"):
        reassemble_distributed_program(
            changed, program.local_circuits, [manifest], arch
        )

    segment.pop("raw_entry")
    reassemble_distributed_program(changed, program.local_circuits, [manifest], arch)


@pytest.mark.parametrize("wrapped", [False, True])
def test_persisted_remote_checks_deferred_phase_scale_and_input(
    tmp_path: Path, wrapped: bool
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    path = tmp_path / "deferred_remote_phase.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; pow(2) @ pow(1e308) @ gphase(theta);",
        encoding="utf-8",
    )
    phase = _load_qasm_circuit(path).data[0].operation
    values = {"theta": 2.5e-309}
    if wrapped:
        shell = QuantumCircuit(global_phase=Parameter("offset"))
        shell.append(phase, [])
        phase = shell.to_gate()
        values["offset"] = 0.25
    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    with source.if_test((source.clbits[0], True)):
        source.append(phase, [])
        source.cx(0, 3)

    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    control = saved["control"]
    assert control["deferred_phases"] == [
        {
            "block": 0,
            "interval": 0,
            "scale": hex(2 * int(1e308)),
            "angle": "input_" + "theta".encode().hex(),
        }
    ]
    manifest = replace(operation, params=tuple(saved["params"]), control=control)
    original = qasm3_text(source)
    path.write_text(original, encoding="utf-8")

    def reassemble() -> QuantumCircuit:
        return reassemble_distributed_program(
            _load_qasm_circuit(path), program.local_circuits, [manifest], arch
        )

    expected = source.assign_parameters(values).data[0].operation.blocks[0]
    loaded = reassemble().assign_parameters(values).data[0].operation.blocks[0]
    assert Operator(loaded).data == pytest.approx(Operator(expected).data, abs=5e-16)
    path.write_text(original.replace("pow(2) @", "pow(1) @ pow(2) @"), encoding="utf-8")
    reassemble()

    for edited in (
        original.replace("pow(2) @", "pow(3) @"),
        original.replace("gphase(theta);", "gphase(theta + 0.125);"),
    ):
        assert edited != original
        path.write_text(edited, encoding="utf-8")
        with pytest.raises(
            ValueError, match="different classical control or scalar phase"
        ):
            reassemble()

    if not wrapped:
        # The earlier record treated this zero-wire operation as an ordinary
        # instruction. Its saved offset therefore still counts the phase.
        legacy = json.loads(json.dumps(control))
        del legacy["deferred_phases"]
        legacy["body_gates"][0]["instruction"] = 1
        legacy["nested"][0]["instruction"] = 1
        path.write_text(original, encoding="utf-8")
        reassemble_distributed_program(
            _load_qasm_circuit(path),
            program.local_circuits,
            [replace(manifest, control=legacy)],
            arch,
        )


@pytest.mark.parametrize("form", ["remote", "conditioned", "bound"])
def test_bundle_preserves_deferred_controlled_phase(tmp_path: Path, form: str) -> None:
    import json
    from dataclasses import replace

    import numpy as np
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport._phase import _DeferredControlledPhaseGate, _DeferredPhaseDivision
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    theta = Parameter("theta")
    value = 5e-309
    scale = int(1e308)
    bound = form == "bound"
    conditioned = form == "conditioned"
    division = _DeferredPhaseDivision(2) if bound else None
    arch = _wide_gate_arch(2, 2)
    first, second = (arch.block_of_qpu(i).compute for i in range(2))
    controls = [first[1], second[0], first[0]]
    source = QuantumCircuit(arch.n_phys, int(conditioned))
    gate = _DeferredControlledPhaseGate(
        value if bound else theta, (scale,), 3, 0b011, division=division
    )
    if conditioned:
        with source.if_test((source.clbits[0], True)):
            source.append(gate, controls)
    else:
        source.append(gate, controls)
    program = split_into_qpus(source, arch)
    (original,) = program.remote_ops
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    metadata = record["control"]
    leaf = metadata["nested"][0]["control"] if conditioned else metadata
    phase = leaf["deferred_controlled_phase"]
    assert phase["width"] == 3
    assert phase["control_state"] == "0x3"
    assert phase["scale"] == hex(scale)
    if bound:
        assert phase["evaluation"] == "binary64-division"
    else:
        assert phase["angle"] == "input_" + "theta".encode().hex()
    manifest = replace(original, params=tuple(record["params"]), control=metadata)
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    qasm = qasm3_text(source)
    assert "ctrl(2) @ negctrl @ pow(1e+308) @ gphase(" in qasm
    path.write_text(qasm, encoding="utf-8")

    def replay() -> QuantumCircuit:
        return reassemble_distributed_program(
            _load_qasm_circuit(path), local, [manifest], arch
        )

    reassembled = replay()
    if not bound:
        reassembled = reassembled.assign_parameters({"theta": value})
    expected_angle = (value / 2 if bound else value) * scale
    if conditioned:
        instruction = reassembled.data[0]
        body = instruction.operation.blocks[0]
        wires = [reassembled.find_bit(bit).index for bit in instruction.qubits]
        positions = [wires.index(phys) for phys in controls]
        operator = Operator(body).data
    else:
        positions = controls
        operator = Operator(reassembled).data
    expected = np.diag(
        [
            (
                np.exp(1j * expected_angle)
                if [basis >> bit & 1 for bit in positions] == [1, 1, 0]
                else 1
            )
            for basis in range(len(operator))
        ]
    )
    np.testing.assert_allclose(operator, expected, rtol=0, atol=5e-16)

    for changed in (
        qasm.replace("ctrl(2) @ negctrl", "negctrl @ ctrl(2)"),
        qasm.replace("pow(1e+308)", "pow(2) @ pow(1e+308)"),
    ):
        assert changed != qasm
        path.write_text(changed, encoding="utf-8")
        with pytest.raises(
            ValueError, match="different classical control or scalar phase"
        ):
            replay()


@pytest.mark.parametrize("form", ["bound", "conditioned", "symbolic"])
def test_persisted_remote_checks_bound_deferred_phase_wrappers(
    tmp_path: Path, form: str
) -> None:
    import json
    from dataclasses import replace

    import numpy as np
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport._phase import _DeferredControlledPhaseGate, _DeferredPhaseDivision
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        RemoteOp,
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    theta = Parameter("theta")
    angle = 5e-309
    scale = int(1e308)
    symbolic = form == "symbolic"
    conditioned = form == "conditioned"
    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    gate = _DeferredControlledPhaseGate(
        theta if symbolic else angle,
        (scale,),
        2,
        1,
        division=_DeferredPhaseDivision(2),
    )
    definition = QuantumCircuit(2, name="phase_wrapper")
    definition.append(gate, [1, 0])
    wrapper = definition.to_gate()
    source = QuantumCircuit(arch.n_phys, int(conditioned))
    if conditioned:
        with source.if_test((source.clbits[0], True)):
            source.append(wrapper, [0, other])
    else:
        source.append(wrapper, [0, other])

    program = split_into_qpus(source, arch)
    (remote,) = program.remote_ops
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    digest = record.get("definition_sha256")
    if conditioned:
        (body_gate,) = record["control"]["body_gates"]
        assert len(body_gate["definition_sha256"]) == 64
    elif symbolic:
        assert digest is None
    else:
        assert len(digest) == 64
    manifest = replace(
        remote,
        params=tuple(record["params"]),
        control=record.get("control"),
        definition_sha256=digest,
    )
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)

    def replay(text: str, saved: RemoteOp = manifest) -> QuantumCircuit:
        path.write_text(text, encoding="utf-8")
        return reassemble_distributed_program(
            _load_qasm_circuit(path), local, [saved], arch
        )

    merged = replay(original)
    if symbolic:
        merged = merged.assign_parameters({"theta": angle})
    wires = list(range(arch.n_phys))
    body = merged
    if conditioned:
        instruction = merged.data[0]
        wires = [merged.find_bit(qubit).index for qubit in instruction.qubits]
        body = instruction.operation.blocks[0]
    closed, opened = wires.index(other), wires.index(0)
    expected = np.diag(
        [
            (
                np.exp(1j * (angle / 2) * scale)
                if index >> closed & 1 and not index >> opened & 1
                else 1
            )
            for index in range(1 << body.num_qubits)
        ]
    )
    np.testing.assert_allclose(Operator(body).data, expected, rtol=0, atol=5e-16)
    if symbolic:
        return

    replay(original.replace("pow(1e+308)", "pow(1) @ pow(1e+308)"))
    if not conditioned:
        # Files written before the new portable leaf existed remain readable.
        replay(original, replace(manifest, definition_sha256=None))
    message = (
        "different classical control" if conditioned else "different gate definition"
    )
    for changed in (
        original.replace("pow(1e+308)", "pow(2) @ pow(1e+308)"),
        original.replace("ctrl @ negctrl", "negctrl @ ctrl"),
        original.replace("/ 2)", "/ 3)"),
    ):
        assert changed != original
        with pytest.raises(ValueError, match=message):
            replay(changed)


@pytest.mark.parametrize("form", ["scalar", "controlled", "bound", "wrapper"])
@pytest.mark.parametrize("chain", [False, True], ids=["product", "chain"])
def test_persisted_remote_checks_deferred_phase_arithmetic(
    tmp_path: Path, form: str, chain: bool
) -> None:
    import json
    from dataclasses import replace
    from fractions import Fraction
    from math import sin

    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport._phase import (
        _DeferredControlledPhaseGate,
        _DeferredPhaseDivision,
        _DeferredPhaseProduct,
        _DeferredScalarPhaseGate,
    )
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    value = float.fromhex(
        "0x0.4eab2a5504f72p-1022" if chain else "0x0.002c2e1b755b5p-1022"
    )
    scale = int(1e308)
    multiplication = _DeferredPhaseProduct(0.1)
    operations = (
        (multiplication, _DeferredPhaseDivision(-3)) if chain else (multiplication,)
    )
    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    scalar = form == "scalar"
    source = QuantumCircuit(arch.n_phys, int(scalar))
    if scalar:
        with source.if_test((source.clbits[0], True)):
            phase = _DeferredScalarPhaseGate(
                Parameter("theta"), (scale,), operations=operations
            )
            source.append(phase, [])
            source.cx(0, other)
    else:
        controlled = _DeferredControlledPhaseGate(
            Parameter("theta") if form == "controlled" else value,
            (scale,),
            2,
            1,
            operations=operations,
        )
        if form == "wrapper":
            definition = QuantumCircuit(2, name="phase_wrapper")
            definition.append(controlled, [0, 1])
            source.append(definition.to_gate(), [other, 0])
        else:
            source.append(controlled, [other, 0])

    program = split_into_qpus(source, arch)
    (remote,) = program.remote_ops
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    if form == "wrapper":
        assert len(record["definition_sha256"]) == 64
    else:
        control = record["control"]
        phase_record = (
            control["deferred_phases"][0]
            if scalar
            else control["deferred_controlled_phase"]
        )
        assert phase_record["evaluation"] == (
            "binary64-chain" if chain else "binary64-multiplication"
        )
        assert phase_record.get("operation_count") == (2 if chain else None)
        assert " * " in phase_record["angle"]
    manifest = replace(
        remote,
        params=tuple(record["params"]),
        control=record.get("control"),
        definition_sha256=record.get("definition_sha256"),
    )
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)

    def replay(text: str) -> QuantumCircuit:
        path.write_text(text, encoding="utf-8")
        return reassemble_distributed_program(
            _load_qasm_circuit(path), local, [manifest], arch
        )

    assert (
        "phase binding deferred chain 2" if chain else "phase binding deferred product"
    ) in original
    merged = replay(original)
    if merged.parameters:
        merged = merged.assign_parameters({"theta": value})
    body = merged.data[0].operation.blocks[0] if scalar else merged
    index = 0 if scalar else 1 << other
    phase_input = (value * 0.1) / -3 if chain else value * 0.1
    expected = sin(float(Fraction(phase_input) * scale))
    assert Operator(body).data[index, index].imag == pytest.approx(
        expected, abs=5e-17 if chain else 2e-18, rel=0
    )

    if chain:
        base = "theta" if scalar or form == "controlled" else repr(value)
        changed = original.replace(f"(({base}) * 0.1) / -3", f"(({base}) / -3) * 0.1")
    else:
        changed = original.replace("deferred product", "deferred quotient").replace(
            " * 0.1)", " / 10)"
        )
    assert changed != original
    message = (
        "different gate definition"
        if form == "wrapper"
        else "different classical control"
    )
    with pytest.raises(ValueError, match=message):
        replay(changed)


def test_deferred_phase_chain_preserves_its_symbolic_argument(tmp_path: Path) -> None:
    from dataclasses import replace

    from qiskit.circuit import Parameter

    pytest.importorskip("qiskit_qasm3_import")

    from quport._phase import (
        _DeferredControlledPhaseGate,
        _DeferredPhaseDivision,
        _DeferredPhaseProduct,
    )
    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    source = QuantumCircuit(arch.n_phys)
    theta = Parameter("theta")
    operations = (_DeferredPhaseProduct(0.1), _DeferredPhaseDivision(-3))
    gate = _DeferredControlledPhaseGate(theta / 2, (2,), 2, 1, operations=operations)
    source.append(gate, [other, 0])
    program = split_into_qpus(source, arch)
    (manifest,) = program.remote_ops
    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)
    path.write_text(original, encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    assert reloaded.data[0].operation.operations == operations
    reassemble_distributed_program(reloaded, program.local_circuits, [manifest], arch)

    changed = original.replace("deferred chain 2", "deferred chain 3")
    assert changed != original
    path.write_text(changed, encoding="utf-8")
    altered = _load_qasm_circuit(path)
    assert len(altered.data[0].operation.operations) == 3
    # Repairing the call argument alone cannot validate a changed evaluation boundary.
    changed_manifest = replace(manifest, params=tuple(altered.data[0].operation.params))
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            altered, program.local_circuits, [changed_manifest], arch
        )


def test_persisted_remote_normalizes_deferred_phase_expression_order(
    tmp_path: Path,
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit
    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    path = tmp_path / "commuted_deferred_remote_phase.qasm"
    source = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] a;
input float[64] b;
input float[64] c;
bit flag;
qubit[6] q;
if (flag) {
  // quport: phase binding deferred
  pow(2) @ pow(1e308) @ gphase(a - (b + c));
  cx q[0], q[3];
}
"""
    path.write_text(source, encoding="utf-8")
    program = split_into_qpus(_load_qasm_circuit(path), arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    manifest = replace(
        operation, params=tuple(saved["params"]), control=saved["control"]
    )
    assert manifest.control is not None
    assert (
        manifest.control["deferred_phases"][0]["angle"]
        == "input_61 - (input_62 + input_63)"
    )

    path.write_text(source.replace("b + c", "c + b"), encoding="utf-8")
    reassemble_distributed_program(
        _load_qasm_circuit(path), program.local_circuits, [manifest], arch
    )
    path.write_text(source.replace("a - (b + c)", "a - b - c"), encoding="utf-8")
    with pytest.raises(ValueError, match="different classical control or scalar phase"):
        reassemble_distributed_program(
            _load_qasm_circuit(path), program.local_circuits, [manifest], arch
        )


def test_persisted_remote_replays_deferred_sine_phase(tmp_path: Path) -> None:
    import json
    from cmath import exp
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    path = tmp_path / "deferred_sine_phase.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; input float[64] theta; '
        "bit flag; qubit[6] q; "
        "if (flag) { pow(1e308) @ gphase(sin(theta)); cx q[0], q[3]; }",
        encoding="utf-8",
    )
    source = _load_qasm_circuit(path)
    arch = _wide_gate_arch(2, 2)
    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    manifest = replace(
        operation, params=tuple(saved["params"]), control=saved["control"]
    )
    assert manifest.control is not None
    (phase,) = manifest.control["deferred_phases"]
    assert phase["angle"] == "sin(input_7468657461)"
    assert phase["scale"] == hex(int(1e308))

    path.write_text(qasm3_text(source), encoding="utf-8")
    loaded = reassemble_distributed_program(
        _load_qasm_circuit(path), program.local_circuits, [manifest], arch
    )
    theta = 5e-309
    block = loaded.assign_parameters({"theta": theta}).data[0].operation.blocks[0]
    assert Operator(block).data[0, 0] == pytest.approx(
        exp(1j * (theta * 1e308)), abs=5e-16, rel=0
    )


def test_persisted_remote_checks_deferred_phase_after_possible_break(
    tmp_path: Path,
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    path = tmp_path / "ordered_deferred_remote_phase.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; pow(1e18) @ gphase(theta);",
        encoding="utf-8",
    )
    phase = _load_qasm_circuit(path).data[0].operation
    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    with source.for_loop(range(2)):
        with source.if_test((source.clbits[0], True)):
            source.break_loop()
        source.append(phase, [])
        source.cx(0, 3)
    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    assert operation.control is not None
    assert operation.control["deferred_phases"][0]["interval"] == 1
    saved = json.loads(json.dumps(operation.to_dict()))
    manifest = replace(
        operation, params=tuple(saved["params"]), control=saved["control"]
    )
    original = qasm3_text(source)
    path.write_text(original, encoding="utf-8")
    reassemble_distributed_program(
        _load_qasm_circuit(path), program.local_circuits, [manifest], arch
    )

    marker = original.index("  // quport: phase binding deferred")
    end = original.index(";\n", marker) + 2
    branch = original.index("  if ")
    edited = (
        original[:branch]
        + original[marker:end]
        + original[branch:marker]
        + original[end:]
    )
    path.write_text(edited, encoding="utf-8")
    with pytest.raises(ValueError, match="different classical control or scalar phase"):
        reassemble_distributed_program(
            _load_qasm_circuit(path), program.local_circuits, [manifest], arch
        )


def test_persisted_remote_detects_an_added_deferred_scalar_phase(
    tmp_path: Path,
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    source.rx(Parameter("theta"), 0)
    with source.if_test((source.clbits[0], True)):
        source.cx(0, 3)
    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    assert operation.control is not None
    assert operation.control["deferred_phases"] == []
    saved = json.loads(json.dumps(operation.to_dict()))
    manifest = replace(
        operation, params=tuple(saved["params"]), control=saved["control"]
    )

    path = tmp_path / "added_deferred_remote_phase.qasm"
    original = qasm3_text(source)
    assert original.endswith("}\n")
    path.write_text(
        original[:-2]
        + "  // quport: phase binding deferred\n"
        + "  pow(2) @ pow(1e+308) @ gphase(theta);\n}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="different classical control or scalar phase"):
        reassemble_distributed_program(
            _load_qasm_circuit(path), program.local_circuits, [manifest], arch
        )


def test_persisted_remote_entry_checks_symbolic_phase_binding(tmp_path: Path) -> None:
    import json
    import math
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    theta = Parameter("theta")
    angle = math.ldexp(math.tau, 50)
    with source.if_test((source.clbits[0], True)):
        source.append(GlobalPhaseGate(theta + angle), [])
        source.cx(0, 3)
    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    control = saved["control"]
    (segment,) = control["phase_segments"]
    assert set(segment["symbolic_bindings"]["0"]) == {"gate"}
    manifest = replace(operation, params=tuple(saved["params"]), control=control)

    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)
    path.write_text(original, encoding="utf-8")
    merged = reassemble_distributed_program(
        _load_qasm_circuit(path), program.local_circuits, [manifest], arch
    )
    body = merged.assign_parameters({"theta": 0}).data[0].operation.blocks[0]
    expected = source.assign_parameters({"theta": 0}).data[0].operation.blocks[0]
    assert Operator(body).data[0, 0] == Operator(expected).data[0, 0]

    marker = "// quport: phase binding gate"
    phase = next(line.strip() for line in original.splitlines() if "gphase(" in line)
    for changed in (
        original.replace(marker, ""),
        original.replace(marker, "// quport: phase binding header"),
        original.replace(phase, "gphase(theta);"),
    ):
        assert changed != original
        path.write_text(changed, encoding="utf-8")
        with pytest.raises(
            ValueError, match="different classical control or scalar phase"
        ):
            reassemble_distributed_program(
                _load_qasm_circuit(path), program.local_circuits, [manifest], arch
            )


@pytest.mark.parametrize("changed_substitution", [False, True])
def test_persisted_remote_real_divisor_phase_keeps_its_coefficient_proof(
    tmp_path: Path,
    changed_substitution: bool,
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    a, b, c = map(Parameter, "abc")
    if changed_substitution:
        removed = Parameter("removed")
        bindings = {removed: b + c}
        angle = ((a - removed) / 0.3).subs(bindings)
        bindings[removed] = b - c
    else:
        angle = (a - (b + c)) / 0.3
    with source.if_test((source.clbits[0], True)):
        source.append(GlobalPhaseGate(angle), [])
        source.cx(0, 3)
    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    segment = saved["control"]["phase_segments"][0]
    assert segment["expressions"]["0"]
    assert segment["symbolic_bindings"]["0"]["gate"][1]
    manifest = replace(
        operation, params=tuple(saved["params"]), control=saved["control"]
    )

    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)
    path.write_text(original, encoding="utf-8")
    loaded = reassemble_distributed_program(
        _load_qasm_circuit(path), program.local_circuits, [manifest], arch
    )
    values = {"a": 0.125, "b": 1e16, "c": -1e16}
    expected = source.assign_parameters(values).data[0].operation.blocks[0]
    actual = loaded.assign_parameters(values).data[0].operation.blocks[0]
    assert actual.data[0].operation.params[0] == expected.data[0].operation.params[0]

    phase = next(line.strip() for line in original.splitlines() if "gphase(" in line)
    path.write_text(
        original.replace(phase, "gphase(4.0 * (a - (b + c)));"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="different classical control or scalar phase"):
        reassemble_distributed_program(
            _load_qasm_circuit(path), program.local_circuits, [manifest], arch
        )


def test_persisted_remote_entry_checks_absence_of_symbolic_phases(
    tmp_path: Path,
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    source.rx(Parameter("theta"), 1)
    with source.if_test((source.clbits[0], True)):
        source.cx(0, 3)
    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    control = saved["control"]
    assert control["phase_segments"][0]["symbolic_bindings"] == {}
    manifest = replace(operation, params=tuple(saved["params"]), control=control)
    original = qasm3_text(source)
    changed = original.replace(
        "  cx ",
        "  // quport: phase binding header\n"
        "  gphase(theta);\n"
        "  // quport: phase binding gate\n"
        "  gphase(-theta);\n"
        "  cx ",
    )
    assert changed != original
    path = tmp_path / "mapped.qasm"
    path.write_text(changed, encoding="utf-8")
    with pytest.raises(ValueError, match="different classical control or scalar phase"):
        reassemble_distributed_program(
            _load_qasm_circuit(path), program.local_circuits, [manifest], arch
        )


def test_persisted_remote_phase_binding_checks_independent_term_binds(
    tmp_path: Path,
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import RemoteOp, qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    theta, delta, drive = map(Parameter, ("theta", "delta", "drive"))
    source = QuantumCircuit(arch.n_phys, 1)
    source.rx(theta, 1)
    with source.if_test((source.clbits[0], True)):
        source.append(GlobalPhaseGate(theta + delta), [])
        source.append(GlobalPhaseGate(drive - theta), [])
        source.cx(0, 3)
    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    control = saved["control"]
    bindings = control["phase_segments"][0]["symbolic_bindings"]["0"]
    assert len(bindings["gate"][2]) == 2
    manifest = replace(operation, params=tuple(saved["params"]), control=control)
    original = qasm3_text(source)
    lines = original.splitlines()
    first, second = [index for index, line in enumerate(lines) if "gphase(" in line]
    path = tmp_path / "mapped.qasm"
    bindings_at_execution = {"theta": 1e16, "delta": 0.125, "drive": 0.0}

    def reassembled_entry(with_manifest: RemoteOp) -> complex:
        loaded = _load_qasm_circuit(path)
        merged = reassemble_distributed_program(
            loaded, program.local_circuits, [with_manifest], arch
        ).assign_parameters(bindings_at_execution)
        body = next(
            item.operation.blocks[0]
            for item in merged.data
            if item.operation.name == "if_else"
        )
        return complex(Operator(body).data[0, 0])

    path.write_text(original, encoding="utf-8")
    expected = reassembled_entry(manifest)
    lines[first], lines[second] = lines[second], lines[first]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert reassembled_entry(manifest) == pytest.approx(expected)

    lines[first], lines[second] = "  gphase(delta);", "  gphase(drive);"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="different classical control or scalar phase"):
        reassembled_entry(manifest)

    # Older binding records only attested to the total coefficients.
    bindings["gate"].pop()
    altered = reassembled_entry(manifest)
    assert abs(altered - expected) > 0.1


def test_persisted_remote_phase_binding_checks_cancelled_denominator_terms(
    tmp_path: Path,
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    theta, drive, delta = map(Parameter, ("theta", "drive", "delta"))
    source = QuantumCircuit(arch.n_phys, 1)
    with source.if_test((source.clbits[0], True)):
        source.append(GlobalPhaseGate(theta / drive), [])
        source.append(GlobalPhaseGate(delta - theta / drive), [])
        source.cx(0, 3)
    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    control = saved["control"]
    (segment,) = control["phase_segments"]
    assert "rational_expressions" not in segment
    binding = segment["symbolic_bindings"]["0"]["gate"]
    assert binding[1] is None
    assert all(term is not None for term in binding[2])
    manifest = replace(operation, params=tuple(saved["params"]), control=control)
    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)
    path.write_text(original, encoding="utf-8")
    reassemble_distributed_program(
        _load_qasm_circuit(path), program.local_circuits, [manifest], arch
    )

    first = next(line.strip() for line in original.splitlines() if "gphase(" in line)
    tampered = original.replace(
        first, "gphase(theta / drive + (1 / delta - 1 / delta));", 1
    )
    assert tampered != original
    path.write_text(tampered, encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    with pytest.raises(ValueError, match="different classical control or scalar phase"):
        reassemble_distributed_program(
            reloaded, program.local_circuits, [manifest], arch
        )

    binding.pop()
    reassemble_distributed_program(reloaded, program.local_circuits, [manifest], arch)


@pytest.mark.parametrize(
    ("terms", "legacy_entry"),
    [
        ((1.0, 1e-17, -1.0), 0.0),
        ((1.0, -0.9999999999999999), 0.0),
        ((-0.1, -0.2, 0.3), 6.283185307179585),
        ((-1.0, 0.9999999999999999), "symbolic"),
    ],
)
def test_legacy_remote_phase_replays_original_rounding(
    terms: tuple[float, ...], legacy_entry: float | str, tmp_path: Path
) -> None:
    import json
    from dataclasses import replace
    from fractions import Fraction
    from math import tau

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    with source.if_test((source.clbits[0], True)):
        if legacy_entry == "symbolic":
            source.append(GlobalPhaseGate(Parameter("theta")), [])
        for phase in terms:
            source.append(GlobalPhaseGate(phase), [])
        source.cx(0, 3)

    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (saved,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    control = saved["control"]
    del control["phase_encoding"]
    control["phase_segments"] = [
        {"entry": legacy_entry, "entry_residuals": [], "after_exits": []}
    ]
    manifest = replace(
        program.remote_ops[0], params=tuple(saved["params"]), control=control
    )
    local = {
        qpu: _load_qasm_circuit(str(files[f"qpu_{qpu}"]))
        for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(
        "\n".join(
            line
            for line in qasm3_text(source).splitlines()
            if "quport: phase binding" not in line
        )
        + "\n",
        encoding="utf-8",
    )
    reloaded = _load_qasm_circuit(str(path))

    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    body = merged.data[0].operation.blocks[0]
    if legacy_entry == "symbolic":
        assert str(body.global_phase) == "theta"
    exact_phase = sum(
        (
            Fraction(item.operation.params[0])
            for item in body.data
            if type(item.operation) is GlobalPhaseGate
        ),
        Fraction(body.global_phase) if isinstance(legacy_entry, float) else Fraction(),
    )
    assert exact_phase % Fraction(tau) == sum(map(Fraction, terms)) % Fraction(tau)

    # The replay no longer describes the block after an in-memory phase edit.
    body = reloaded.data[0].operation.blocks[0]
    if legacy_entry == "symbolic":
        body.global_phase *= 2
    else:
        body.append(GlobalPhaseGate(1e-20), [])
    with pytest.raises(ValueError, match="different classical control or scalar phase"):
        reassemble_distributed_program(reloaded, local, [manifest], arch)


@pytest.mark.parametrize("offset", [0, 1])
def test_persisted_remote_affine_phases_keep_inputs_and_lexical_indices(
    tmp_path: Path, offset: int
) -> None:
    import json
    import re
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    theta, index = Parameter("pi"), Parameter("q")
    with source.for_loop(range(3), index):
        source.append(GlobalPhaseGate(theta + (index + offset) / 2), [])
        source.append(GlobalPhaseGate(0.125), [])
        with source.if_test((source.clbits[0], True)):
            source.break_loop()
        source.append(GlobalPhaseGate(theta - index), [])
        source.cx(0, 3)

    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    control = saved["control"]
    expressions = control["phase_segments"][0]["expressions"]
    assert list(expressions) == ["0", "1"]
    assert ["loop_0", 1, 2] in expressions["0"]
    assert ["", 4 * offset + 1, 8] in expressions["0"]
    assert ["loop_0", -1, 1] in expressions["1"]
    manifest = replace(operation, params=tuple(saved["params"]), control=control)
    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)
    assert "quport_input_7069" in original
    assert "quport_loop_index" in original
    path.write_text(original, encoding="utf-8")
    reloaded = _load_qasm_circuit(str(path))
    local = program.local_circuits
    reassemble_distributed_program(reloaded, local, [manifest], arch)

    division = re.compile(r"/\s*2\b")
    phase_line = next(
        line
        for line in original.splitlines()
        if "gphase(" in line and division.search(line)
    )
    prefix, _, angle = phase_line.partition("gphase(")
    added_pole = original.replace(
        phase_line,
        f"{prefix}gphase(({angle[:-2]}) * (quport_input_7069 / quport_input_7069));",
        1,
    )
    # Each replacement keeps a symbolic phase at the same position.
    for changed in (
        original.replace("gphase(0.125);", "gphase(0.25);"),
        division.sub("/4", original, count=1),
        added_pole,
    ):
        assert changed != original
        path.write_text(changed, encoding="utf-8")
        with pytest.raises(
            ValueError, match="different classical control or scalar phase"
        ):
            reassemble_distributed_program(
                _load_qasm_circuit(str(path)), local, [manifest], arch
            )


@pytest.mark.parametrize("denominator", [2, 3])
@pytest.mark.parametrize("add_drive", [False, True])
def test_persisted_remote_affine_phase_keeps_exact_rational_offset(
    tmp_path: Path, denominator: int, add_drive: bool
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    theta, drive = map(Parameter, ("theta", "drive"))
    phase = (theta + (drive if add_drive else 0) + 1) / denominator
    with source.if_test((source.clbits[0], True)):
        source.append(GlobalPhaseGate(phase), [])
        source.cx(0, 3)

    program = split_into_qpus(source, arch)
    (remote,) = program.remote_ops
    saved = json.loads(json.dumps(remote.to_dict()))
    control = saved["control"]
    (segment,) = control["phase_segments"]
    assert segment["expressions"] == {
        "0": [
            ["", 1, denominator],
            *([["input_6472697665", 1, denominator]] if add_drive else []),
            ["input_7468657461", 1, denominator],
        ]
    }
    manifest = replace(remote, params=tuple(saved["params"]), control=control)

    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    reloaded = _load_qasm_circuit(str(path))
    merged = reassemble_distributed_program(
        reloaded, program.local_circuits, [manifest], arch
    )
    values = {"theta": 2, "drive": 0} if add_drive else {"theta": 2}
    body = merged.assign_parameters(values).data[0].operation.blocks[0]
    assert body.data[0].operation.params == [3 / denominator]


def test_persisted_remote_polynomial_phases_keep_inputs_and_lexical_indices(
    tmp_path: Path,
) -> None:
    import json
    import re
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    theta, index = Parameter("pi"), Parameter("q")
    with source.for_loop(range(3), index):
        source.append(GlobalPhaseGate(theta * index / 2), [])
        with source.if_test((source.clbits[0], True)):
            source.break_loop()
        source.append(GlobalPhaseGate(theta**2 - index**2), [])
        source.cx(0, 3)

    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    control = saved["control"]
    segment = control["phase_segments"][0]
    phases = segment["polynomial_expressions"]
    alias = "quport_input_7069".encode().hex()
    parameter = f"input_{alias}"
    assert list(phases) == ["0", "1"]
    assert phases["0"] == [[[parameter, "loop_0"], 1, 2]]
    assert phases["1"] == [
        [[parameter, parameter], 1, 1],
        [["loop_0", "loop_0"], -1, 1],
    ]
    manifest = replace(operation, params=tuple(saved["params"]), control=control)

    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)
    path.write_text(original, encoding="utf-8")
    local = program.local_circuits
    reassemble_distributed_program(
        _load_qasm_circuit(str(path)), local, [manifest], arch
    )

    phase_lines = [
        line for line in original.splitlines() if line.lstrip().startswith("gphase(")
    ]
    assert len(phase_lines) == 2
    loop_alias = re.search(r"\bquport_loop_index\w*\b", original)
    assert loop_alias is not None
    index_name = loop_alias.group()
    theta_name = "quport_input_7069"
    factored = f"gphase(({theta_name} + {index_name}) * ({theta_name} - {index_name}));"
    path.write_text(
        original.replace(phase_lines[1].lstrip(), factored), encoding="utf-8"
    )
    reassemble_distributed_program(
        _load_qasm_circuit(str(path)), local, [manifest], arch
    )

    # Changing the phase on either side of the break keeps its symbolic presence.
    for line in phase_lines:
        prefix, _, angle = line.partition("gphase(")
        for changed_angle in (
            f"2 * ({angle[:-2]})",
            f"({angle[:-2]}) * ({theta_name} / {theta_name})",
        ):
            changed = original.replace(line, f"{prefix}gphase({changed_angle});", 1)
            path.write_text(changed, encoding="utf-8")
            modified = _load_qasm_circuit(str(path))
            with pytest.raises(
                ValueError, match="different classical control or scalar phase"
            ):
                reassemble_distributed_program(modified, local, [manifest], arch)

    # Older v2 manifests contained only placement checks for these phases.
    segment.pop("polynomial_expressions")
    segment.pop("symbolic_bindings")
    reassemble_distributed_program(
        _load_qasm_circuit(str(path)), local, [manifest], arch
    )


def test_persisted_remote_rational_phases_keep_denominators_and_loop_bindings(
    tmp_path: Path,
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    theta, drive, index = map(Parameter, ("theta", "drive", "index"))
    with source.for_loop(range(3), index):
        source.append(GlobalPhaseGate(theta / (drive + index)), [])
        with source.if_test((source.clbits[0], True)):
            source.break_loop()
        source.append(GlobalPhaseGate(index / (2 * drive * (drive + 1))), [])
        source.cx(0, 3)

    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    control = saved["control"]
    segment = control["phase_segments"][0]
    phases = segment["rational_expressions"]
    drive_label = "input_" + "drive".encode().hex()
    theta_label = "input_" + "theta".encode().hex()
    ordered_denominator = [[[drive_label], 1, 1], [[drive_label, drive_label], 1, 1]]
    assert phases == {
        "0": [[[theta_label], [[[drive_label], 1, 1], [["loop_0"], 1, 1]], 1, 1]],
        "1": [[["loop_0"], ordered_denominator, 1, 2]],
    }
    manifest = replace(operation, params=tuple(saved["params"]), control=control)

    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)
    local = program.local_circuits
    path.write_text(original, encoding="utf-8")
    reassemble_distributed_program(
        _load_qasm_circuit(str(path)), local, [manifest], arch
    )

    entry_phase, ordered_phase = [
        line.strip() for line in original.splitlines() if "gphase(" in line
    ]
    equivalent = original.replace(
        entry_phase,
        "gphase((-2 * theta) / (-2 * index - 2 * drive)"
        " + (1 / (drive + index) - 1 / (drive + index)));",
    ).replace(
        ordered_phase,
        "gphase(index / 2 / drive / (1 + drive) + (1 / drive - 1 / drive));",
    )
    path.write_text(equivalent, encoding="utf-8")
    reassemble_distributed_program(
        _load_qasm_circuit(str(path)), local, [manifest], arch
    )

    for previous, changed in (
        (entry_phase, "gphase(theta / (drive + index + 1));"),
        (ordered_phase, "gphase(index / (2 * drive));"),
        # This expression agrees where both are defined, but fails at drive=0.
        (entry_phase, "gphase(drive * theta / (drive * drive + drive * index));"),
        # Qiskit can erase these extra denominator constraints when it loads
        # a phase, including when consecutive scalar statements cancel.
        (entry_phase, "gphase((theta / (drive + index)) * (theta / theta));"),
        (entry_phase, "gphase(theta / (drive + index) + (1 / theta - 1 / theta));"),
        (
            entry_phase,
            "gphase(theta / (drive + index)); gphase(1 / theta); gphase(-1 / theta);",
        ),
        (
            entry_phase,
            "gphase(theta / (drive + index)); ctrl(1 - 1) @ gphase(theta / theta - 1);",
        ),
        (ordered_phase, "gphase(index / (2 * drive * (drive + 1)) * (theta / theta));"),
    ):
        path.write_text(original.replace(previous, changed), encoding="utf-8")
        with pytest.raises(
            ValueError, match="different classical control or scalar phase"
        ):
            reassemble_distributed_program(
                _load_qasm_circuit(str(path)), local, [manifest], arch
            )

    # Bundles made before denominator metadata retain their existing checks.
    segment.pop("rational_expressions")
    segment.pop("symbolic_bindings")
    reassemble_distributed_program(
        _load_qasm_circuit(str(path)), local, [manifest], arch
    )


def test_persisted_symbolic_divisor_preserves_the_original_pole(tmp_path: Path) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    a, b, c, d, e = map(Parameter, "abcde")
    source.rx(e, 1)
    with source.if_test((source.clbits[0], True)):
        source.append(GlobalPhaseGate((a - (b + c)) / d * (e / e)), [])
        source.cx(0, 3)
    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    assert saved["control"]["phase_segments"][0]["rational_expressions"]["0"]
    manifest = replace(
        operation, params=tuple(saved["params"]), control=saved["control"]
    )

    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)
    path.write_text(original, encoding="utf-8")
    restored = reassemble_distributed_program(
        _load_qasm_circuit(path), program.local_circuits, [manifest], arch
    )
    values = {"a": 0.125, "b": 1e16, "c": -1e16, "d": 2.0, "e": 0.0}
    expected = source.assign_parameters(values).data[-1].operation.blocks[0]
    actual = restored.assign_parameters(values).data[-1].operation.blocks[0]
    assert actual.data[0].operation.params[0] == expected.data[0].operation.params[0]

    # A genuine pole stays present, even though Qiskit canceled e / e.
    with pytest.raises(ZeroDivisionError):
        restored.assign_parameters(dict(values, a=2.0, b=0.0, c=0.0, d=0.0))

    phase = next(line.strip() for line in original.splitlines() if "gphase(" in line)
    path.write_text(
        original.replace(phase, "gphase((a - (b + c)) / d * (e / e));"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="different classical control or scalar phase"):
        reassemble_distributed_program(
            _load_qasm_circuit(path), program.local_circuits, [manifest], arch
        )


def test_persisted_reciprocal_power_preserves_the_phase_pole(tmp_path: Path) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    a, b, c = map(Parameter, "abc")
    with source.if_test((source.clbits[0], True)):
        source.append(GlobalPhaseGate((a - (b + c)) ** -2), [])
        source.cx(0, 3)
    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    assert saved["control"]["phase_segments"][0]["rational_expressions"]["0"]
    manifest = replace(
        operation, params=tuple(saved["params"]), control=saved["control"]
    )

    path = tmp_path / "reciprocal.qasm"
    text = qasm3_text(source)
    phase = next(line.strip() for line in text.splitlines() if "gphase(" in line)
    for expression in (phase, "gphase(1/(a-b-c)**2);"):
        path.write_text(text.replace(phase, expression), encoding="utf-8")
        reassemble_distributed_program(
            _load_qasm_circuit(path), program.local_circuits, [manifest], arch
        )

    # The extra factor cancels algebraically but introduces a pole at a = 0.
    path.write_text(
        text.replace(phase, "gphase((a-(b+c))**(-2) * (a/a));"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="different classical control or scalar phase"):
        reassemble_distributed_program(
            _load_qasm_circuit(path), program.local_circuits, [manifest], arch
        )


@pytest.mark.parametrize("add_offset", [False, True])
@pytest.mark.parametrize("add_symbolic_term", [False, True])
def test_persisted_rational_phase_accepts_reduction_that_keeps_its_pole(
    tmp_path: Path, add_offset: bool, add_symbolic_term: bool
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    theta, drive = map(Parameter, ("theta", "drive"))
    with source.if_test((source.clbits[0], True)):
        source.append(GlobalPhaseGate(theta / (1 + drive)), [])
        if add_symbolic_term:
            source.append(GlobalPhaseGate(2 * drive), [])
        if add_offset:
            source.append(GlobalPhaseGate(0.125), [])
        source.cx(0, 3)
    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    control = saved["control"]
    (segment,) = control["phase_segments"]
    phases = segment["rational_expressions"]
    theta_label = "input_" + theta.name.encode().hex()
    drive_label = "input_" + drive.name.encode().hex()
    # A writer that retains symbolic factors records the unreduced fraction.
    # Other Qiskit releases cancel (1 + drive) when loading the same file.
    denominator = [
        [[], 1, 1],
        [[drive_label], 2, 1],
        [[drive_label, drive_label], 1, 1],
    ]
    rational = [
        [[drive_label, theta_label], denominator, 1, 1],
        [[theta_label], denominator, 1, 1],
    ]
    extra = [[[drive_label], [], 2, 1]] if add_symbolic_term else []
    phases["0"] = [*([[[], [], 1, 8]] if add_offset else []), *extra, *rational]
    gate_binding = segment["symbolic_bindings"]["0"]["gate"]
    gate_binding[1] = [*extra, *rational]
    if add_symbolic_term:
        gate_binding[2] = [rational, extra]
    manifest = replace(operation, params=tuple(saved["params"]), control=control)

    original = qasm3_text(source)
    old_phase = next(
        line.strip() for line in original.splitlines() if "gphase(" in line
    )
    phase = "theta * (1 + drive) / ((1 + drive) * (1 + drive))"
    path = tmp_path / "mapped.qasm"
    unchanged = original.replace(old_phase, f"gphase({phase});")
    path.write_text(unchanged, encoding="utf-8")
    reassemble_distributed_program(
        _load_qasm_circuit(path), program.local_circuits, [manifest], arch
    )

    altered = [
        original.replace(old_phase, f"gphase(2 * ({phase}));"),
        original.replace(old_phase, f"gphase(({phase}) * (theta / theta));"),
    ]
    if add_offset:
        altered.append(unchanged.replace("gphase(0.125);", "gphase(0.25);"))
    for changed in altered:
        path.write_text(changed, encoding="utf-8")
        with pytest.raises(
            ValueError, match="different classical control or scalar phase"
        ):
            reassemble_distributed_program(
                _load_qasm_circuit(path), program.local_circuits, [manifest], arch
            )


@pytest.mark.parametrize("numeric_terms", [(), (-0.1,), (0.1, 0.2), (-0.1, -1e-17)])
def test_persisted_remote_symbolic_definition_falls_back_for_inexact_folds(
    numeric_terms: tuple[float, ...], tmp_path: Path
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    theta = Parameter("theta")
    scalar = QuantumCircuit(name="scalar", global_phase=theta / 2)
    for term in numeric_terms:
        scalar.append(GlobalPhaseGate(term), [])
    with source.if_test((source.clbits[0], True)):
        source.append(scalar.to_gate(), [])
        source.cx(0, 3)

    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    control = saved["control"]
    segment = control["phase_segments"][0]
    assert ("expressions" in segment) == (not numeric_terms)
    manifest = replace(operation, params=tuple(saved["params"]), control=control)
    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)
    path.write_text(original, encoding="utf-8")
    reassemble_distributed_program(
        _load_qasm_circuit(str(path)), program.local_circuits, [manifest], arch
    )

    if not numeric_terms:
        changed = original.replace("theta/2", "theta/3")
    elif numeric_terms[-1] == -1e-17:
        assert segment["entry_residuals"] == [-1e-17]
        changed = original.replace("  gphase(-1e-17);\n", "")
    else:
        return
    assert changed != original
    path.write_text(changed, encoding="utf-8")
    with pytest.raises(ValueError, match="different classical control or scalar phase"):
        reassemble_distributed_program(
            _load_qasm_circuit(str(path)), program.local_circuits, [manifest], arch
        )


@pytest.mark.parametrize("exit_statement", ["break", "continue"])
def test_persisted_remote_loop_detects_a_phase_moved_across_an_exit(
    exit_statement: str, tmp_path: Path
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys, 1)
    with mapped.for_loop(range(2)):
        mapped.append(GlobalPhaseGate(0.125), [])
        with mapped.if_test((mapped.clbits[0], True)):
            if exit_statement == "break":
                mapped.break_loop()
            else:
                mapped.continue_loop()
        mapped.append(GlobalPhaseGate(0.25), [])
        mapped.append(GlobalPhaseGate(-1e-17), [])
        mapped.cx(0, 3)

    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (saved,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert saved["control"]["phase_segments"] == [
        {
            "entry": 0.125,
            "entry_residuals": [],
            "after_exits": [[0.25, -1e-17]],
            "raw_entry": None,
            "symbolic_bindings": {},
        }
    ]
    manifest = replace(
        program.remote_ops[0], params=tuple(saved["params"]), control=saved["control"]
    )
    local = {
        qpu: _load_qasm_circuit(str(files[f"qpu_{qpu}"]))
        for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    original = qasm3_text(mapped)
    path.write_text(original, encoding="utf-8")
    reloaded = _load_qasm_circuit(str(path))
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    assert qasm3_text(merged) == qasm3_text(reloaded)

    for changed in (
        original.replace("gphase(0.125);", "gphase(0.375);").replace(
            "  gphase(0.25);\n", ""
        ),
        original.replace("  gphase(-1e-17);\n", ""),
    ):
        assert changed != original
        path.write_text(changed, encoding="utf-8")
        with pytest.raises(
            ValueError, match="different classical control or scalar phase"
        ):
            reassemble_distributed_program(
                _load_qasm_circuit(str(path)), local, [manifest], arch
            )


@pytest.mark.parametrize("kind", ["idle", "all-idle", "nested-idle", "implicit"])
def test_persisted_remote_control_matches_classical_accesses(kind: str) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import ForLoopOp, IfElseOp

    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)

    def source(changed: bool = False) -> QuantumCircuit:
        mapped = QuantumCircuit(arch.n_phys, 2)
        if kind == "implicit":
            body = QuantumCircuit(2)
            body.cx(0, 1)
            mapped.append(IfElseOp((mapped.clbits[int(changed)], 1), body), [0, 3])
            return mapped

        body = QuantumCircuit(2, 2)
        body.cx(0, 1)
        if kind == "nested-idle":
            branch = QuantumCircuit(2, 2)
            branch.measure(0, int(changed))
            body.append(IfElseOp((body.clbits[0], 1), branch), [0, 1], [0, 1])
        elif kind == "idle" or changed:
            body.measure(0, int(changed))
        mapped.append(ForLoopOp(range(2), None, body), [0, 3], [1, 0])
        return mapped

    mapped = source()
    program = split_into_qpus(mapped, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    manifest = replace(
        operation, params=tuple(saved["params"]), control=saved["control"]
    )
    expected_accesses = {"all-idle": [], "implicit": [0]}.get(kind, [1])
    assert saved["control"]["classical_accesses"] == expected_accesses

    reloaded = qasm3.loads(qasm3_text(mapped))
    assert len(reloaded.data[0].clbits) != len(mapped.data[0].clbits)
    local = {
        qpu: qasm3.loads(qasm3_text(circuit))
        for qpu, circuit in program.local_circuits.items()
    }
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    assert qasm3_text(merged) == qasm3_text(reloaded)
    assert reassemble_distributed_program(mapped, local, [manifest], arch) == mapped

    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            qasm3.loads(qasm3_text(source(changed=True))), local, [manifest], arch
        )
    assert manifest.control is not None
    changed_accesses = [0] if expected_accesses != [0] else [1]
    tampered = replace(
        manifest, control=dict(manifest.control, classical_accesses=changed_accesses)
    )
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(reloaded, local, [tampered], arch)

    if kind == "idle":
        legacy_control = dict(manifest.control)
        legacy_control.pop("classical_accesses")
        legacy = replace(manifest, control=legacy_control)
        assert reassemble_distributed_program(mapped, local, [legacy], arch) == mapped
        with pytest.raises(ValueError, match="names classical bits"):
            reassemble_distributed_program(reloaded, local, [legacy], arch)


def test_wide_index_validation_preserves_a_remote_store_access_record(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    path = tmp_path / "remote_store.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; '
        f"qubit[{arch.n_phys}] q; bit[4] flags; "
        "if (flags[0]) { flags[(uint[65](1) << 64) >> 64] = true; "
        f"cx q[0], q[{other}]; }}",
        encoding="utf-8",
    )

    circuit = _load_qasm_circuit(path)
    (remote,) = split_into_qpus(circuit, arch).remote_ops
    # Earlier bundles record the full register for this Store index. Checking
    # its bounds on import must not change that stored access description.
    assert remote.control is not None
    assert remote.control["classical_accesses"] == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "form",
    ["bool-cast", "uint-cast", "wide-cast", "index", "left-shift", "right-shift"],
)
def test_persisted_remote_selectors_accept_width_independent_literals(
    tmp_path: Path, form: str
) -> None:
    import json
    from copy import deepcopy
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys, 3)
    (register,) = mapped.cregs
    literal = expr.Value(2, types.Uint(5))
    if form in ("uint-cast", "wide-cast"):
        width = 40 if form == "wide-cast" else 4
        with mapped.switch(expr.cast(literal, types.Uint(width))) as case:
            with case(2):
                mapped.cx(0, 3)
            with case(case.DEFAULT):
                mapped.z(0)
        fields = ("target", "operand")
    else:
        if form == "bool-cast":
            condition = expr.cast(literal, types.Bool())
            fields = ("condition", "operand")
        elif form == "index":
            condition = expr.index(expr.cast(register, types.Uint(3)), literal)
            fields = ("condition", "index")
        else:
            shift = expr.shift_left if form == "left-shift" else expr.shift_right
            condition = expr.equal(shift(register, literal), 1)
            fields = ("condition", "left", "right")
        with mapped.if_test(condition):
            mapped.cx(0, 3)

    source = qasm3_text(mapped)
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(source, encoding="utf-8")
    reloaded = _load_qasm_circuit(str(mapped_path))
    program = split_into_qpus(mapped, arch)
    bundle = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(bundle["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    local = {
        qpu: _load_qasm_circuit(str(bundle[f"qpu_{qpu}"]))
        for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    assert qasm3_text(merged) == source

    for change in ({"value": 0}, {"width": 1}):
        modified = deepcopy(record["control"])
        operand = modified
        for field in fields:
            operand = operand[field]
        assert operand == {"kind": "value", "type": "Uint", "width": 5, "value": 2}
        operand.update(change)
        with pytest.raises(ValueError, match="different classical control"):
            reassemble_distributed_program(
                reloaded, local, [replace(manifest, control=modified)], arch
            )
    if form == "left-shift":
        modified = deepcopy(record["control"])
        modified["condition"]["left"]["width"] += 1
        with pytest.raises(ValueError, match="different classical control"):
            reassemble_distributed_program(
                reloaded, local, [replace(manifest, control=modified)], arch
            )


@pytest.mark.parametrize("direction", ["left", "right"])
@pytest.mark.parametrize("form", ["register", "implicit", "literal"])
def test_persisted_remote_selectors_preserve_the_width_of_a_shift(
    tmp_path: Path, direction: str, form: str
) -> None:
    import json
    from copy import deepcopy
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys, 3)
    (register,) = mapped.cregs
    shift = expr.shift_left if direction == "left" else expr.shift_right
    width = 35 if form == "literal" else 5
    if form == "literal":
        left = 1 << 33
        target = shift(left, register, type=types.Uint(width))
        with mapped.switch(target) as case:
            with case(left):
                mapped.cx(0, 3)
            with case(case.DEFAULT):
                mapped.z(0)
    else:
        left = register.name
        operand = (
            expr.Cast(expr.lift(register), types.Uint(width), implicit=True)
            if form == "implicit"
            else register
        )
        with mapped.if_test(expr.equal(shift(operand, 2, type=types.Uint(width)), 0)):
            mapped.cx(0, 3)

    source = qasm3_text(mapped)
    assert f"uint[{width}]({left})" in source
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(source, encoding="utf-8")
    loaded = _load_qasm_circuit(str(mapped_path))
    operation = loaded.data[0].operation
    shifted = operation.target if form == "literal" else operation.condition.left
    assert shifted.type == types.Uint(width)
    assert shifted.left.type == shifted.type
    assert qasm3_text(loaded) == source

    original = split_into_qpus(mapped, arch)
    bundle = write_distributed_program(original, tmp_path / "bundle")
    (record,) = json.loads(bundle["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        original.remote_ops[0],
        params=tuple(record["params"]),
        control=record["control"],
    )
    local = {
        qpu: _load_qasm_circuit(str(bundle[f"qpu_{qpu}"]))
        for qpu in original.local_circuits
    }
    merged = reassemble_distributed_program(loaded, local, [manifest], arch)
    assert qasm3_text(merged) == source

    changed = source.replace(f"uint[{width}]", f"uint[{width - 1}]")
    mapped_path.write_text(changed, encoding="utf-8")
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            _load_qasm_circuit(str(mapped_path)), local, [manifest], arch
        )

    modified = deepcopy(record["control"])
    recorded = (
        modified["target"] if form == "literal" else modified["condition"]["left"]
    )
    assert recorded["width"] == width
    recorded["left"]["width"] += 1
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            loaded, local, [replace(manifest, control=modified)], arch
        )


@pytest.mark.parametrize(
    "form",
    [
        "left-register",
        "right-register",
        "nested-casts",
        "narrow-literals",
        "wide-literals",
        "not-register",
        "not-literal",
    ],
)
def test_persisted_remote_selectors_preserve_nested_arithmetic_widths(
    tmp_path: Path, form: str
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys, 3)
    (register,) = mapped.cregs
    width = 3 if form == "narrow-literals" else 5
    integer = types.Uint(width)
    value = expr.Value(7, integer)
    target = register.name
    if form == "nested-casts":
        target = f"uint[4]({target})"
        inner = expr.Cast(expr.lift(register), types.Uint(4), implicit=True)
        operation = expr.add(expr.Cast(inner, integer, implicit=True), 1)
    elif form in ("narrow-literals", "wide-literals"):
        target = "7"
        operation = expr.add(value, expr.Value(1, integer))
    elif form == "not-literal":
        target = "7"
        operation = expr.bit_not(value)
    else:
        operand = expr.lift(register, integer)
        if form == "not-register":
            operation = expr.bit_not(operand)
        else:
            operation = (
                expr.add(1, operand)
                if form == "right-register"
                else expr.add(operand, 1)
            )
    shift = expr.shift_left(operation, 1, type=types.Uint(6))
    with mapped.if_test(expr.equal(shift, 0)):
        mapped.cx(0, 3)

    source = qasm3_text(mapped)
    assert f"uint[{width}]({target})" in source
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(source, encoding="utf-8")
    loaded = _load_qasm_circuit(str(mapped_path))
    loaded_arithmetic = loaded.data[0].operation.condition.left.left.operand
    assert loaded_arithmetic.type == integer
    assert qasm3_text(loaded) == source

    original = split_into_qpus(mapped, arch)
    bundle = write_distributed_program(original, tmp_path / "bundle")
    (record,) = json.loads(bundle["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        original.remote_ops[0],
        params=tuple(record["params"]),
        control=record["control"],
    )
    local = {
        qpu: _load_qasm_circuit(str(bundle[f"qpu_{qpu}"]))
        for qpu in original.local_circuits
    }
    merged = reassemble_distributed_program(loaded, local, [manifest], arch)
    assert qasm3_text(merged) == source

    # At c=7 these expressions are nonzero at five bits and zero at three.
    new_width = 5 if width == 3 else 3
    changed = source.replace(f"uint[{width}]", f"uint[{new_width}]")
    mapped_path.write_text(changed, encoding="utf-8")
    altered = _load_qasm_circuit(str(mapped_path))
    assert altered.data[0].operation.condition.left.left.operand.type == types.Uint(
        new_width
    )
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(altered, local, [manifest], arch)


@pytest.mark.parametrize(
    "form",
    [
        "if-high",
        "while-high",
        "switch-index",
        "if-literal",
        "if-dynamic",
        "if-in-range",
        "switch-narrow",
        "switch-wide",
        "switch-nested-casts",
        "if-nested-cast-index",
    ],
)
def test_persisted_remote_selectors_keep_widened_index_and_switch_targets(
    tmp_path: Path, form: str
) -> None:
    import json
    from copy import deepcopy
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(
        QuantumRegister(arch.n_phys, "q"), ClassicalRegister(3, "flags")
    )
    (flags,) = mapped.cregs
    width = 40 if form in ("switch-wide", "switch-nested-casts") else 5
    value = expr.lift(flags, types.Uint(width))
    if form in ("switch-nested-casts", "if-nested-cast-index"):
        value = expr.cast(expr.lift(flags, types.Uint(4)), types.Uint(width))
    offset = 1 if form == "if-in-range" else 4
    if form == "if-literal":
        value = expr.Value(7, types.Uint(width))
    if form == "if-dynamic":
        selector = ClassicalRegister(2, "selector")
        mapped.add_register(selector)
        condition = expr.index(value, expr.lift(selector, types.Uint(4)))
    elif form in ("switch-narrow", "switch-wide", "switch-nested-casts"):
        condition = value
    else:
        condition = expr.index(value, offset)

    if form.startswith("switch"):
        with mapped.switch(condition) as case:
            with case(1):
                mapped.cx(0, 3)
    elif form == "while-high":
        with mapped.while_loop(condition):
            mapped.cx(0, 3)
            mapped.break_loop()
    else:
        with mapped.if_test(condition):
            mapped.cx(0, 3)

    source = qasm3_text(mapped)
    if form == "if-in-range":
        assert "if (flags[1])" in source
    elif form == "if-literal":
        assert "uint[5](7)[4]" in source
    elif form in ("switch-nested-casts", "if-nested-cast-index"):
        assert f"uint[{width}](uint[4](flags))" in source
    else:
        assert f"uint[{width}](flags)" in source
        if form == "if-dynamic":
            assert "[uint[4](selector)]" in source
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(source, encoding="utf-8")
    loaded = _load_qasm_circuit(str(mapped_path))
    assert qasm3_text(loaded) == source

    original = split_into_qpus(mapped, arch)
    bundle = write_distributed_program(original, tmp_path / "bundle")
    (record,) = json.loads(bundle["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        original.remote_ops[0],
        params=tuple(record["params"]),
        control=record["control"],
    )
    local = {
        qpu: _load_qasm_circuit(str(bundle[f"qpu_{qpu}"]))
        for qpu in original.local_circuits
    }
    merged = reassemble_distributed_program(loaded, local, [manifest], arch)
    assert qasm3_text(merged) == source

    changed = deepcopy(record["control"])
    if form in ("switch-narrow", "switch-wide", "switch-nested-casts"):
        changed["target"]["width"] = width - 1
    elif form == "switch-index":
        changed["target"]["index"]["value"] = 0
    elif form == "if-dynamic":
        changed["condition"]["target"]["width"] = width - 1
    else:
        changed["condition"]["index"]["value"] = 0
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            loaded, local, [replace(manifest, control=changed)], arch
        )


def test_saved_remote_selector_matches_an_integral_float_index_cast(
    tmp_path: Path,
) -> None:
    import json
    from copy import deepcopy
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    source = QuantumCircuit(arch.n_phys, 3)
    with source.if_test(expr.index(source.cregs[0], expr.cast(1.0, types.Uint(1)))):
        source.cx(0, arch.block_of_qpu(1).compute[0])
    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert record["control"]["classical_accesses"] == [1]
    remote = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    emitted = qasm3_text(source)
    direct = emitted.replace("c[uint[1](1.0)]", "c[1]")
    assert direct != emitted
    path = tmp_path / "mapped.qasm"
    for spelling in (emitted, direct):
        path.write_text(spelling, encoding="utf-8")
        mapped = _load_qasm_circuit(path)
        merged = reassemble_distributed_program(mapped, local, [remote], arch)
        assert qasm3_text(merged) == spelling

    changed = deepcopy(record["control"])
    changed["condition"]["index"]["operand"]["value"] = 1.5
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            mapped, local, [replace(remote, control=changed)], arch
        )


@pytest.mark.parametrize("selected", [0, 1])
def test_saved_remote_selector_folds_nested_constant_bit_indexes(
    tmp_path: Path, selected: int
) -> None:
    import json
    from copy import deepcopy
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]

    def circuit(*, folded: bool) -> QuantumCircuit:
        qc = QuantumCircuit(arch.n_phys, 3)
        if folded:
            predicate = expr.lift(qc.clbits[selected])
        else:
            word = expr.Value(1 + selected, types.Uint(2))
            bit = expr.index(word, 1)
            predicate = expr.index(qc.cregs[0], expr.cast(bit, types.Uint(1)))
        with qc.if_test(predicate):
            qc.cx(0, other)
        return qc

    source = circuit(folded=False)
    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert record["control"]["classical_accesses"] == [selected]
    remote = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    legacy = replace(
        remote, control=record["control"] | {"classical_accesses": [0, 1, 2]}
    )
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    for reference in (source, circuit(folded=True)):
        emitted = qasm3_text(reference)
        path.write_text(emitted, encoding="utf-8")
        mapped = _load_qasm_circuit(path)
        for claim in (remote, legacy):
            merged = reassemble_distributed_program(mapped, local, [claim], arch)
            assert qasm3_text(merged) == emitted

    for changed_index in (
        {"kind": "value", "type": "Uint", "width": 1, "value": 0},
        {"kind": "value", "type": "Uint", "width": 2, "value": 2},
        {"kind": "value", "type": "Bool", "value": True},
    ):
        changed = deepcopy(record["control"])
        changed["condition"]["index"]["operand"]["index"] = changed_index
        with pytest.raises(ValueError, match="different classical control"):
            reassemble_distributed_program(
                mapped, local, [replace(remote, control=changed)], arch
            )


@pytest.mark.parametrize("kind", ["equal", "greater", "not", "and", "or"])
def test_persisted_remote_conditions_preserve_widened_comparison_operands(
    tmp_path: Path, kind: str
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(
        QuantumRegister(arch.n_phys, "q"),
        ClassicalRegister(3, "left"),
        ClassicalRegister(2, "right"),
    )
    left, right = (expr.lift(register, types.Uint(5)) for register in mapped.cregs)
    if kind == "not":
        condition = expr.logic_not(left)
    else:
        operator = {
            "equal": expr.equal,
            "greater": expr.greater,
            "and": expr.logic_and,
            "or": expr.logic_or,
        }[kind]
        condition = operator(left, right)
    with mapped.if_test(condition):
        mapped.cx(0, 3)

    source = qasm3_text(mapped)
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(source, encoding="utf-8")
    loaded = _load_qasm_circuit(str(mapped_path))

    original = split_into_qpus(mapped, arch)
    bundle = write_distributed_program(original, tmp_path / "bundle")
    (record,) = json.loads(bundle["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        original.remote_ops[0],
        params=tuple(record["params"]),
        control=record["control"],
    )
    local = {
        qpu: _load_qasm_circuit(str(bundle[f"qpu_{qpu}"]))
        for qpu in original.local_circuits
    }
    merged = reassemble_distributed_program(loaded, local, [manifest], arch)
    assert qasm3_text(merged) == source
    assert qasm3_text(loaded) == source
    assert "uint[5](left)" in source
    if kind != "not":
        assert "uint[5](right)" in source

    changed = source.replace("uint[5](left)", "uint[5](right)")
    mapped_path.write_text(changed, encoding="utf-8")
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            _load_qasm_circuit(str(mapped_path)), local, [manifest], arch
        )


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("logic-widening", "if (bool(uint[5](flags)) && flags[0])"),
        ("logic-literal", "if (!bool(uint[5](2)))"),
        ("compare-literals", "if (uint[5](2) < 3)"),
        ("compare-widening", "if (uint[5](flags) == 2)"),
        ("compare-booleans", "if (bool(uint[5](flags)) == true)"),
        ("bit-not", "if (~bool(uint[5](flags)))"),
        ("bit-and", "if (bool(uint[5](flags)) & flags[0])"),
        ("switch-boolean", "switch_dummy = bool(uint[35](flags));"),
        ("switch-recast", "switch_dummy = uint[3](bool(uint[5](flags)));"),
    ],
)
def test_persisted_remote_predicates_preserve_unsigned_conversion_widths(
    tmp_path: Path, kind: str, expected: str
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    register = ClassicalRegister(3, "flags")
    mapped = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), register)
    bits = 35 if kind == "switch-boolean" else 5
    width = types.Uint(bits)
    widened = expr.Cast(expr.lift(register), width, implicit=True)
    converted = expr.Cast(widened, types.Bool(), implicit=True)
    condition = {
        "logic-widening": expr.logic_and(widened, register[0]),
        "logic-literal": expr.logic_not(expr.Value(2, width)),
        "compare-literals": expr.less(expr.Value(2, width), expr.Value(3, width)),
        "compare-widening": expr.equal(widened, 2),
        "compare-booleans": expr.equal(converted, True),
        "bit-not": expr.bit_not(converted),
        "bit-and": expr.bit_and(converted, register[0]),
        "switch-boolean": converted,
        "switch-recast": expr.cast(converted, types.Uint(3)),
    }[kind]
    if kind.startswith("switch"):
        with mapped.switch(condition) as case:
            with case(1):
                mapped.cx(0, 3)
    else:
        with mapped.if_test(condition):
            mapped.cx(0, 3)

    mapped_path = tmp_path / "mapped.qasm"
    source = qasm3_text(mapped)
    mapped_path.write_text(source, encoding="utf-8")
    loaded = _load_qasm_circuit(str(mapped_path))
    original = split_into_qpus(mapped, arch)
    bundle = write_distributed_program(original, tmp_path / "bundle")
    (record,) = json.loads(bundle["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        original.remote_ops[0],
        params=tuple(record["params"]),
        control=record["control"],
    )
    local = {
        qpu: _load_qasm_circuit(str(bundle[f"qpu_{qpu}"]))
        for qpu in original.local_circuits
    }
    merged = reassemble_distributed_program(loaded, local, [manifest], arch)
    assert qasm3_text(loaded) == qasm3_text(merged) == source
    assert expected in source

    changed = source.replace(f"uint[{bits}]", f"uint[{bits - 1}]")
    mapped_path.write_text(changed, encoding="utf-8")
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            _load_qasm_circuit(str(mapped_path)), local, [manifest], arch
        )


@pytest.mark.parametrize("form", ["if", "while", "nested-if"])
def test_persisted_remote_register_equality_accepts_both_operand_orders(
    tmp_path: Path, form: str
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    flags = ClassicalRegister(3, "flags")
    mapped = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), flags)
    condition = expr.equal(2, flags)
    if form == "while":
        with mapped.while_loop(condition):
            mapped.cx(0, 3)
            mapped.break_loop()
    elif form == "nested-if":
        with mapped.for_loop(range(2)):
            with mapped.if_test(condition):
                mapped.cx(0, 3)
    else:
        with mapped.if_test(condition):
            mapped.cx(0, 3)

    source = qasm3_text(mapped)
    assert "2 == flags" in source
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(source, encoding="utf-8")
    loaded = _load_qasm_circuit(str(mapped_path))
    assert "flags == 2" in qasm3_text(loaded)

    original = split_into_qpus(mapped, arch)
    bundle = write_distributed_program(original, tmp_path / "bundle")
    (record,) = json.loads(bundle["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        original.remote_ops[0],
        params=tuple(record["params"]),
        control=record["control"],
    )
    local = {
        qpu: _load_qasm_circuit(str(bundle[f"qpu_{qpu}"]))
        for qpu in original.local_circuits
    }
    merged = reassemble_distributed_program(loaded, local, [manifest], arch)
    assert qasm3_text(merged) == qasm3_text(loaded)

    mapped_path.write_text(source.replace("2 == flags", "3 == flags"), encoding="utf-8")
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            _load_qasm_circuit(str(mapped_path)), local, [manifest], arch
        )


def test_widened_condition_preserves_assignment_targets_in_its_body() -> None:
    from qiskit.circuit.classical import expr, types

    from quport.distributed import qasm3_text

    circuit = QuantumCircuit(1, 3)
    (register,) = circuit.cregs
    widened = expr.lift(register, types.Uint(5))
    high_bit = expr.index(widened, 4)
    with circuit.if_test(high_bit):
        circuit.store(expr.index(widened, 1), True)
        with circuit.switch(widened) as case:
            with case(1):
                circuit.x(0)
        circuit.store(register[0], high_bit)
        circuit.store(expr.index(register, expr.cast(high_bit, types.Uint(1))), False)

    source = qasm3_text(circuit)
    assert "if (uint[5](c)[4])" in source
    assert "  c[1] = true;" in source
    assert "  switch_dummy = uint[5](c);" in source
    assert "  c[0] = uint[5](c)[4];" in source
    assert "  c[uint[1](uint[5](c)[4])] = false;" in source


def test_qasm_exports_register_stores_around_switches_in_each_scope() -> None:
    from qiskit.circuit import Clbit
    from qiskit.circuit.classical import expr

    from quport.distributed import qasm3_text

    flags = ClassicalRegister(4, "flags")
    counts = ClassicalRegister(4, "counts")
    loose = Clbit()
    circuit = QuantumCircuit(QuantumRegister(1, "q"), flags)
    circuit.add_bits([loose])
    circuit.add_register(counts)
    circuit.store(flags, 9)
    circuit.store(loose, expr.logic_not(flags[0]))
    with circuit.switch(flags) as case:
        with case(9):
            circuit.h(0)
    circuit.store(counts, expr.add(flags, 2))
    with circuit.if_test((flags[0], True)):
        circuit.store(counts, expr.bit_not(flags))
        with circuit.switch(counts) as case:
            with case(2, 3):
                circuit.measure(0, flags[1])
        circuit.store(flags, expr.bit_and(flags, counts))
    circuit.store(flags, expr.bit_xor(counts, 3))

    source = qasm3_text(circuit)
    assert "bit[4] flags;\nbit _bit4;\nbit[4] counts;\nint switch_dummy;" in source
    assert [line for line in source.splitlines() if " = " in line] == [
        "flags = 9;",
        "_bit4 = !flags[0];",
        "switch_dummy = flags;",
        "counts = flags + 2;",
        "  counts = ~flags;",
        "  switch_dummy_0 = counts;",
        "      flags[1] = measure q[0];",
        "  flags = flags & counts;",
        "flags = counts ^ 3;",
    ]


@pytest.mark.parametrize("write_bit", [0, 1])
@pytest.mark.parametrize("nested", [False, True])
def test_saved_local_box_preserves_reads_and_writes_before_remote_feedforward(
    tmp_path: Path, write_bit: int, nested: bool
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    source = QuantumCircuit(arch.n_phys, 2)
    source.x(2)
    source.measure(2, 0)
    with source.box(duration=8, unit="ns"):
        with source.if_test((source.clbits[0], True)):
            source.x(0)
        if nested:
            with source.box(duration=3, unit="ns"):
                source.measure(0, write_bit)
        else:
            source.measure(0, write_bit)
    with source.if_test((source.clbits[write_bit], True)):
        source.cx(0, 2)

    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(source), encoding="utf-8")
    mapped = _load_qasm_circuit(mapped_path)
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    restored = reassemble_distributed_program(mapped, local, [manifest], arch)
    assert qasm3_text(restored) == qasm3_text(mapped)

    path = files["qpu_0"]
    exported = path.read_text(encoding="utf-8")
    write_statement = f"c[{write_bit}] = measure q[0];\n"
    measurement = ("    " if nested else "  ") + write_statement
    assert measurement in exported
    substituted_read = f"if (c[{write_bit}]) {{ x q[0]; }}\n"
    edits = [
        exported.replace(write_statement, substituted_read),
    ]
    if nested:
        (header,) = [
            line
            for line in exported.splitlines(keepends=True)
            if line.startswith("  box[")
        ]
        inner = f"{header}{measurement}  }}\n"
        assert inner in exported
        edits.append(exported.replace(inner, f"  {write_statement}"))
    elif write_bit == 0:
        read = "  if (c[0]) {"
        assert read in exported
        edits.append(
            exported.replace(measurement, "").replace(read, measurement + read)
        )
    for edited in edits:
        path.write_text(edited, encoding="utf-8")
        with pytest.raises(
            ValueError, match="routed local box has different classical accesses"
        ):
            reassemble_distributed_program(
                mapped, {**local, 0: _load_qasm_circuit(path)}, [manifest], arch
            )


@pytest.mark.parametrize("boxed", [False, True])
def test_saved_local_conditional_keeps_measurement_in_its_branch(
    tmp_path: Path, boxed: bool
) -> None:
    import json
    from contextlib import nullcontext
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    source = QuantumCircuit(arch.n_phys, 2)
    source.x(2)
    source.measure(2, 0)
    with source.box(duration=8, unit="ns") if boxed else nullcontext():
        with source.if_test((source.clbits[0], True)):
            source.x(0)
            source.measure(0, 1)
    with source.if_test((source.clbits[1], True)):
        source.cx(0, 2)

    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(source), encoding="utf-8")
    mapped = _load_qasm_circuit(mapped_path)
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    restored = reassemble_distributed_program(mapped, local, [manifest], arch)
    assert qasm3_text(restored) == qasm3_text(mapped)

    path = files["qpu_0"]
    exported = path.read_text(encoding="utf-8")
    indent = "  " if boxed else ""
    measurement = f"{indent}  c[1] = measure q[0];\n"
    true_tail = f"{measurement}{indent}}}\n"
    assert true_tail in exported
    edits = (
        exported.replace(measurement, f"{indent}  if (c[1]) {{ x q[0]; }}\n"),
        exported.replace(true_tail, f"{indent}}} else {{\n{measurement}{indent}}}\n"),
    )
    scope = "box" if boxed else "if_else"
    for edited in edits:
        path.write_text(edited, encoding="utf-8")
        with pytest.raises(
            ValueError, match=f"routed local {scope} has different classical accesses"
        ):
            reassemble_distributed_program(
                mapped, {**local, 0: _load_qasm_circuit(path)}, [manifest], arch
            )


@pytest.mark.parametrize("producer", [1, 2])
def test_saved_local_conditional_keeps_its_guard_before_feedforward(
    tmp_path: Path, producer: int
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    source = QuantumCircuit(arch.n_phys, 2)
    source.x(2)
    if producer != 2:
        source.x(producer)
    source.measure(producer, 0)
    with source.if_test((source.clbits[0], True)):
        source.x(0)
    source.measure(0, 1)
    with source.if_test((source.clbits[1], True)):
        source.cx(0, 2)

    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(source), encoding="utf-8")
    mapped = _load_qasm_circuit(mapped_path)
    path = files["qpu_0"]
    other = _load_qasm_circuit(files["qpu_1"])
    exported = path.read_text(encoding="utf-8")
    guard = "if (c[0])"
    assert guard in exported

    for equivalent in (guard, "if (c[0] == true)"):
        path.write_text(exported.replace(guard, equivalent), encoding="utf-8")
        restored = reassemble_distributed_program(
            mapped, {0: _load_qasm_circuit(path), 1: other}, [manifest], arch
        )
        assert [
            event
            for event in _instruction_trace(restored)
            if event[0] in ("measure", "if_else")
        ] == [
            ("measure", [producer], [0]),
            ("if_else", [0], [0]),
            ("measure", [0], [1]),
            ("if_else", [0, 2], [1]),
        ]

    # Inverting only the local guard prevents the write into c[1] from
    # reporting one, so the remote controlled operation no longer executes.
    path.write_text(exported.replace(guard, "if (!c[0])"), encoding="utf-8")
    with pytest.raises(
        ValueError, match="routed local if_else.*different classical guard"
    ):
        reassemble_distributed_program(
            mapped, {0: _load_qasm_circuit(path), 1: other}, [manifest], arch
        )


def test_reassembly_keeps_local_guard_after_earlier_unproved_unrolling() -> None:
    from qiskit.circuit import ForLoopOp, IfElseOp

    from quport.distributed import reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )

    def iteration(circuit: QuantumCircuit) -> None:
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.x(0)
        with circuit.box(duration=8, unit="ns"):
            with circuit.if_test((circuit.clbits[1], True)):
                circuit.z(0)

    source = QuantumCircuit(arch.n_phys, 2)
    source.x(2)
    source.measure(2, 0)
    with source.for_loop(range(2)):
        iteration(source)
    with source.if_test((source.clbits[0], False)):
        source.x(0)
    source.cx(0, 2)

    program = split_into_qpus(source, arch)
    local = program.local_circuits[0]
    expanded = local.copy_empty_like()
    for item in local.data:
        if isinstance(item.operation, ForLoopOp):
            for _ in item.operation.params[0]:
                iteration(expanded)
        else:
            expanded.append(item)

    restored = reassemble_distributed_program(
        source, {**program.local_circuits, 0: expanded}, program.remote_ops, arch
    )
    assert [
        item.operation.condition
        for item in restored.data
        if isinstance(item.operation, IfElseOp)
    ] == [(restored.clbits[0], True)] * 2 + [(restored.clbits[0], False)]


def test_reassembly_keeps_local_guard_after_an_earlier_noop_is_removed() -> None:
    from qiskit.circuit import IfElseOp

    from quport.distributed import reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    source = QuantumCircuit(arch.n_phys, 1)
    source.x(2)
    source.measure(2, 0)
    with source.if_test((source.clbits[0], True)):
        source.x(0)
        source.x(0)
    with source.if_test((source.clbits[0], False)):
        source.x(0)
    source.cx(0, 2)

    program = split_into_qpus(source, arch)
    local = program.local_circuits[0]
    first = next(
        index
        for index, item in enumerate(local.data)
        if isinstance(item.operation, IfElseOp)
    )
    del local.data[first]
    restored = reassemble_distributed_program(
        source, program.local_circuits, program.remote_ops, arch
    )
    (condition,) = (
        item.operation.condition
        for item in restored.data
        if isinstance(item.operation, IfElseOp)
    )
    assert condition == (restored.clbits[0], False)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("boxed", [False, True])
def test_saved_local_switch_keeps_measurement_in_its_case(
    tmp_path: Path, boxed: bool, grouped: bool
) -> None:
    import json
    from contextlib import nullcontext
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    key = ClassicalRegister(2, "key")
    reported = ClassicalRegister(1, "reported")
    source = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), key, reported)
    source.x(2)
    source.measure(2, key[0])
    with source.box(duration=8, unit="ns") if boxed else nullcontext():
        with source.switch(key if grouped else key[0]) as case:
            with case(*((1, 3) if grouped else (1,))):
                source.x(0)
                source.measure(0, reported[0])
            with case(*((0, case.DEFAULT) if grouped else (case.DEFAULT,))):
                source.x(0)
    with source.if_test((reported[0], True)):
        source.cx(0, 2)

    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(source), encoding="utf-8")
    mapped = _load_qasm_circuit(mapped_path)
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    restored = reassemble_distributed_program(mapped, local, [manifest], arch)
    assert qasm3_text(restored) == qasm3_text(mapped)

    path = files["qpu_0"]
    exported = path.read_text(encoding="utf-8")
    indent = "    " if boxed else "  "
    measurement = f"{indent}  reported[0] = measure q[0];\n"
    default = f"{indent}default {{\n"
    assert measurement in exported and default in exported

    if grouped:
        body = f"{indent}  x q[0];\n{measurement}{indent}}}\n"
        grouped_case = f"{indent}case 1, 3 {{\n{body}"
        assert grouped_case in exported
        path.write_text(
            exported.replace(
                grouped_case,
                "".join(f"{indent}case {label} {{\n{body}" for label in (3, 1)),
            ),
            encoding="utf-8",
        )
        reassemble_distributed_program(
            mapped, {**local, 0: _load_qasm_circuit(path)}, [manifest], arch
        )

    edits = (
        exported.replace(measurement, f"{indent}  if (reported[0]) {{ x q[0]; }}\n"),
        exported.replace(measurement, "").replace(default, default + measurement),
    )
    scope = "box" if boxed else "switch_case"
    for edited in edits:
        path.write_text(edited, encoding="utf-8")
        with pytest.raises(
            ValueError, match=f"routed local {scope} has different classical accesses"
        ):
            reassemble_distributed_program(
                mapped, {**local, 0: _load_qasm_circuit(path)}, [manifest], arch
            )


@pytest.mark.parametrize("boxed", [False, True])
def test_saved_local_switch_compares_store_effects_by_label(
    tmp_path: Path, boxed: bool
) -> None:
    import json
    from contextlib import nullcontext
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    key = ClassicalRegister(2, "key")
    reported = ClassicalRegister(1, "reported")
    source = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), key, reported)
    source.x(2)
    source.measure(2, key[0])
    with source.box(duration=8, unit="ns") if boxed else nullcontext():
        with source.switch(key) as case:
            with case(1, 3):
                source.x(0)
                source.store(reported[0], True)
            with case(case.DEFAULT):
                source.z(0)
                source.store(reported[0], False)
    with source.if_test((reported[0], True)):
        source.cx(0, 2)

    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(source), encoding="utf-8")
    mapped = _load_qasm_circuit(mapped_path)
    path = files["qpu_0"]
    other = _load_qasm_circuit(files["qpu_1"])
    exported = path.read_text(encoding="utf-8")
    indent = "    " if boxed else "  "
    arm = (
        f"{indent}case 1, 3 {{\n{indent}  x q[0];\n"
        f"{indent}  reported[0] = true;\n{indent}}}\n"
    )
    assert arm in exported
    split = "".join(arm.replace("1, 3", str(label)) for label in (3, 1))

    for edited in (
        exported,
        exported.replace(arm, split),
        exported.replace("1, 3", "3, 1"),
    ):
        path.write_text(edited, encoding="utf-8")
        restored = reassemble_distributed_program(
            mapped, {0: _load_qasm_circuit(path), 1: other}, [manifest], arch
        )
        assert _instruction_trace(restored) == _instruction_trace(mapped)

    selected = arm.replace("1, 3", "1")
    altered = split.replace(selected, selected.replace("true;", "false;"))
    path.write_text(exported.replace(arm, altered), encoding="utf-8")
    with pytest.raises(
        ValueError, match="changed the classical effects.*classical store"
    ):
        reassemble_distributed_program(
            mapped, {0: _load_qasm_circuit(path), 1: other}, [manifest], arch
        )


@pytest.mark.parametrize("boxed", [False, True])
def test_saved_local_while_preserves_writes_and_the_guard(
    tmp_path: Path, boxed: bool
) -> None:
    import json
    from contextlib import nullcontext
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    source = QuantumCircuit(arch.n_phys, 2)
    source.x(2)
    source.measure(2, 0)
    with source.box(duration=8, unit="ns") if boxed else nullcontext():
        with source.while_loop((source.clbits[0], True)):
            source.x(0)
            source.measure(0, 1)
            source.measure(1, 0)
    with source.if_test((source.clbits[1], True)):
        source.cx(0, 2)

    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(source), encoding="utf-8")
    mapped = _load_qasm_circuit(mapped_path)
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    restored = reassemble_distributed_program(mapped, local, [manifest], arch)
    assert qasm3_text(restored) == qasm3_text(mapped)

    path = files["qpu_0"]
    exported = path.read_text(encoding="utf-8")
    measurement = "c[1] = measure q[0];"
    guard = "while (c[0])"
    assert measurement in exported and guard in exported
    edits = (
        exported.replace(measurement, "if (c[1]) { x q[0]; }"),
        exported.replace(guard, "while (!c[0])"),
    )
    scope = "box" if boxed else "while_loop"
    for edited in edits:
        path.write_text(edited, encoding="utf-8")
        with pytest.raises(
            ValueError, match=f"routed local {scope} has different classical accesses"
        ):
            reassemble_distributed_program(
                mapped, {**local, 0: _load_qasm_circuit(path)}, [manifest], arch
            )


def test_saved_local_for_keeps_its_nested_conditional_write(tmp_path: Path) -> None:
    import json
    import re
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    source = QuantumCircuit(arch.n_phys, 2)
    source.x(2)
    source.measure(2, 0)
    with source.for_loop(range(1, 4, 2)) as index:
        with source.if_test((source.clbits[0], True)):
            source.reset(0)
            source.rx(np.pi * index, 0)
            source.measure(0, 1)
    with source.if_test((source.clbits[1], True)):
        source.cx(0, 2)

    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(source), encoding="utf-8")
    mapped = _load_qasm_circuit(mapped_path)
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    restored = reassemble_distributed_program(mapped, local, [manifest], arch)
    assert re.sub(r"\b_loop_i_\d+\b", "iteration", qasm3_text(restored)) == re.sub(
        r"\b_loop_i_\d+\b", "iteration", qasm3_text(mapped)
    )

    # Genuine unrolling still preserves the two conditional writes before the
    # remote read, even though there is no retained for-loop event to compare.
    expanded = local[0].copy_empty_like()
    for item in local[0].data:
        if item.operation.name != "for_loop":
            expanded.append(item)
            continue
        for value in item.operation.params[0]:
            with expanded.if_test((expanded.clbits[0], True)):
                expanded.reset(0)
                expanded.rx(np.pi * value, 0)
                expanded.measure(0, 1)
    unrolled = reassemble_distributed_program(
        mapped, {**local, 0: expanded}, [manifest], arch
    )
    conditional = [item for item in unrolled.data if item.operation.name == "if_else"]
    assert [
        [child.operation.name for child in item.operation.blocks[0].data]
        for item in conditional
    ] == [
        ["reset", "rx", "measure"],
        ["reset", "rx", "measure"],
        ["cx"],
    ]

    path = files["qpu_0"]
    exported = path.read_text(encoding="utf-8")
    measurement = "c[1] = measure q[0];"
    index_set = "[1:2:3]"
    assert measurement in exported and index_set in exported
    path.write_text(exported.replace(index_set, "{1, 3}"), encoding="utf-8")
    reassemble_distributed_program(
        mapped, {**local, 0: _load_qasm_circuit(path)}, [manifest], arch
    )

    edits = (
        exported.replace(measurement, "if (c[1]) { x q[0]; }"),
        exported.replace(index_set, "[0:2:2]"),
    )
    for edited in edits:
        path.write_text(edited, encoding="utf-8")
        with pytest.raises(
            ValueError, match="routed local for_loop has different classical accesses"
        ):
            reassemble_distributed_program(
                mapped, {**local, 0: _load_qasm_circuit(path)}, [manifest], arch
            )


@pytest.mark.parametrize("reads_in_loop", [False, True])
def test_saved_flat_for_keeps_executed_indices(
    tmp_path: Path, reads_in_loop: bool
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    source = QuantumCircuit(arch.n_phys, 2)
    source.x(1)
    source.x(2)
    source.measure(2, 0)
    with source.for_loop(range(1, 4, 2)) as index:
        source.reset(0)
        source.rx(pi * index, 0)
        source.measure(0, 1)
        if reads_in_loop:
            with source.if_test((source.clbits[0], True)):
                source.z(0)
    with source.if_test((source.clbits[1], True)):
        source.cx(1, 2)

    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(source), encoding="utf-8")
    mapped = _load_qasm_circuit(mapped_path)
    qpu1 = _load_qasm_circuit(files["qpu_1"])
    path = files["qpu_0"]
    exported = path.read_text(encoding="utf-8")
    original = "[1:2:3]"
    assert original in exported

    for index_set in (original, "{1, 3}"):
        path.write_text(exported.replace(original, index_set), encoding="utf-8")
        local = {0: _load_qasm_circuit(path), 1: qpu1}
        restored = reassemble_distributed_program(mapped, local, [manifest], arch)
        (loop,) = (
            item.operation
            for item in restored.data
            if item.operation.name == "for_loop"
        )
        assert tuple(loop.params[0]) == (1, 3)

    # The altered loop still writes twice but uses even RX multipliers, so it
    # would report zero instead of one and skip the remote conditional gate.
    path.write_text(exported.replace(original, "[0:2:2]"), encoding="utf-8")
    with pytest.raises(
        ValueError, match="retained local for loop.*iteration index set"
    ):
        reassemble_distributed_program(
            mapped, {0: _load_qasm_circuit(path), 1: qpu1}, [manifest], arch
        )


def test_saved_unrolled_conditional_measurements_keep_separate_access_runs(
    tmp_path: Path,
) -> None:
    import json
    from dataclasses import replace

    from qiskit.transpiler.passes import UnrollForLoops

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    source = QuantumCircuit(arch.n_phys, 2)
    source.x(1)
    source.x(2)
    source.measure(2, 0)
    with source.for_loop(range(2)):
        with source.if_test((source.clbits[0], True)) as otherwise:
            source.x(0)
            source.measure(0, 1)
        with otherwise:
            source.z(0)
    # The remote gate shares no qubit with the local measurements into bit 1.
    with source.if_test((source.clbits[1], True)):
        source.cx(1, 2)
    source.measure(0, 1)

    program = split_into_qpus(source, arch)
    live_ops = program.remote_ops
    unrolled = {
        **program.local_circuits,
        0: UnrollForLoops()(program.local_circuits[0]),
    }
    live = reassemble_distributed_program(source, unrolled, live_ops, arch)
    files = write_distributed_program(
        replace(program, local_circuits=unrolled), tmp_path / "bundle"
    )
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        live_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(source), encoding="utf-8")
    mapped = _load_qasm_circuit(mapped_path)
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    restored = reassemble_distributed_program(mapped, local, [manifest], arch)
    assert qasm3_text(restored) == qasm3_text(live)
    assert _instruction_trace(restored)[-4:] == [
        ("if_else", [0], [0, 1]),
        ("if_else", [0], [0, 1]),
        ("if_else", [1, 2], [1]),
        ("measure", [0], [1]),
    ]

    path = files["qpu_0"]
    exported = path.read_text(encoding="utf-8")
    measurement = "c[1] = measure q[0];"
    assert exported.count(measurement) == 3
    path.write_text(
        exported.replace(measurement, "if (c[1]) { x q[0]; }", 1), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unrolled local for loop.*scoped classical"):
        reassemble_distributed_program(
            mapped, {**local, 0: _load_qasm_circuit(path)}, [manifest], arch
        )


def test_reassembly_orders_remote_operations_by_their_classical_bits() -> None:
    """A conditioned remote gate must sit between the accesses around it.

    The measurement on QPU 0 that follows the remote gate shares no qubit with
    its marker, so only the classical bit holds it back.
    """
    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    creg = ClassicalRegister(1, "c")
    mapped = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), creg)
    mapped.h(3)
    mapped.measure(3, 0)
    with mapped.if_test((creg, 1)):
        mapped.cx(0, 4)
    mapped.measure(1, 0)

    program = split_into_qpus(mapped, arch)
    assert len(program.remote_ops) == 1
    assert program.remote_ops[0].clbits == (0,)

    merged = reassemble_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch, restore_layout=False
    )

    assert _instruction_trace(merged) == _instruction_trace(mapped)


def test_routed_reassembly_keeps_classical_feedforward_in_order() -> None:
    """The order survives local routing, which reorders each program freely."""
    from quport.compiler import compile_distributed
    from quport.distributed import reassemble_distributed_program

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        inter_topology="switch",
        optimization_level=0,
    )
    creg = ClassicalRegister(1, "c")
    circuit = QuantumCircuit(QuantumRegister(6, "q"), creg)
    # Two tight clusters, which the cluster strategy puts on different QPUs,
    # and one gate between them so there is a remote operation to route around.
    for a, b, c in ((0, 1, 2), (3, 4, 5)):
        circuit.h(a)
        circuit.cx(a, b)
        circuit.cx(b, c)
        circuit.cx(a, c)
    circuit.cx(2, 5)
    circuit.measure(3, 0)
    with circuit.if_test((creg, 1)):
        circuit.x(1)
    circuit.measure(1, 0)

    result = compile_distributed(circuit, cfg, strategy="cluster", seed=0)
    arch = MultiQPUArchitecture(cfg)
    physical = result.physical_circuit
    readers = [
        arch.qpu_of_phys(physical.find_bit(instruction.qubits[0]).index)
        for instruction in physical.data
        if instruction.clbits
    ]
    assert readers[0] != readers[1], "the fixture must feed forward across QPUs"
    assert result.routed_remote_ops, "the fixture must produce remote operations"
    merged = reassemble_distributed_program(
        result.physical_circuit,
        result.local_routed,
        result.routed_remote_ops,
        arch,
        restore_layout=False,
    )

    def classical(trace: list[tuple[str, list[int], list[int]]]) -> list[str]:
        return [name for name, _qubits, clbits in trace if clbits]

    expected = classical(_instruction_trace(result.physical_circuit))
    assert expected == ["measure", "if_else", "measure"]
    assert classical(_instruction_trace(merged)) == expected


def test_local_control_flow_routing_keeps_the_full_layout_and_phase() -> None:
    from quport.distributed import (
        _route_local_program,
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
    )

    arch = _wide_gate_arch(2, 2)
    condition = ClassicalRegister(1, "condition")
    mapped = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), condition)
    mapped.global_phase = 0.5
    with mapped.if_test((condition, 1)):
        mapped.x(0)
    with mapped.if_test((condition, 0)):
        mapped.x(3)
    mapped.cx(0, 3)

    program = split_into_qpus(mapped, arch)
    local_routed = {}
    for qpu, local in program.local_circuits.items():
        block = arch.block_of_qpu(qpu)
        local_routed[qpu] = _route_local_program(
            local,
            arch.build_intra_coupling_map(qpu),
            block.compute + block.comm,
            basis_gates=["cx", "rz", "sx", "x"],
            optimization_level=0,
            layout_method="trivial",
            routing_method="sabre",
            seed_transpiler=0,
        )
        assert local_routed[qpu].layout.final_index_layout() == list(range(arch.n_phys))

    routed_ops = remap_remote_ops_to_routed(program.remote_ops, local_routed)
    merged = reassemble_distributed_program(mapped, local_routed, routed_ops, arch)

    assert merged.global_phase == pytest.approx(mapped.global_phase)
    assert _instruction_trace(merged) == _instruction_trace(mapped)


def test_marker_indices_count_barriers_nested_in_control_flow() -> None:
    """The emitted program inlines an ``if`` body, barriers and all.

    A consumer counting barrier statements in the OpenQASM file must land on
    the marker; skipping the nested barrier pointed it one statement early, at
    a barrier on another qubit.
    """
    from qiskit import qasm3

    from quport.distributed import remap_remote_ops_to_routed

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.h(1)
    mapped.measure(1, 0)
    with mapped.if_test((mapped.clbits[0], 1)):
        mapped.x(1)
        mapped.barrier(1)
    mapped.cx(0, 3)

    program = split_into_qpus(mapped, arch)
    marker = program.remote_ops[0].qpu0_marker
    statements = [
        line.strip()
        for line in qasm3.dumps(program.local_circuits[0]).splitlines()
        if line.strip().startswith("barrier")
    ]

    assert marker == 1
    assert statements[marker] == "barrier q[0];"
    remapped = remap_remote_ops_to_routed(program.remote_ops, program.local_circuits)
    assert remapped[0].qpu0_marker == marker


def test_unlabelled_markers_count_preceding_control_flow_barriers() -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    condition = ClassicalRegister(1, "condition")
    mapped = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), condition)
    mapped.measure(0, 0)
    with mapped.if_test((condition, 0)):
        mapped.x(0)
        mapped.barrier(0)
    mapped.cx(0, 3)
    program = split_into_qpus(mapped, arch)
    reloaded = {
        qpu: qasm3.loads(qasm3.dumps(circuit))
        for qpu, circuit in program.local_circuits.items()
    }

    merged = reassemble_distributed_program(mapped, reloaded, program.remote_ops, arch)

    assert _instruction_trace(merged) == _instruction_trace(mapped)


@pytest.mark.parametrize("register_name", ["c", "measure"])
def test_reassembly_rebinds_classical_bits_from_openqasm(register_name: str) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Clbit

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    c = ClassicalRegister(2, register_name)
    control, measured = Clbit(), Clbit()
    mapped = QuantumCircuit(QuantumRegister(arch.n_phys, "q"))
    # The exporter declares loose bits ahead of register members, so directly
    # matching the reloaded bits by their overall positions would be wrong.
    mapped.add_bits([c[0], control, c[1], measured])
    mapped.add_register(c)
    mapped.measure(0, control)
    mapped.measure(0, c[0])
    with mapped.if_test((control, 1)):
        mapped.x(3)
        mapped.measure(3, measured)
    with mapped.if_test((c, 0)):
        mapped.x(3)
    mapped.cx(0, 3)
    mapped.measure(3, measured)
    program = split_into_qpus(mapped, arch)
    reloaded = {
        qpu: qasm3.loads(qasm3.dumps(circuit))
        for qpu, circuit in program.local_circuits.items()
    }

    merged = reassemble_distributed_program(mapped, reloaded, program.remote_ops, arch)

    assert merged.cregs == mapped.cregs
    assert _instruction_trace(merged) == _instruction_trace(mapped)
    assert qasm3.dumps(merged) == qasm3.dumps(mapped)


@pytest.mark.parametrize("outer", ["if_test", "while_loop"])
@pytest.mark.parametrize("reload", [False, True])
def test_reassembly_keeps_actual_classical_accesses_in_control_flow(
    outer: str, reload: bool
) -> None:
    from qiskit.circuit import BreakLoopOp, ControlFlowOp, Measure

    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    mapped = QuantumCircuit(arch.n_phys, 3)
    mapped.measure(2, 0)
    mapped.x(2)
    mapped.measure(2, 2)
    body = QuantumCircuit(1, 3)
    with body.if_test((body.clbits[0], 1)):
        body.x(0)
    if outer == "while_loop":
        body.append(BreakLoopOp(1, 3), body.qubits, body.clbits)
    # The inner condition reads outer bit 2 through the body's first slot.
    # The middle slot is idle, including when passed to the loop exit.
    getattr(mapped, outer)((mapped.clbits[1], 0), body, [0], [2, 0, 1])
    mapped.cx(0, 2)
    mapped.measure(2, 0)
    mapped.measure(2, 2)

    program = split_into_qpus(mapped, arch)
    circuits = program.local_circuits
    if reload:
        pytest.importorskip("qiskit_qasm3_import")
        from qiskit import qasm3

        circuits = {
            qpu: qasm3.loads(qasm3_text(circuit)) for qpu, circuit in circuits.items()
        }
        block = next(
            item
            for item in circuits[0].data
            if isinstance(item.operation, ControlFlowOp)
        )
        assert circuits[0].clbits[0] not in block.clbits

    merged = reassemble_distributed_program(mapped, circuits, program.remote_ops, arch)
    condition = next(
        i
        for i, item in enumerate(merged.data)
        if isinstance(item.operation, ControlFlowOp)
    )
    first, last = [
        i
        for i, item in enumerate(merged.data)
        if isinstance(item.operation, Measure) and item.clbits == (merged.clbits[2],)
    ]
    assert first < condition < last


def test_qasm_bundle_keeps_an_operandless_barrier_inside_its_qpu_scope(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Barrier

    from quport.distributed import (
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    mapped = QuantumCircuit(arch.n_phys, 1)
    body = QuantumCircuit(1, 1)
    body.x(0)
    body.append(Barrier(0, label="within_scope"), [])
    mapped.if_test((mapped.clbits[0], 0), body, [0], [0])
    mapped.cx(0, 2)
    program = split_into_qpus(mapped, arch)

    assert program.remote_ops[0].qpu0_marker == 1
    paths = write_distributed_program(program, tmp_path)
    original = program.local_circuits[0].data[0].operation.blocks[0].data[1]
    assert original.operation.label == "within_scope" and not original.qubits
    reloaded = {
        qpu: qasm3.loads(paths[f"qpu_{qpu}"].read_text(encoding="utf-8"))
        for qpu in program.local_circuits
    }

    merged = reassemble_distributed_program(mapped, reloaded, program.remote_ops, arch)
    assert _instruction_trace(merged) == _instruction_trace(mapped)
    restored_body = merged.data[0].operation.blocks[0]
    assert restored_body.data[1].qubits == tuple(restored_body.qubits)


def test_qasm_bundle_refuses_to_widen_a_barrier_in_a_qubitless_block(
    tmp_path: Path,
) -> None:
    from qiskit import qasm3
    from qiskit.circuit import Barrier

    from quport.distributed import qasm3_text, write_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.append(Barrier(0), [])
    assert qasm3_text(mapped) == qasm3.dumps(mapped)
    with mapped.if_test((mapped.clbits[0], 0)):
        mapped.append(Barrier(0), [])

    output = tmp_path / "bundle"
    with pytest.raises(ValueError, match="control-flow block with no qubits"):
        write_distributed_program(split_into_qpus(mapped, arch), output)
    assert not output.exists()


@pytest.mark.parametrize("nesting", ["plain", "if", "loop"])
def test_qasm_bundle_preserves_idle_formal_wires_of_atomic_boxes(
    tmp_path: Path, nesting: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import BoxOp, BreakLoopOp, Delay, ForLoopOp

    from quport.distributed import (
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys, 1)
    body = QuantumCircuit(2, 1)
    if nesting == "if":
        arm = QuantumCircuit(2, 1)
        arm.x(1)
        body.if_test((body.clbits[0], 0), arm, body.qubits, body.clbits)
    elif nesting == "loop":
        arm = QuantumCircuit(2, 1)
        arm.x(1)
        arm.append(BreakLoopOp(2, 1), arm.qubits, arm.clbits)
        body.append(ForLoopOp(range(2), None, arm), body.qubits, body.clbits)
    else:
        body.x(1)
    mapped.append(BoxOp(body, duration=40, unit="dt", label="atomic"), [1, 0], [0])
    mapped.h(1)
    mapped.cx(0, arch.block_of_qpu(1).compute[0])
    program = split_into_qpus(mapped, arch)

    paths = write_distributed_program(program, tmp_path)
    source_box = program.local_circuits[0].data[0].operation
    assert source_box.label == "atomic"
    assert len(source_box.blocks[0].data) == 1
    assert program.remote_ops[0].qpu0_marker == 0
    reloaded = {
        qpu: qasm3.loads(paths[f"qpu_{qpu}"].read_text(encoding="utf-8"))
        for qpu in program.local_circuits
    }

    merged = reassemble_distributed_program(mapped, reloaded, program.remote_ops, arch)
    box = merged.data[0]
    assert isinstance(box.operation, BoxOp)
    assert set(box.qubits) == {merged.qubits[0], merged.qubits[1]}
    assert box.operation.duration == 40 and box.operation.unit == "dt"
    restored_body = box.operation.blocks[0]
    active = restored_body.data[0]
    if nesting != "plain":
        arm = active.operation.blocks[0]
        active_wire = active.qubits[arm.find_bit(arm.data[0].qubits[0]).index]
        delay = arm.data[-1]
        padded_wire = active.qubits[arm.find_bit(delay.qubits[0]).index]
    else:
        active_wire = active.qubits[0]
        delay = restored_body.data[-1]
        padded_wire = delay.qubits[0]
    assert isinstance(delay.operation, Delay) and delay.operation.duration == 0
    assert box.qubits[restored_body.find_bit(padded_wire).index] == merged.qubits[1]
    assert box.qubits[restored_body.find_bit(active_wire).index] == merged.qubits[0]
    assert _instruction_trace(merged)[1:] == _instruction_trace(mapped)[1:]


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    ("duration", "unit", "expected"),
    [
        (None, "dt", None),
        (40, "ns", (40, "ns")),
        (250, "ps", (0.25, "ns")),
        (2**53 + 1, "dt", (2**53 + 1, "dt")),
    ],
)
def test_remote_box_bundle_checks_timing(
    tmp_path: Path,
    nested: bool,
    duration: int | None,
    unit: str,
    expected: tuple[int | float, str] | None,
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import BoxOp, ForLoopOp
    from qiskit.circuit.classical import expr

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)

    def source(duration: int | None, unit: str) -> QuantumCircuit:
        circuit = QuantumCircuit(arch.n_phys)
        body = QuantumCircuit(2)
        body.h(0)
        body.delay(250, 1, unit="ps")
        box = BoxOp(body, duration=duration, unit=unit)
        operation = box
        if nested:
            loop_body = QuantumCircuit(2)
            loop_body.append(box, [0, 1])
            operation = ForLoopOp(range(2), None, loop_body)
        circuit.append(operation, [0, arch.block_of_qpu(1).compute[0]])
        return circuit

    mapped = source(duration, unit)
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path)
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    control = record["control"]
    box_control = control["nested"][0]["control"] if nested else control
    assert box_control["box_duration"] == (
        None if expected is None else {"value": expected[0], "unit": expected[1]}
    )
    manifest = replace(program.remote_ops[0], params=record["params"], control=control)
    local = {
        qpu: qasm3.loads(files[f"qpu_{qpu}"].read_text(encoding="utf-8"))
        for qpu in program.local_circuits
    }
    source_path = tmp_path / "mapped.qasm"
    source_path.write_text(qasm3_text(mapped), encoding="utf-8")
    reloaded = _load_qasm_circuit(str(source_path))
    for original in (mapped, reloaded):
        merged = reassemble_distributed_program(original, local, [manifest], arch)
        box = merged.data[0].operation
        if nested:
            box = box.blocks[0].data[0].operation
        if original is reloaded:
            timing = (box.duration, box.unit)
            if isinstance(box.duration, expr.Value):
                timing = (box.duration.value.value(), box.duration.value.unit())
            assert timing == (expected or (None, "dt"))
            delay = next(
                item.operation
                for item in box.blocks[0].data
                if item.operation.name == "delay"
            )
            assert (delay.duration, delay.unit) == (0.25, "ns")

    for changed in (source(80, unit), source(duration or 40, "us")):
        with pytest.raises(ValueError, match="different .*box duration"):
            reassemble_distributed_program(changed, local, [manifest], arch)

    # Earlier manifests did not record a box duration.
    del box_control["box_duration"]
    reassemble_distributed_program(reloaded, local, [manifest], arch)


def test_qasm_import_keeps_large_integral_tick_durations(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit

    path = tmp_path / "ticks.qasm"
    path.write_text(
        "OPENQASM 3.0;\n"
        "qubit q;\n"
        "delay [ 9_007_199_254_740_993 dt ] q;\n"
        "box [\n ( /* ticks */ 9007199254740995dt )\n ] { delay[1dt] q; }\n"
        "box[1.5dt] { delay[1dt] q; }\n",
        encoding="utf-8",
    )

    circuit = _load_qasm_circuit(str(path))

    assert [
        (item.operation.duration, item.operation.unit) for item in circuit.data
    ] == [
        (2**53 + 1, "dt"),
        (2**53 + 3, "dt"),
        (1.5, "dt"),
    ]


@pytest.mark.parametrize(
    ("magnitude", "compound"),
    [(1.0, False), (float.fromhex("0x0.0000000000001p-1022"), False), (1.0, True)],
    ids=["one-picosecond", "subnormal", "compound-leaf"],
)
def test_bundle_preserves_inexact_picosecond_conversions(
    tmp_path: Path, magnitude: float, compound: bool
) -> None:
    import json
    from dataclasses import replace
    from fractions import Fraction

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import BoxOp, Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.cli import _load_qasm_circuit
    from quport.config import LatencyModel
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )
    from quport.schedule import (
        _constant_duration_value,
        estimate_parallel_makespan_layered,
    )

    exact = Fraction(magnitude) / 10**12
    rounded = magnitude / 10**12
    if compound:
        picoseconds = getattr(Duration, "ps", None)
        if picoseconds is None:
            pytest.skip("typed picosecond durations require newer Qiskit")
        duration, unit = expr.div(picoseconds(magnitude), 3), "expr"
        exact /= 3
        rounded /= 3
    else:
        duration, unit = magnitude, "ps"

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]

    def circuit_with_timing(
        value: float | expr.Expr, duration_unit: str
    ) -> QuantumCircuit:
        circuit = QuantumCircuit(arch.n_phys)
        circuit.append(Delay(value, unit=duration_unit), [0])
        circuit.h(0)
        body = QuantumCircuit(2)
        body.append(Delay(value, unit=duration_unit), [0])
        body.cx(0, 1)
        circuit.append(BoxOp(body, duration=value, unit=duration_unit), [0, other])
        return circuit

    mapped = circuit_with_timing(duration, unit)
    program = split_into_qpus(mapped, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    (record,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    control = record["control"]
    delay_control = control["nested"][0]["control"]
    binary = Fraction(rounded)
    expected = {
        "unit": "s",
        "exact": [hex(exact.numerator), hex(exact.denominator)],
        "rounded": [hex(binary.numerator), hex(binary.denominator)],
    }
    assert control["box_duration"] == delay_control["delay_duration"] == expected
    manifest = replace(program.remote_ops[0], params=record["params"], control=control)
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    merged = reassemble_distributed_program(
        _load_qasm_circuit(path), local, [manifest], arch
    )

    delay, _, box = (item.operation for item in merged.data)
    for operation in (delay, box, box.blocks[0].data[0].operation):
        assert operation.unit == "expr"
        assert _constant_duration_value(operation.duration) == (exact, rounded, "s")
    model = LatencyModel()
    assert estimate_parallel_makespan_layered(
        merged, arch, model
    ) == estimate_parallel_makespan_layered(mapped, arch, model)

    if not compound:
        # Earlier manifests stored the result of the rounded unit conversion.
        nanoseconds = magnitude / 1000
        legacy = {
            "value": int(nanoseconds) if nanoseconds.is_integer() else nanoseconds,
            "unit": "ns",
        }
        control["box_duration"] = delay_control["delay_duration"] = legacy
        path.write_text(
            qasm3_text(circuit_with_timing(nanoseconds, "ns")), encoding="utf-8"
        )
        reassemble_distributed_program(
            _load_qasm_circuit(path), local, [manifest], arch
        )
        if nanoseconds:
            reassemble_distributed_program(mapped, local, [manifest], arch)
        else:
            with pytest.raises(ValueError, match="different .*duration"):
                reassemble_distributed_program(mapped, local, [manifest], arch)


@pytest.mark.parametrize(
    ("form", "magnitude", "unit"),
    [
        ("same-unit", 30.0, "ns"),
        ("mixed-unit", 2000.0, "ns"),
        ("ticks", 2**53 + 1, "dt"),
    ],
)
def test_bundle_reloads_exact_constant_duration_expressions(
    tmp_path: Path, form: str, magnitude: int | float, unit: str
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import BoxOp, Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    if form == "same-unit":
        duration = expr.add(Duration.ns(10), Duration.ns(20))
    elif form == "mixed-unit":
        duration = expr.add(Duration.us(1.25), Duration.ns(750))
    else:
        duration = expr.add(Duration.dt(2**53), Duration.dt(1))

    arch = _wide_gate_arch(2, 2)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys)
    local_body = QuantumCircuit(1)
    local_body.h(0)
    mapped.append(BoxOp(local_body, duration=duration, unit="expr"), [0])
    mapped.append(Delay(duration, unit="expr"), [1])
    remote_body = QuantumCircuit(2)
    remote_body.append(Delay(duration, unit="expr"), [0])
    remote_body.cx(0, 1)
    mapped.append(BoxOp(remote_body, duration=duration, unit="expr"), [0, other])

    program = split_into_qpus(mapped, arch)
    written = write_distributed_program(program, tmp_path / "bundle")
    (saved,) = json.loads(written["remote_ops"].read_text(encoding="utf-8"))
    box_control = saved["control"]
    expected = {"value": magnitude, "unit": unit}
    assert box_control["box_duration"] == expected
    assert box_control["nested"][0]["control"]["delay_duration"] == expected
    manifest = replace(
        program.remote_ops[0], control=box_control, params=saved["params"]
    )

    source_path = tmp_path / "mapped.qasm"
    source_path.write_text(qasm3_text(mapped), encoding="utf-8")
    local = {
        qpu: _load_qasm_circuit(written[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(
        _load_qasm_circuit(source_path), local, [manifest], arch
    )

    first_box, first_delay, remote_box = (item.operation for item in merged.data)
    remote_delay = remote_box.blocks[0].data[0].operation
    for operation in (first_box, first_delay, remote_box, remote_delay):
        assert (operation.duration, operation.unit) == (magnitude, unit)
    assert mapped.data[0].operation.duration == duration


def test_qasm_keeps_constant_duration_without_an_exact_literal() -> None:
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.distributed import qasm3_text

    circuit = QuantumCircuit(1)
    duration = expr.add(Duration.ns(0.1), Duration.ns(0.2))
    circuit.append(Delay(duration, unit="expr"), [0])

    assert "delay[0.1ns + 0.2ns]" in qasm3_text(circuit)


@pytest.mark.parametrize(
    "form", ["sum", "division", "large-ticks", "mixed-units", "unsigned-order", "cast"]
)
def test_bundle_reloads_compound_duration_expression_trees(
    tmp_path: Path, form: str
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import BoxOp, Delay, Duration, ForLoopOp
    from qiskit.circuit.classical import expr, types

    from quport.cli import _load_qasm_circuit
    from quport.config import LatencyModel
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )
    from quport.schedule import estimate_parallel_makespan_layered

    if form == "sum":
        duration = expr.add(Duration.ns(0.1), Duration.ns(0.2))
    elif form == "division":
        duration = expr.div(Duration.ns(10), 3)
    elif form == "large-ticks":
        duration = expr.div(Duration.dt(2**53 + 1), 2)
    elif form == "mixed-units":
        duration = expr.sub(
            expr.add(Duration.us(1.25), Duration.ns(750)), Duration.us(2)
        )
    elif form == "unsigned-order":
        one, two = (expr.lift(value, types.Uint(8)) for value in (1, 2))
        duration = expr.mul(Duration.ns(1), expr.add(expr.sub(one, two), two))
    else:
        scalar = expr.sub(expr.cast(2**53 + 1, types.Float()), float(2**53 - 2))
        duration = expr.mul(Duration.ns(1), scalar)

    arch = _wide_gate_arch(2, 2)
    other = arch.block_of_qpu(1).compute[0]
    source = QuantumCircuit(arch.n_phys)
    local_body = QuantumCircuit(1)
    local_body.h(0)
    loop_body = QuantumCircuit(1)
    loop_body.append(BoxOp(local_body, duration=duration, unit="expr"), [0])
    source.append(ForLoopOp(range(2), None, loop_body), [0])
    source.append(Delay(duration, unit="expr"), [1])
    remote_body = QuantumCircuit(2)
    remote_body.append(Delay(duration, unit="expr"), [0])
    remote_body.cx(0, 1)
    source.append(BoxOp(remote_body, duration=duration, unit="expr"), [0, other])

    program = split_into_qpus(source, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    (record,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0], params=record["params"], control=record["control"]
    )
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)

    local_loop, local_delay, remote_box = (item.operation for item in merged.data)
    local_box = local_loop.blocks[0].data[0].operation
    remote_delay = remote_box.blocks[0].data[0].operation
    for operation in (local_box, local_delay, remote_box, remote_delay):
        assert operation.unit == "expr"
        assert operation.duration == duration
    model = LatencyModel()
    assert estimate_parallel_makespan_layered(
        merged, arch, model
    ) == estimate_parallel_makespan_layered(source, arch, model)


@pytest.mark.parametrize("form", ["sum", "rounded-residue", "fractional-ticks"])
def test_remote_bundle_checks_retained_compound_durations(
    tmp_path: Path, form: str
) -> None:
    import json
    from dataclasses import replace
    from fractions import Fraction

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import BoxOp, Delay, Duration, ForLoopOp
    from qiskit.circuit.classical import expr

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    nested = form == "fractional-ticks"
    if nested:
        duration = expr.div(Duration.dt(2**53 + 1), 2)
        changed = expr.div(Duration.dt(2**53 + 3), 2)
        exact = Fraction(2**53 + 1, 2)
        rounded = Fraction((2**53 + 1) / 2)
        unit = "dt"
    elif form == "rounded-residue":
        duration = expr.sub(
            expr.add(Duration.us(1.25), Duration.ns(750)), Duration.us(2)
        )
        changed = expr.lift(Duration.ns(0))
        exact = Fraction(0)
        rounded = Fraction((1.25 / 10**6 + 750 / 10**9) - 2 / 10**6)
        unit = "s"
    else:
        duration = expr.add(Duration.ns(0.1), Duration.ns(0.2))
        changed = expr.add(Duration.ns(0.4), Duration.ns(0.2))
        exact = (Fraction(0.1) + Fraction(0.2)) / 10**9
        rounded = Fraction(0.1 / 10**9 + 0.2 / 10**9)
        unit = "s"

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]

    def source(box_time: expr.Expr, delay_time: expr.Expr) -> QuantumCircuit:
        circuit = QuantumCircuit(arch.n_phys)
        body = QuantumCircuit(2)
        body.append(Delay(delay_time, unit="expr"), [0])
        body.cx(0, 1)
        box = BoxOp(body, duration=box_time, unit="expr")
        if nested:
            loop = QuantumCircuit(2)
            loop.append(box, loop.qubits)
            circuit.append(ForLoopOp(range(2), None, loop), [0, other])
        else:
            circuit.append(box, [0, other])
        return circuit

    mapped = source(duration, duration)
    program = split_into_qpus(mapped, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    (record,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    control = record["control"]
    box_control = control["nested"][0]["control"] if nested else control
    delay_control = box_control["nested"][0]["control"]
    expected = {
        "unit": unit,
        "exact": [hex(exact.numerator), hex(exact.denominator)],
        "rounded": [hex(rounded.numerator), hex(rounded.denominator)],
    }
    assert box_control["box_duration"] == delay_control["delay_duration"] == expected
    manifest = replace(program.remote_ops[0], params=record["params"], control=control)
    path = tmp_path / "mapped.qasm"

    def reload(circuit: QuantumCircuit) -> QuantumCircuit:
        path.write_text(qasm3_text(circuit), encoding="utf-8")
        return _load_qasm_circuit(path)

    reloaded = reload(mapped)
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    assert merged.data[0].operation == reloaded.data[0].operation

    for replacement in (source(changed, duration), source(duration, changed)):
        with pytest.raises(ValueError, match="different .*duration"):
            reassemble_distributed_program(reload(replacement), local, [manifest], arch)

    del box_control["box_duration"]
    del delay_control["delay_duration"]
    assert reassemble_distributed_program(reloaded, local, [manifest], arch) == merged


@pytest.mark.parametrize("boxed", [False, True])
def test_live_remote_control_matches_saved_compound_delays(
    tmp_path: Path, boxed: bool
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit import BoxOp, Delay, Duration
    from qiskit.circuit.classical import expr

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]

    def source(delay_ns: int = 1, box_ns: int = 4) -> QuantumCircuit:
        body = QuantumCircuit(2)
        folded = expr.add(Duration.ns(delay_ns), Duration.ns(2))
        retained = expr.div(Duration.ns(7), 3)
        body.append(Delay(folded, unit="expr"), [0])
        body.append(Delay(retained, unit="expr"), [0])
        body.cx(0, 1)
        timing = expr.add(Duration.ns(box_ns), Duration.ns(5))
        box = BoxOp(body, duration=timing, unit="expr")
        circuit = QuantumCircuit(arch.n_phys, int(not boxed))
        if boxed:
            circuit.append(box, [0, other])
        else:
            with circuit.if_test((circuit.clbits[0], False)):
                circuit.append(box, [0, other])
        return circuit

    mapped = source()
    program = split_into_qpus(mapped, arch)
    (live,) = program.remote_ops
    paths = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    persisted = replace(live, params=tuple(record["params"]), control=record["control"])
    local = {qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in (0, 1)}
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    expected = reassemble_distributed_program(reloaded, local, [persisted], arch)
    assert reassemble_distributed_program(reloaded, local, [live], arch) == expected

    box_control = (
        record["control"] if boxed else record["control"]["nested"][0]["control"]
    )
    assert box_control["box_duration"] == {"value": 9, "unit": "ns"}
    assert box_control["nested"][0]["control"]["delay_duration"] == {
        "value": 3,
        "unit": "ns",
    }
    assert "exact" in box_control["nested"][1]["control"]["delay_duration"]
    altered = [source(delay_ns=2)]
    if not boxed:
        altered.append(source(box_ns=5))
    for changed in altered:
        (wrong,) = split_into_qpus(changed, arch).remote_ops
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(
                reloaded, local, [replace(live, params=wrong.params)], arch
            )


@pytest.mark.parametrize("form", ["si", "large-ticks", "uint-narrowing"])
def test_bundle_preserves_implicit_scalar_casts_in_durations(
    tmp_path: Path, form: str
) -> None:
    import json
    from dataclasses import replace
    from fractions import Fraction

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import BoxOp, Delay, Duration
    from qiskit.circuit.classical import expr, types

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )
    from quport.schedule import _constant_duration_value

    large = 2**53 + 1

    def duration(*, implicit: bool) -> expr.Expr:
        if form == "large-ticks":
            scalar = expr.Cast(expr.lift(1), types.Float(), implicit=implicit)
            return expr.mul(Duration.dt(large), scalar)
        if form == "uint-narrowing":
            scalar = expr.Cast(expr.lift(257), types.Uint(8), implicit=implicit)
            return expr.mul(Duration.ns(1), scalar)
        floating = expr.Cast(expr.lift(large), types.Float(), implicit=implicit)
        return expr.mul(Duration.ns(1), expr.sub(floating, float(large - 3)))

    arch = _wide_gate_arch(2, 2)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys)
    authored = duration(implicit=True)
    local_body = QuantumCircuit(1)
    local_body.h(0)
    mapped.append(BoxOp(local_body, duration=authored, unit="expr"), [0])
    mapped.append(Delay(authored, unit="expr"), [1])
    remote_body = QuantumCircuit(2)
    remote_body.append(Delay(authored, unit="expr"), [0])
    remote_body.cx(0, 1)
    mapped.append(BoxOp(remote_body, duration=authored, unit="expr"), [0, other])

    program = split_into_qpus(mapped, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    (record,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    control = record["control"]
    delay_control = control["nested"][0]["control"]
    evaluation = None
    if form == "uint-narrowing":
        assert "box_duration" not in control
        assert "delay_duration" not in delay_control
    else:
        evaluation = (
            (Fraction(large), float(2**53), "dt")
            if form == "large-ticks"
            else (Fraction(3, 10**9), 2e-9, "s")
        )
        exact, rounded, unit = evaluation
        binary = Fraction(rounded)
        expected = {
            "unit": unit,
            "exact": [hex(exact.numerator), hex(exact.denominator)],
            "rounded": [hex(binary.numerator), hex(binary.denominator)],
        }
        assert control["box_duration"] == delay_control["delay_duration"] == expected
    manifest = replace(program.remote_ops[0], params=record["params"], control=control)
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    merged = reassemble_distributed_program(
        _load_qasm_circuit(path), local, [manifest], arch
    )

    local_box, local_delay, remote_box = (item.operation for item in merged.data)
    remote_delay = remote_box.blocks[0].data[0].operation
    written_duration = duration(implicit=False)
    for operation in (local_box, local_delay, remote_box, remote_delay):
        assert operation.unit == "expr"
        assert operation.duration == written_duration
        assert _constant_duration_value(operation.duration) == evaluation
    assert mapped.data[0].operation.duration == authored


@pytest.mark.parametrize("mode", ["si", "dt", "quotient", "small-divisor", "zero"])
def test_saved_timing_recovers_exact_durations_with_rounded_zero_divisor(
    tmp_path: Path, mode: str
) -> None:
    import json
    from dataclasses import replace
    from fractions import Fraction

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import BoxOp, Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )
    from quport.schedule import _constant_duration_value

    large = float(2**56)
    exact_divisor = 1.0 if mode in ("si", "zero") else 3.0
    divisor = expr.sub(expr.add(large, exact_divisor), large)
    numerator = expr.lift(Duration.ns(0 if mode == "zero" else 4))
    if mode == "dt":
        numerator = expr.lift(Duration.dt(4))
    if mode == "small-divisor":
        tiny = 2.0**-1074
        divisor = expr.mul(tiny, 0.25)
        numerator = expr.div(Duration.s(tiny), 6.0)
    authored = expr.div(numerator, divisor)
    expected = {
        "si": (Fraction(4, 10**9), "s"),
        "dt": (Fraction(4, 3), "dt"),
        "quotient": (Fraction(4, 3 * 10**9), "s"),
        "small-divisor": (Fraction(2, 3), "s"),
        "zero": (Fraction(0), "s"),
    }[mode]
    assert _constant_duration_value(authored) == (expected[0], None, expected[1])

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys)
    mapped.append(Delay(authored, unit="expr"), [0])
    body = QuantumCircuit(2)
    body.append(Delay(authored, unit="expr"), [0])
    body.cx(0, 1)
    mapped.append(BoxOp(body, duration=authored, unit="expr"), [0, other])
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    (remote,) = program.remote_ops
    control = record["control"]
    assert control["box_duration"] == control["nested"][0]["control"]["delay_duration"]
    manifest = [replace(remote, params=record["params"], control=control)]
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in range(2)}

    path = tmp_path / "mapped.qasm"
    source = qasm3_text(mapped)
    assert str(large) not in source
    path.write_text(source, encoding="utf-8")
    saved = _load_qasm_circuit(path)
    for reference in (mapped, saved):
        merged = reassemble_distributed_program(reference, local, manifest, arch)
        assert qasm3_text(merged) == source
    assert mapped.data[0].operation.duration == authored

    recovered_delay, recovered_box = (item.operation for item in saved.data)
    for operation in (
        recovered_delay,
        recovered_box,
        recovered_box.blocks[0].data[0].operation,
    ):
        duration = operation.duration
        if not isinstance(duration, expr.Expr):
            duration = expr.lift(getattr(Duration, operation.unit)(duration))
        proof = _constant_duration_value(duration)
        assert proof is not None
        exact, rounded, unit = proof
        assert (exact, unit) == expected
        assert rounded is not None

    prefix, _, box = source.partition("box[")
    assert box
    _, _, rest = box.partition("]")
    path.write_text(f"{prefix}box[6ns]{rest}", encoding="utf-8")
    with pytest.raises(ValueError, match="different .*duration"):
        reassemble_distributed_program(_load_qasm_circuit(path), local, manifest, arch)


def test_qasm_repairs_rounded_zero_divisor_for_a_stretch(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    circuit = QuantumCircuit(1)
    gap = circuit.add_stretch("gap")
    large = float(2**56)
    divisor = expr.sub(expr.add(large, 3.0), large)
    circuit.delay(expr.div(expr.add(gap, Duration.ns(8)), divisor), 0)
    text = qasm3_text(circuit)
    assert "(gap + 8.0ns) / 3.0" in text
    path = tmp_path / "stretch.qasm"
    path.write_text(text, encoding="utf-8")
    parsed = _load_qasm_circuit(path)
    recovered = parsed.data[0].operation.duration
    assert recovered.right == expr.lift(3.0)
    assert recovered.left.left == parsed.get_stretch("gap")


def test_qasm_rejects_a_nonportable_duration_with_rounded_zero_divisor() -> None:
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr
    from qiskit.qasm3.exceptions import QASM3ExporterError

    from quport.distributed import qasm3_text

    circuit = QuantumCircuit(1)
    divisor = expr.mul(2.0**-1074, 0.25)
    circuit.delay(expr.div(Duration.s(2.0**1023), divisor), 0)
    with pytest.raises(QASM3ExporterError, match="cannot represent the exact duration"):
        qasm3_text(circuit)


@pytest.mark.parametrize(
    "duration", ["uint[8](2) * 3", "scale * 3ns", "1ns - 2ns", "5ns / uint[2](0)"]
)
def test_qasm_duration_expression_requires_a_constant_duration(
    tmp_path: Path, duration: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from typer import BadParameter

    from quport.cli import _load_qasm_circuit

    path = tmp_path / "delay.qasm"
    path.write_text(
        f"OPENQASM 3.0;\ninput float[64] scale;\nqubit q;\ndelay[{duration}] q;\n",
        encoding="utf-8",
    )
    with pytest.raises(BadParameter, match="Unable to parse OpenQASM 3 input"):
        _load_qasm_circuit(path)


def test_qasm_fold_preserves_mixed_duration_zero_boundaries() -> None:
    parser = pytest.importorskip("openqasm3.parser")
    pytest.importorskip("qiskit_qasm3_import")
    from openqasm3 import ast
    from qiskit import qasm3
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.config import LatencyModel
    from quport.distributed import qasm3_text
    from quport.schedule import estimate_parallel_makespan_layered

    arch = _wide_gate_arch(2, 1)
    model = LatencyModel()
    total = expr.add(Duration.us(1.25), Duration.ns(750))
    rounded_residue = expr.sub(total, Duration.us(2))
    rounded_zero = expr.sub(
        expr.add(Duration.us(2), Duration.ns(2.0**-53)), Duration.us(2)
    )
    for duration, magnitude in (
        (total, 2000.0),
        (expr.sub(total, total), 0.0),
        (rounded_residue, None),
        (rounded_zero, None),
    ):
        circuit = QuantumCircuit(arch.n_phys)
        circuit.append(Delay(duration, unit="expr"), [0])
        before = estimate_parallel_makespan_layered(circuit, arch, model)
        assert before.makespan == (0.0 if magnitude == 0.0 else model.oneq)

        source = qasm3_text(circuit)
        statement = parser.parse(source).statements[-1]
        assert isinstance(statement, ast.DelayInstruction)
        if magnitude is None:
            assert isinstance(statement.duration, ast.BinaryExpression)
        else:
            assert isinstance(statement.duration, ast.DurationLiteral)
            assert (statement.duration.value, statement.duration.unit.name) == (
                magnitude,
                "ns",
            )
            loaded = qasm3.loads(source)
            assert estimate_parallel_makespan_layered(loaded, arch, model) == before


def test_qasm_duration_fold_checks_scalar_arithmetic_in_source_order() -> None:
    parser = pytest.importorskip("openqasm3.parser")
    from openqasm3 import ast
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr, types

    from quport.distributed import qasm3_text

    one, two = (expr.lift(value, types.Uint(8)) for value in (1, 2))
    exact_unsigned = expr.sub(expr.add(one, two), two)
    underflow = expr.add(expr.sub(one, two), two)
    rounded_scalar = expr.sub(expr.cast(2**53 + 1, types.Float()), float(2**53 - 2))

    circuit = QuantumCircuit(1)
    for scalar in (exact_unsigned, underflow, rounded_scalar):
        duration = expr.mul(Duration.ns(1), scalar)
        circuit.append(Delay(duration, unit="expr"), [0])
    delays = [
        statement.duration
        for statement in parser.parse(qasm3_text(circuit)).statements
        if isinstance(statement, ast.DelayInstruction)
    ]
    exact, unsafe_unsigned, unsafe_cast = delays
    assert isinstance(exact, ast.DurationLiteral)
    assert (exact.value, exact.unit.name) == (1, "ns")
    assert isinstance(unsafe_unsigned, ast.BinaryExpression)
    assert isinstance(unsafe_cast, ast.BinaryExpression)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("unit", ["ns", "ps", "dt"])
def test_remote_control_bundle_checks_body_delay_timing(
    tmp_path: Path, nested: bool, unit: str
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import BoxOp, Delay, ForLoopOp

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    other, zero_wire = arch.block_of_qpu(1).compute
    duration = 2**53 + 1 if unit == "dt" else 250
    expected = (0.25, "ns") if unit == "ps" else (duration, unit)

    def source(delay: int, delay_unit: str) -> QuantumCircuit:
        mapped = QuantumCircuit(arch.n_phys)
        body = QuantumCircuit(4)
        body.h(0)
        body.delay(delay, 2, unit=delay_unit)
        body.delay(0, 3)
        box = BoxOp(body)
        operation = box
        if nested:
            loop_body = QuantumCircuit(4)
            loop_body.append(box, loop_body.qubits)
            operation = ForLoopOp(range(2), None, loop_body)
        mapped.append(operation, [other, 1, 0, zero_wire])
        return mapped

    mapped = source(duration, unit)
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    control = record["control"]
    box_control = control["nested"][0]["control"] if nested else control
    recorded_delays = [
        entry["control"]
        for entry in box_control["nested"]
        if "delay_duration" in entry["control"]
    ]
    assert [entry["delay_duration"] for entry in recorded_delays] == [
        {"value": expected[0], "unit": expected[1]},
        {"value": 0, "unit": "dt"},
    ]
    manifest = replace(program.remote_ops[0], params=record["params"], control=control)
    local = {
        qpu: qasm3.loads(files[f"qpu_{qpu}"].read_text(encoding="utf-8"))
        for qpu in program.local_circuits
    }
    source_path = tmp_path / "mapped.qasm"
    source_path.write_text(qasm3_text(mapped), encoding="utf-8")
    reloaded = _load_qasm_circuit(str(source_path))

    reassemble_distributed_program(mapped, local, [manifest], arch)
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    box = merged.data[0].operation
    if nested:
        box = box.blocks[0].data[0].operation
    # The zero-delay reference on the idle wire follows the original delays.
    assert [
        (item.operation.duration, item.operation.unit)
        for item in box.blocks[0].data
        if isinstance(item.operation, Delay)
    ] == [expected, (0, "dt"), (0, "dt")]

    changed = source(duration + 1, unit)
    for altered in (changed, source(duration, "us")):
        with pytest.raises(ValueError, match="different .*delay duration"):
            reassemble_distributed_program(altered, local, [manifest], arch)

    for entry in recorded_delays:
        del entry["delay_duration"]
    reassemble_distributed_program(reloaded, local, [manifest], arch)


def test_reassembly_keeps_nested_loose_bit_scopes_after_openqasm() -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Clbit

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.add_bits([Clbit() for _ in range(4)])
    body = QuantumCircuit(1, 2)
    with body.if_test((body.clbits[1], 0)):
        body.x(0)
    mapped.if_test((mapped.clbits[3], 1), body, [3], [3, 1])
    mapped.cx(3, 0)
    program = split_into_qpus(mapped, arch)
    reloaded = {
        qpu: qasm3.loads(qasm3.dumps(circuit))
        for qpu, circuit in program.local_circuits.items()
    }

    merged = reassemble_distributed_program(mapped, reloaded, program.remote_ops, arch)

    assert qasm3.dumps(merged) == qasm3.dumps(mapped)


@pytest.mark.parametrize("parameter_case", ["plain", "colliding", "vector"])
def test_reassembly_reuses_source_parameters_after_openqasm(
    parameter_case: str,
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Parameter, ParameterVector
    from qiskit.quantum_info import Operator

    from quport.distributed import reassemble_distributed_program

    if parameter_case == "vector":
        angles = ParameterVector("angle", 11)
        first, second = angles[2], angles[10]
    elif parameter_case == "colliding":
        first, second = Parameter("rx"), Parameter("rx_0")
    else:
        first, second = Parameter("first"), Parameter("second")

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys)
    if parameter_case == "colliding":
        # Parameters reserve their symbols before a same-named register or
        # user-defined gate is emitted, as they do in the lookup template.
        mapped.add_register(ClassicalRegister(1, "rx_0"))
        custom = QuantumCircuit(1, name="rx_0")
        custom.h(0)
        mapped.append(custom.to_gate(), [0])
    mapped.rx(first + 2 * second, 0)
    mapped.crz(first, 0, 3)
    mapped.ry(second + 2 * first, 3)
    program = split_into_qpus(mapped, arch)
    reloaded = {
        qpu: qasm3.loads(qasm3.dumps(circuit))
        for qpu, circuit in program.local_circuits.items()
    }
    saved = json.loads(json.dumps(program.remote_ops_payload()))
    remote_ops = [
        replace(op, params=tuple(record["params"]))
        for op, record in zip(program.remote_ops, saved, strict=True)
    ]

    merged = reassemble_distributed_program(mapped, reloaded, remote_ops, arch)

    assert set(merged.parameters) == {first, second}
    values = {first: 0.25, second: 0.625}
    assert Operator(merged.assign_parameters(values)).equiv(
        Operator(mapped.assign_parameters(values))
    )


@pytest.mark.parametrize(
    ("removed_name", "kept_name", "loaded_name", "error"),
    [
        ("h", "rx", "rx_0", None),
        ("rx", "rx_0", "rx_0", "cannot uniquely identify"),
        ("h", "rx", "unknown", "cannot uniquely identify"),
        ("h", "rx", "rx_999", "names do not match"),
    ],
)
def test_reassembly_rebinds_changed_openqasm_parameter_suffixes(
    removed_name: str, kept_name: str, loaded_name: str, error: str | None
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import RZGate
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import InverseCancellation

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    removed, kept = Parameter(removed_name), Parameter(kept_name)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.rz(removed, 0)
    mapped.rz(-removed, 0)
    mapped.rx(kept, 0)
    mapped.crz(kept, 0, 3)
    program = split_into_qpus(mapped, arch)
    optimized = PassManager(
        [InverseCancellation([(RZGate(removed), RZGate(-removed))])]
    ).run(program.local_circuits[0])
    assert list(optimized.parameters) == [kept]
    reloaded = {
        **program.local_circuits,
        0: qasm3.loads(qasm3.dumps(optimized).replace("rx_0", loaded_name)),
    }
    assert [parameter.name for parameter in reloaded[0].parameters] == [loaded_name]

    if error is not None:
        with pytest.raises(ValueError, match=error):
            reassemble_distributed_program(mapped, reloaded, program.remote_ops, arch)
    else:
        merged = reassemble_distributed_program(
            mapped, reloaded, program.remote_ops, arch
        )
        assert list(merged.parameters) == [kept]


def test_remap_counts_barriers_and_not_every_directive() -> None:
    """A classical store is a directive too, but it is not a barrier."""
    from qiskit.circuit.classical import expr

    from quport.distributed import remap_remote_ops_to_routed

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.h(0)
    mapped.cx(0, 3)
    program = split_into_qpus(mapped, arch)

    # Insert a store before each marker to check the barrier count on both QPUs.
    edited: dict[int, QuantumCircuit] = {}
    for qpu, circuit in program.local_circuits.items():
        rebuilt = circuit.copy_empty_like()
        rebuilt.store(rebuilt.clbits[0], expr.lift(True))
        for instruction in circuit.data:
            rebuilt.append(instruction)
        edited[qpu] = rebuilt

    remapped = remap_remote_ops_to_routed(program.remote_ops, edited)
    assert (remapped[0].qpu0_marker, remapped[0].qpu1_marker) == (0, 0)


def _with_classical_storage(kind: str, n_qubits: int) -> QuantumCircuit:
    from qiskit.circuit.classical import expr, types

    captures = [expr.Var.new("flag", types.Bool())] if kind == "capture" else []
    circuit = QuantumCircuit(n_qubits, 1, captures=captures)
    circuit.h(0)
    circuit.cx(0, 3)
    if kind == "var":
        circuit.add_var("flag", expr.lift(False))
    elif kind == "capture":
        with circuit.if_test(captures[0]):
            circuit.x(0)
    elif kind == "nested stretch":
        with circuit.box():
            stretch = circuit.add_stretch("gap")
            circuit.delay(stretch, 0)
    else:
        circuit.add_stretch("gap")
    return circuit


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("var", "classical variables"),
        ("capture", "classical variables"),
        ("stretch", "stretches"),
        ("nested stretch", "stretches"),
    ],
)
def test_split_and_reassembly_refuse_classical_storage(kind: str, message: str) -> None:
    from quport.distributed import reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    mapped = _with_classical_storage(kind, arch.n_phys)

    with pytest.raises(ValueError, match=message):
        split_into_qpus(mapped, arch)
    with pytest.raises(ValueError, match=message):
        reassemble_distributed_program(mapped, {}, [], arch)


def test_a_classical_register_called_q_survives_the_round_trip() -> None:
    """The per-QPU programs add a quantum register of their own, also ``q``."""
    from qiskit import qasm3

    from quport.distributed import reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    mapped = QuantumCircuit(
        QuantumRegister(arch.n_phys, "data"), ClassicalRegister(1, "q")
    )
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.measure(0, 0)

    program = split_into_qpus(mapped, arch)
    for circuit in program.local_circuits.values():
        qasm3.dumps(circuit)
    merged = reassemble_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch, restore_layout=False
    )

    assert _instruction_trace(merged) == _instruction_trace(mapped)
    assert [register.name for register in merged.cregs] == ["q"]


def test_a_bad_manifest_leaves_an_existing_bundle_untouched(tmp_path: Path) -> None:
    """Every artifact is validated before the first one is written."""
    from quport.distributed import RemoteOp, write_distributed_program

    bundle = tmp_path / "bundle"
    write_distributed_program(
        DistributedProgram(local_circuits={0: QuantumCircuit(2)}, remote_ops=[]),
        bundle,
    )
    before = {path.name: path.read_text() for path in bundle.iterdir()}

    changed = QuantumCircuit(2)
    changed.h(0)
    bad = DistributedProgram(
        local_circuits={0: changed},
        remote_ops=[
            RemoteOp(
                name="cx",
                q0_phys=0,
                q1_phys=0,
                qpu0=0,
                qpu1=1,
                params=(),
                clbits=(),
                index=0,
            )
        ],
    )
    with pytest.raises(ValueError, match="distinct"):
        write_distributed_program(bad, bundle)

    assert {path.name: path.read_text() for path in bundle.iterdir()} == before


def test_routed_reassembly_accepts_a_decomposed_instruction_writing_a_bit_twice() -> (
    None
):
    """Routing turns one ``parity_readout`` into two accesses to its bit.

    The order across QPUs is read from ``mapped``, which lists the instruction
    once; a QPU whose accesses to a bit form a single run owns all of them.
    """
    from qiskit import transpile

    from quport.distributed import (
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
    )

    cfg = MultiQPUConfig(
        n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1, intra_topology="line"
    )
    arch = MultiQPUArchitecture(cfg)
    readout = QuantumCircuit(2, 1, name="parity_readout")
    readout.measure(0, 0)
    readout.measure(1, 0)
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.append(readout.to_instruction(), [0, 1], [0])

    program = split_into_qpus(mapped, arch)
    routed = {
        qpu: transpile(
            circuit,
            coupling_map=arch.build_intra_coupling_map(qpu),
            initial_layout=list(range(arch.n_phys)),
            basis_gates=list(cfg.basis_gates),
            optimization_level=0,
            layout_method="trivial",
            seed_transpiler=0,
        )
        for qpu, circuit in program.local_circuits.items()
    }
    assert [i.operation.name for i in routed[0].data].count("measure") == 2

    merged = reassemble_distributed_program(
        mapped, routed, remap_remote_ops_to_routed(program.remote_ops, routed), arch
    )

    assert merged.count_ops()["measure"] == 2
    measured = [
        merged.find_bit(instruction.qubits[0]).index
        for instruction in merged.data
        if instruction.operation.name == "measure"
    ]
    assert sorted(measured) == [0, 1]


def _route_locally(program: DistributedProgram, cfg: MultiQPUConfig) -> dict[int, Any]:
    from qiskit import transpile

    arch = MultiQPUArchitecture(cfg)
    return {
        qpu: transpile(
            circuit,
            coupling_map=arch.build_intra_coupling_map(qpu),
            initial_layout=list(range(arch.n_phys)),
            basis_gates=list(cfg.basis_gates),
            optimization_level=0,
            layout_method="trivial",
            seed_transpiler=0,
        )
        for qpu, circuit in program.local_circuits.items()
    }


def _clbit_trace(circuit: QuantumCircuit) -> list[tuple[str, int]]:
    return [
        (instruction.operation.name, circuit.find_bit(instruction.qubits[0]).index)
        for instruction in circuit.data
        if instruction.clbits
    ]


@pytest.mark.parametrize("expanded", ["first", "second"])
def test_reassembly_tracks_individual_occurrences_of_partially_decomposed_readouts(
    expanded: str,
) -> None:
    from quport.distributed import reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    readout = QuantumCircuit(2, 1, name="readout")
    readout.measure(0, 0)
    readout.measure(1, 0)
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.x(0)
    mapped.append(readout.to_instruction(label="first"), [0, 1], [0])
    with mapped.if_test((mapped.clbits[0], 1)):
        mapped.x(2)
    mapped.append(readout.to_instruction(label="second"), [0, 1], [0])

    program = split_into_qpus(mapped, arch)
    local = dict(program.local_circuits)
    local[0] = local[0].decompose(gates_to_decompose=expanded)
    merged = reassemble_distributed_program(mapped, local, program.remote_ops, arch)

    decomposed = [("measure", 0), ("measure", 1)]
    intact = [("readout", 0)]
    first = decomposed if expanded == "first" else intact
    second = decomposed if expanded == "second" else intact
    assert _clbit_trace(merged) == [*first, ("if_else", 2), *second]


def test_reassembly_skips_declared_only_bits_of_partially_decomposed_wrappers() -> None:
    from quport.distributed import reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    pulse = QuantumCircuit(1, 1, name="pulse")
    pulse.x(0)
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.append(pulse.to_instruction(label="expand"), [0], [0])
    with mapped.if_test((mapped.clbits[0], 1)):
        mapped.x(2)
    mapped.cx(2, 0)
    mapped.append(pulse.to_instruction(), [0], [0])

    program = split_into_qpus(mapped, arch)
    local = dict(program.local_circuits)
    local[0] = local[0].decompose(gates_to_decompose="expand")
    merged = reassemble_distributed_program(mapped, local, program.remote_ops, arch)

    assert [instruction.operation.name for instruction in merged.data] == [
        "x",
        "if_else",
        "cx",
        "pulse",
    ]


@pytest.mark.parametrize("later", ["read", "declared_only"])
@pytest.mark.parametrize("readout_kind", ["ordinary", "namesake", "nested_namesake"])
def test_routed_reassembly_orders_a_decomposed_instruction_among_several_runs(
    later: str, readout_kind: str
) -> None:
    """The readout's two measurements both precede QPU 1's read of the bit.

    With a second run of accesses on QPU 0, counting the decomposed readout as
    one access either stalled the merge ("read") or -- when QPU 0's later
    instruction only declares the bit and so loses it in decomposition --
    silently put QPU 1's read between the two measurements.
    """
    from quport.distributed import (
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
    )

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        basis_gates=("rz", "sx", "x", "cx", "if_else"),
    )
    arch = MultiQPUArchitecture(cfg)
    name = "parity_readout" if readout_kind == "ordinary" else "measure"
    readout = QuantumCircuit(2, 1, name=name)
    readout.measure(0, 0)
    readout.measure(1, 0)
    if readout_kind == "nested_namesake":
        wrapper = QuantumCircuit(2, 1, name="readout_wrapper")
        wrapper.append(readout.to_instruction(), [0, 1], [0])
        readout = wrapper
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.append(readout.to_instruction(), [0, 1], [0])
    with mapped.if_test((mapped.clbits[0], 1)):
        mapped.x(4)
    if later == "read":
        with mapped.if_test((mapped.clbits[0], 1)):
            mapped.x(2)
    else:
        flagged = QuantumCircuit(1, 1, name="flagged_x")
        flagged.x(0)
        mapped.append(flagged.to_instruction(), [2], [0])

    program = split_into_qpus(mapped, arch)
    routed = _route_locally(program, cfg)
    merged = reassemble_distributed_program(
        mapped,
        routed,
        remap_remote_ops_to_routed(program.remote_ops, routed),
        arch,
        restore_layout=False,
    )

    expected = [("measure", 0), ("measure", 1), ("if_else", 4)]
    if later == "read":
        expected.append(("if_else", 2))
    assert _clbit_trace(merged) == expected

    # Unrouted programs keep the instructions whole and merge as before.
    unrouted = reassemble_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch, restore_layout=False
    )
    assert _instruction_trace(unrouted) == _instruction_trace(mapped)


@pytest.mark.parametrize("field", ["name", "params"])
def test_an_unencodable_manifest_leaves_an_existing_bundle_untouched(
    tmp_path: Path, field: str
) -> None:
    """A lone surrogate passes every check on a str and fails only on encoding."""
    from dataclasses import replace

    from quport.distributed import write_distributed_program

    bundle = tmp_path / "bundle"
    write_distributed_program(
        DistributedProgram(local_circuits={0: QuantumCircuit(2)}, remote_ops=[]),
        bundle,
    )
    before = {path.name: path.read_text() for path in bundle.iterdir()}

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    )
    changed = QuantumCircuit(2)
    changed.h(0)
    changed.cx(0, 1)
    program = split_into_qpus(changed, arch)
    op = program.remote_ops[0]
    if field == "name":
        program.remote_ops[0] = replace(op, name="\ud800")
    else:
        program.remote_ops[0] = replace(op, params=("\ud800",))
    with pytest.raises(ValueError, match="cannot be encoded as UTF-8"):
        write_distributed_program(program, bundle)

    assert {path.name: path.read_text() for path in bundle.iterdir()} == before


def test_reassembly_validates_its_manifest_entries() -> None:
    """A manifest read back from JSON, or naming other instructions, crashed deep inside."""
    import dataclasses
    import json

    from quport.distributed import reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.cx(1, 4)
    program = split_into_qpus(mapped, arch)
    ops = program.remote_ops

    cases = [
        (json.loads(json.dumps([op.to_dict() for op in ops])), "must be a RemoteOp"),
        (ops[:1], "remote_ops is missing mapped instructions"),
        ([dataclasses.replace(ops[0], index=0), ops[1]], "names a local instruction"),
        ([dataclasses.replace(ops[0], index=10**6), ops[1]], "does not have"),
        ([ops[0], dataclasses.replace(ops[1], index=ops[0].index)], "earlier entry"),
        (iter(ops), "sequence of RemoteOp"),
    ]
    for manifest, message in cases:
        with pytest.raises(ValueError, match=message):
            reassemble_distributed_program(
                mapped, program.local_circuits, manifest, arch  # type: ignore[arg-type]
            )

    with pytest.raises(ValueError, match="QPU id must be an integer"):
        reassemble_distributed_program(
            mapped, {**program.local_circuits, "x": QuantumCircuit(1)}, ops, arch  # type: ignore[dict-item]
        )


def test_reassembly_rejects_duplicate_marker_labels() -> None:
    from quport.distributed import reassemble_distributed_program, remote_barrier_label

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 3)
    program = split_into_qpus(mapped, arch)
    program.local_circuits[0].barrier(0, label=remote_barrier_label(0))

    with pytest.raises(ValueError, match="marked twice on QPU 0"):
        reassemble_distributed_program(
            mapped, program.local_circuits, program.remote_ops, arch
        )


def test_reassembly_rejects_a_gate_outside_its_programs_block() -> None:
    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.x(0)
    program = split_into_qpus(mapped, arch)
    programs = {0: program.local_circuits[1], 1: program.local_circuits[0]}

    with pytest.raises(ValueError, match="QPU 1 acts on physical qubits .* outside"):
        reassemble_distributed_program(mapped, programs, program.remote_ops, arch)


@pytest.mark.parametrize("replace_with_read", [False, True])
def test_reassembly_rejects_a_missing_terminal_measurement_from_qasm(
    tmp_path: Path, replace_with_read: bool
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3

    from quport.distributed import (
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.x(0)
    mapped.measure(0, 0)
    mapped.measure(0, 0)
    mapped.x(arch.block_of_qpu(1).compute[0])
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path)
    local = {qpu: qasm3.load(files[f"qpu_{qpu}"]) for qpu in program.local_circuits}
    merged = reassemble_distributed_program(mapped, local, program.remote_ops, arch)
    assert merged.count_ops()["measure"] == 2

    source = files["qpu_0"].read_text(encoding="utf-8")
    before, statement, after = source.rpartition("c[0] = measure q[0];")
    assert statement
    replacement = "if (c[0]) { x q[0]; }" if replace_with_read else ""
    files["qpu_0"].write_text(before + replacement + after, encoding="utf-8")
    local[0] = qasm3.load(files["qpu_0"])
    with pytest.raises(ValueError, match="QPU 0 is missing a mapped measurement"):
        reassemble_distributed_program(mapped, local, program.remote_ops, arch)


def test_reassembly_rejects_a_routing_layout_that_leaves_its_block() -> None:
    from qiskit.transpiler import Layout, TranspileLayout

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys)
    program = split_into_qpus(mapped, arch)
    routed = program.local_circuits[0]
    initial = dict(zip(routed.qubits, range(arch.n_phys)))
    final = dict(initial)
    final[routed.qubits[0]], final[routed.qubits[3]] = 3, 0
    routed._layout = TranspileLayout(
        Layout(initial), initial, Layout(final), arch.n_phys, routed.qubits
    )

    with pytest.raises(ValueError, match="routing layout for QPU 0 must permute"):
        reassemble_distributed_program(
            mapped, program.local_circuits, program.remote_ops, arch
        )


@pytest.mark.parametrize(
    ("permutation", "diagnostic"),
    [
        ([0, 1, 2], "must name every physical qubit"),
        ([0, 0, 2, 3], "QPU 0 must permute its own block"),
        ([0, 2, 1, 3], "QPU 0 must permute its own block"),
        ([0, 1, 2, 4], "QPU 1 must permute its own block"),
        ([False, 1, 2, 3], "position must be an integer"),
    ],
)
def test_reassembly_checks_an_explicit_routing_permutation(
    permutation: list[int], diagnostic: str
) -> None:
    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    program = split_into_qpus(mapped, arch)

    with pytest.raises(ValueError, match=diagnostic):
        reassemble_distributed_program(
            mapped,
            program.local_circuits,
            program.remote_ops,
            arch,
            routing_permutation=permutation,
        )


def test_reassembly_rejects_duration_values_in_a_routing_permutation() -> None:
    import numpy as np

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.x(0)
    program = split_into_qpus(mapped, arch)
    args = (mapped, program.local_circuits, program.remote_ops, arch)

    assert reassemble_distributed_program(
        *args, routing_permutation=[np.uint64(0), 1, 2, 3]
    ) == reassemble_distributed_program(*args)
    for unit in ("ns", "s"):
        with pytest.raises(
            ValueError, match="routing_permutation position must be an integer"
        ):
            reassemble_distributed_program(
                *args, routing_permutation=[np.timedelta64(0, unit), 1, 2, 3]
            )


def test_reassembly_checks_an_explicit_permutation_against_live_layout() -> None:
    from qiskit.transpiler import Layout, TranspileLayout

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    program = split_into_qpus(mapped, arch)
    routed = program.local_circuits[0]
    initial = dict(zip(routed.qubits, range(arch.n_phys), strict=True))
    permutation = [1, 0, 2, 3]
    routed._layout = TranspileLayout(
        Layout(initial),
        initial,
        Layout(dict(zip(routed.qubits, permutation, strict=True))),
        arch.n_phys,
        routed.qubits,
    )
    args = (mapped, program.local_circuits, program.remote_ops, arch)

    assert reassemble_distributed_program(*args, routing_permutation=permutation) == (
        reassemble_distributed_program(*args)
    )
    with pytest.raises(ValueError, match="disagrees with the live layout for QPU 0"):
        reassemble_distributed_program(
            *args, routing_permutation=list(range(arch.n_phys))
        )
    with pytest.raises(ValueError, match="requires restore_layout=True"):
        reassemble_distributed_program(
            *args, restore_layout=False, routing_permutation=permutation
        )

    routed._layout = TranspileLayout(
        Layout(initial), initial, None, arch.n_phys, routed.qubits
    )
    with pytest.raises(ValueError, match="disagrees with the live layout for QPU 0"):
        reassemble_distributed_program(*args, routing_permutation=permutation)


@pytest.mark.parametrize("route", [False, True])
def test_reassembly_restores_both_ends_of_a_live_nontrivial_placement(
    route: bool,
) -> None:
    from qiskit import transpile
    from qiskit.quantum_info import Operator

    from quport.distributed import (
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=2,
            compute_qubits_per_qpu=3,
            comm_qubits_per_qpu=0,
            intra_topology="line",
        )
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.cx(1, 2)
    mapped.ry(0.125, 2)
    program = split_into_qpus(mapped, arch)
    initial = [1, 2, 0, 3, 4, 5]
    routed = transpile(
        program.local_circuits[0],
        coupling_map=arch.build_intra_coupling_map(0) if route else None,
        initial_layout=initial,
        routing_method="basic" if route else None,
        optimization_level=0,
        seed_transpiler=0,
    )
    assert routed.layout is not None
    final = routed.layout.final_index_layout(filter_ancillas=False)
    assert (final != initial) is route
    local = {**program.local_circuits, 0: routed}
    (remote,) = remap_remote_ops_to_routed(program.remote_ops, local)
    assert remote.q0_phys != program.remote_ops[0].q0_phys
    if not route:
        assert remote.q0_phys == initial[0]

    restored = reassemble_distributed_program(mapped, local, [remote], arch)
    assert Operator(restored) == Operator(mapped)
    declared = reassemble_distributed_program(
        mapped, local, [remote], arch, routing_permutation=final
    )
    assert Operator(declared) == Operator(mapped)
    physical = reassemble_distributed_program(
        mapped, local, [remote], arch, restore_layout=False
    )
    assert not Operator(physical).equiv(Operator(mapped))


@pytest.mark.parametrize("symbolic", [False, True])
def test_saved_bundle_restores_a_nontrivial_initial_placement(
    tmp_path: Path, symbolic: bool
) -> None:
    import json
    from dataclasses import replace

    from qiskit import transpile
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from typer import BadParameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        _QASM_COORDINATED_INPUTS,
        _QASM_ROUTING_LAYOUT,
        _QASM_ROUTING_LAYOUT_KEY,
        qasm3_text,
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys)
    angle = Parameter("rx")
    mapped.rx(angle if symbolic else 0.125, 0)
    mapped.cx(0, other)
    mapped.h(other)
    program = split_into_qpus(mapped, arch)
    initial = [1, 0, 2, 3]
    routed = transpile(
        program.local_circuits[0], initial_layout=initial, optimization_level=0
    )
    local = {**program.local_circuits, 0: routed}
    remotes = remap_remote_ops_to_routed(program.remote_ops, local)
    bundle = replace(program, local_circuits=local, remote_ops=remotes)
    files = write_distributed_program(bundle, tmp_path / "bundle")
    path = files["qpu_0"]
    source = path.read_text(encoding="utf-8")
    (note,) = [
        line for line in source.splitlines() if line.startswith(_QASM_ROUTING_LAYOUT)
    ]
    assert json.loads(note.removeprefix(_QASM_ROUTING_LAYOUT)) == [initial, initial]
    assert _QASM_ROUTING_LAYOUT not in files["qpu_1"].read_text(encoding="utf-8")

    def load() -> dict[int, QuantumCircuit]:
        return {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in local}

    saved = load()
    assert saved[0].num_qubits < routed.num_qubits
    expected = Operator(mapped.assign_parameters({angle: 0.125}, strict=False))
    for declared in (None, initial):
        actual = reassemble_distributed_program(
            mapped, saved, remotes, arch, routing_permutation=declared
        )
        assert (
            Operator(actual.assign_parameters({angle: 0.125}, strict=False)) == expected
        )

    resaved = qasm3_text(saved[0])
    lines = resaved.splitlines()
    assert lines.count(note) == 1
    if symbolic:
        assert lines[1].startswith(_QASM_COORDINATED_INPUTS)
        assert lines[2] == note
    path.write_text(resaved, encoding="utf-8")
    replay = reassemble_distributed_program(mapped, load(), remotes, arch)
    assert Operator(replay.assign_parameters({angle: 0.125}, strict=False)) == expected

    malformed = saved[0].copy()
    malformed.metadata[_QASM_ROUTING_LAYOUT_KEY] = [[1, 1, 2, 3], initial]
    with pytest.raises(ValueError, match="invalid OpenQASM local routing layout"):
        qasm3_text(malformed)

    with pytest.raises(ValueError, match="disagrees with the recorded layout"):
        reassemble_distributed_program(
            mapped, saved, remotes, arch, routing_permutation=list(range(arch.n_phys))
        )

    wrong_qpu = f"{_QASM_ROUTING_LAYOUT} {json.dumps([[2, 1, 0, 3], initial])}"
    path.write_text(source.replace(note, wrong_qpu), encoding="utf-8")
    with pytest.raises(ValueError, match="initial routing layout .* own block"):
        reassemble_distributed_program(mapped, load(), remotes, arch)

    duplicate = f"{_QASM_ROUTING_LAYOUT} {json.dumps([[1, 1, 2, 3], initial])}"
    path.write_text(source.replace(note, duplicate), encoding="utf-8")
    with pytest.raises(BadParameter, match="invalid OpenQASM local routing layout"):
        load()


def test_saved_bundle_restores_final_placement_after_identity_initial_layout(
    tmp_path: Path,
) -> None:
    import json

    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        _QASM_ROUTING_LAYOUT,
        _route_local_program,
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=1,
            compute_qubits_per_qpu=4,
            comm_qubits_per_qpu=0,
            intra_topology="line",
        )
    )
    mapped = QuantumCircuit(4)
    mapped.h(0)
    mapped.cx(0, 3)
    program = split_into_qpus(mapped, arch)
    identity = list(range(4))
    routed = _route_local_program(
        program.local_circuits[0],
        arch.build_intra_coupling_map(0),
        identity,
        optimization_level=0,
        layout_method="trivial",
        routing_method="sabre",
        seed_transpiler=0,
    )
    assert routed.layout is not None
    assert routed.layout.initial_index_layout() == identity
    final = routed.layout.final_index_layout()
    assert final != identity
    assert _QASM_ROUTING_LAYOUT not in qasm3_text(routed)
    expected = Operator(mapped)
    live = reassemble_distributed_program(mapped, {0: routed}, [], arch)
    assert Operator(live).equiv(expected)

    files = write_distributed_program(
        DistributedProgram({0: routed}, []), tmp_path / "bundle"
    )
    path = files["qpu_0"]
    source = path.read_text(encoding="utf-8")
    (note,) = [
        line for line in source.splitlines() if line.startswith(_QASM_ROUTING_LAYOUT)
    ]
    assert json.loads(note.removeprefix(_QASM_ROUTING_LAYOUT)) == [identity, final]
    local = {0: _load_qasm_circuit(path)}
    restored = reassemble_distributed_program(mapped, local, [], arch)
    assert Operator(restored).equiv(expected)
    resaved = qasm3_text(local[0])
    assert resaved.splitlines().count(note) == 1
    path.write_text(resaved, encoding="utf-8")
    replay = reassemble_distributed_program(
        mapped, {0: _load_qasm_circuit(path)}, [], arch
    )
    assert Operator(replay).equiv(expected)
    physical = reassemble_distributed_program(
        mapped, local, [], arch, restore_layout=False
    )
    assert Operator(physical).equiv(Operator(routed))
    with pytest.raises(ValueError, match="disagrees with the recorded layout"):
        reassemble_distributed_program(
            mapped, local, [], arch, routing_permutation=identity
        )

    # Legacy bundles without the note still restore using an explicit sidecar.
    path.write_text(source.replace(f"{note}\n", ""), encoding="utf-8")
    restored_with_sidecar = reassemble_distributed_program(
        mapped, {0: _load_qasm_circuit(path)}, [], arch, routing_permutation=final
    )
    assert Operator(restored_with_sidecar).equiv(expected)


@pytest.mark.parametrize("incomplete", [False, True])
def test_reassembly_rejects_a_bad_live_input_placement(incomplete: bool) -> None:
    from qiskit import transpile
    from qiskit.transpiler import Layout

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    program = split_into_qpus(mapped, arch)
    initial = list(range(arch.n_phys)) if incomplete else [2, 1, 0, 3]
    routed = transpile(program.local_circuits[0], initial_layout=initial)
    assert routed.layout is not None
    if incomplete:
        routed.layout._output_qubit_list = routed.qubits[:-1]
        message = "routing layout for QPU 0 must describe every program wire"
    else:
        # A final permutation that stays in-block can mask an initial move
        # onto a different QPU. Check the initial placement on its own.
        routed.layout.final_layout = Layout(
            dict(zip(routed.qubits, initial, strict=True))
        )
        assert routed.layout.final_index_layout() == list(range(arch.n_phys))
        message = "initial routing layout for QPU 0 must permute its own block"

    with pytest.raises(ValueError, match=message):
        reassemble_distributed_program(
            mapped, {**program.local_circuits, 0: routed}, [], arch
        )


def _cx_named(name: str) -> Any:
    body = QuantumCircuit(2)
    body.cx(0, 1)
    gate = body.to_gate()
    gate.name = name
    return gate


def test_a_gate_named_barrier_is_split_as_a_gate() -> None:
    """Split replaced it with a real barrier: the gate vanished from every
    program and its remote operation from the manifest."""
    from quport.compiler import compile_distributed
    from quport.protocol import verify_distributed_program

    cfg = MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    arch = MultiQPUArchitecture(cfg)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.append(_cx_named("barrier"), [0, 2])

    program = split_into_qpus(mapped, arch)

    assert [op.name for op in program.remote_ops] == ["barrier"]
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.h(2)
    for _ in range(3):
        qc.cx(0, 1)
        qc.cx(2, 3)
    qc.append(_cx_named("barrier"), [1, 2])
    res = compile_distributed(qc, cfg, seed=0, strategy="balanced")
    assert verify_distributed_program(
        res.physical_circuit, res.local_routed, res.routed_remote_ops, arch
    )


def test_a_gate_named_store_compiles_as_a_gate() -> None:
    """It was refused as a classical store, so a valid OpenQASM 2 program
    defining ``gate store`` failed in compile-dist, ebits, optimal and migrate."""
    from qiskit import qasm2

    from quport.compiler import compile_distributed
    from quport.protocol import verify_distributed_program

    cfg = MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    try:
        qc = qasm2.loads(
            'OPENQASM 2.0;\ninclude "qelib1.inc";\ngate store a { x a; }\nqreg q[2];\n'
            "creg c[2];\nh q[0];\ncx q[0], q[1];\nstore q[1];\nmeasure q -> c;\n"
        )
    except IndexError:
        # Some Qiskit releases interpret every instruction named "store" as
        # Store, both when building a circuit and when parsing OpenQASM 2.
        probe = QuantumCircuit(1)
        try:
            probe.append(Instruction("store", 1, 0, []), [0])
        except IndexError:
            pytest.skip("this Qiskit release cannot represent a gate named store")
        raise

    res = compile_distributed(qc, cfg, seed=0, strategy="balanced")

    assert "store" not in res.basis_circuit.count_ops()
    assert verify_distributed_program(
        res.physical_circuit,
        res.local_routed,
        res.routed_remote_ops,
        MultiQPUArchitecture(cfg),
    )


@pytest.mark.parametrize("saved", [False, True])
def test_classical_only_control_store_runs_once_on_qpu_zero(
    tmp_path: Path, saved: bool
) -> None:
    from qiskit.circuit.classical import expr

    from quport.distributed import (
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    qc = QuantumCircuit(arch.n_phys, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        with qc.if_test((qc.clbits[0], 1)):
            qc.store(qc.clbits[1], expr.logic_not(qc.clbits[1]))
    with qc.if_test((qc.clbits[1], 1)):
        qc.x(3)

    program = split_into_qpus(qc, arch)
    assert [
        sum(item.operation.name == "if_else" and not item.qubits for item in local.data)
        for local in program.local_circuits.values()
    ] == [1, 0]
    locals_by_qpu = program.local_circuits
    if saved:
        pytest.importorskip("qiskit_qasm3_import")
        from quport.cli import _load_qasm_circuit

        paths = write_distributed_program(program, tmp_path)
        locals_by_qpu = {
            qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in locals_by_qpu
        }
    assert (
        reassemble_distributed_program(qc, locals_by_qpu, program.remote_ops, arch)
        == qc
    )


@pytest.mark.parametrize("remote", [False, True])
def test_owned_control_body_replays_ordered_stores(
    tmp_path: Path, remote: bool
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit.classical import expr

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    flags = ClassicalRegister(3, "flags")
    mapped = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), flags)
    mapped.measure(other, flags[0])
    with mapped.if_test((flags[0], True)):
        if remote:
            mapped.cx(other, 0)
        else:
            mapped.x(0)
        mapped.store(expr.index(flags, 1), expr.bit_xor(flags[0], flags[2]))
        mapped.measure(0, flags[2])
        mapped.store(flags[2], expr.logic_not(flags[1]))
    with mapped.if_test((flags[1], True)):
        mapped.h(other)

    program = split_into_qpus(mapped, arch)
    assert len(program.remote_ops) == int(remote)
    assert (
        reassemble_distributed_program(
            mapped, program.local_circuits, program.remote_ops, arch
        )
        == mapped
    )
    files = write_distributed_program(program, tmp_path / "bundle")
    records = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    manifest = [
        replace(op, params=record["params"], control=record["control"])
        for op, record in zip(program.remote_ops, records, strict=True)
    ]
    path = tmp_path / "mapped.qasm"
    source = qasm3_text(mapped)
    path.write_text(source, encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    programs = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    for reference in (mapped, loaded):
        merged = reassemble_distributed_program(reference, programs, manifest, arch)
        assert qasm3_text(merged) == source
    if remote:
        with pytest.raises(ValueError, match="different classical control"):
            reassemble_distributed_program(
                mapped,
                programs,
                [replace(manifest[0], control=None, source_operands=())],
                arch,
            )
    else:
        unexpected = programs[0].copy()
        unexpected.store(unexpected.clbits[1], False)
        with pytest.raises(ValueError, match="unexpected classical store"):
            reassemble_distributed_program(
                loaded, {**programs, 0: unexpected}, manifest, arch
            )

    store_path = path if remote else files["qpu_0"]
    original = store_path.read_text(encoding="utf-8")
    write = "flags[1] = flags[0] ^ flags[2];"
    measure = "flags[2] = measure q[0];"
    assert f"  {write}\n  {measure}" in original
    for changed in (
        original.replace("flags[0] ^ flags[2]", "flags[0] & flags[2]"),
        original.replace("flags[1] = flags[0]", "flags[2] = flags[0]"),
        original.replace(f"  {write}\n  {measure}", f"  {measure}\n  {write}"),
    ):
        store_path.write_text(changed, encoding="utf-8")
        changed_circuit = _load_qasm_circuit(store_path)
        with pytest.raises(
            ValueError,
            match="changed the classical effects|different classical control",
        ):
            if remote:
                reassemble_distributed_program(
                    changed_circuit, programs, manifest, arch
                )
            else:
                reassemble_distributed_program(
                    loaded, {**programs, 0: changed_circuit}, manifest, arch
                )


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("unsigned", [False, True])
@pytest.mark.parametrize("captured", [False, True])
def test_control_body_replays_local_variables(
    tmp_path: Path, remote: bool, unsigned: bool, captured: bool
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit.classical import expr, types

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    flags = ClassicalRegister(3, "flags")
    mapped = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), flags)
    mapped.measure(other, flags[0])
    with mapped.if_test((flags[0], True)):
        if unsigned:
            scratch = mapped.add_var("scratch", expr.Value(5, types.Uint(3)))
            mapped.add_var("alternate", expr.Value(0, types.Uint(3)))
            mapped.store(expr.index(scratch, 1), True)
            result = expr.index(scratch, 1)
        else:
            scratch = mapped.add_var("scratch", expr.logic_not(flags[2]))
            mapped.add_var("alternate", expr.lift(flags[2]))
            result = expr.logic_and(scratch, flags[0])
        with mapped.if_test(result):
            if captured and unsigned:
                with mapped.box():
                    mapped.store(scratch, expr.bit_not(scratch))
            elif captured:
                mapped.store(scratch, expr.logic_not(scratch))
            if remote:
                mapped.cx(other, 0)
            else:
                mapped.x(0)
        mapped.store(flags[1], result)
    with mapped.if_test((flags[1], True)):
        mapped.h(other)

    program = split_into_qpus(mapped, arch)
    assert len(program.remote_ops) == int(remote)
    assert (
        reassemble_distributed_program(
            mapped, program.local_circuits, program.remote_ops, arch
        )
        == mapped
    )
    files = write_distributed_program(program, tmp_path / "bundle")
    records = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    if remote and captured:
        (control,) = [
            child["control"]
            for child in records[0]["control"]["nested"]
            if child["control"].get("operation") == "if_else"
        ]
        if unsigned:
            control = control["nested"][0]["control"]
        (store,) = [
            child["control"]
            for child in control["nested"]
            if child["control"].get("operation") == "store"
        ]
        expected = {"type": "Uint", "width": 3} if unsigned else {"type": "Bool"}
        assert store["lvalue"] == expected | {
            "kind": "local-var",
            "slot": 0,
            "depth": 2 if unsigned else 1,
        }
    manifest = [
        replace(op, params=record["params"], control=record["control"])
        for op, record in zip(program.remote_ops, records, strict=True)
    ]
    path = tmp_path / "mapped.qasm"
    source = qasm3_text(mapped)
    path.write_text(source, encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    programs = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    for reference in (mapped, loaded):
        merged = reassemble_distributed_program(reference, programs, manifest, arch)
        assert qasm3_text(merged) == source

    store_path = path if remote else files["qpu_0"]
    original = store_path.read_text(encoding="utf-8")
    if captured:
        operator = "~" if unsigned else "!"
        changed = original.replace(
            f"scratch = {operator}scratch", f"scratch = {operator}alternate"
        )
    else:
        changed = original.replace("flags[1] = scratch", "flags[1] = alternate")
    assert changed != original
    store_path.write_text(changed, encoding="utf-8")
    altered = _load_qasm_circuit(store_path)
    with pytest.raises(
        ValueError, match="changed the classical effects|different classical control"
    ):
        if remote:
            reassemble_distributed_program(altered, programs, manifest, arch)
        else:
            reassemble_distributed_program(
                loaded, {**programs, 0: altered}, manifest, arch
            )


@pytest.mark.parametrize("capture", [False, True])
def test_distributed_local_variables_require_an_owned_scope(capture: bool) -> None:
    from qiskit.circuit import BoxOp
    from qiskit.circuit.classical import expr, types

    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys, 1)
    if capture:
        body = QuantumCircuit(1, 1)
        variable = expr.Var.new("scratch", types.Bool())
        body.add_uninitialized_var(variable)
        with body.box():
            body.store(body.clbits[0], variable)
            body.x(0)
        body.store(variable, False)
        mapped.if_test((mapped.clbits[0], True), body, [0], [0])
        diagnostic = "captured classical variables to be initialized"
    else:
        body = QuantumCircuit(1)
        variable = expr.Var.new("scratch", types.Bool())
        body.add_uninitialized_var(variable)
        with body.if_test(variable):
            body.x(0)
        mapped.append(BoxOp(body), [0])
        diagnostic = "with an executed store"
    with pytest.raises(ValueError, match=diagnostic):
        split_into_qpus(mapped, arch)


@pytest.mark.parametrize("owner", ["wireless", "local", "remote"])
@pytest.mark.parametrize("unsigned", [False, True])
def test_saved_bundle_replays_scoped_variables_without_external_bits(
    tmp_path: Path, owner: str, unsigned: bool
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit.classical import expr, types

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys)
    with mapped.box():
        if unsigned:
            scratch = mapped.add_var("scratch", expr.Value(1, types.Uint(3)))
            test = expr.equal(scratch, expr.Value(1, types.Uint(3)))
            updated = expr.bit_not(scratch)
        else:
            scratch = mapped.add_var("scratch", True)
            test = scratch
            updated = expr.logic_not(scratch)
        with mapped.if_test(test):
            mapped.store(scratch, updated)
            if owner == "remote":
                mapped.cx(0, other)
            elif owner == "local":
                mapped.x(0)

    program = split_into_qpus(mapped, arch)
    assert len(program.remote_ops) == int(owner == "remote")
    assert (
        reassemble_distributed_program(
            mapped, program.local_circuits, program.remote_ops, arch
        )
        == mapped
    )
    files = write_distributed_program(program, tmp_path / "bundle")
    records = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    manifest = [
        replace(op, params=record["params"], control=record["control"])
        for op, record in zip(program.remote_ops, records, strict=True)
    ]
    path = tmp_path / "mapped.qasm"
    text = qasm3_text(mapped)
    path.write_text(text, encoding="utf-8")
    programs = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in range(2)}
    saved = _load_qasm_circuit(path)
    for reference in (mapped, saved):
        merged = reassemble_distributed_program(reference, programs, manifest, arch)
        assert qasm3_text(merged) == text

    target = path if owner == "remote" else files["qpu_0"]
    original = target.read_text(encoding="utf-8")
    changed = original.replace(
        "scratch = 1;" if unsigned else "scratch = true;",
        "scratch = 2;" if unsigned else "scratch = false;",
    )
    assert changed != original
    target.write_text(changed, encoding="utf-8")
    altered = _load_qasm_circuit(target)
    with pytest.raises(
        ValueError, match="different classical control|scoped classical store"
    ):
        if owner == "remote":
            reassemble_distributed_program(altered, programs, manifest, arch)
        else:
            reassemble_distributed_program(
                saved, {**programs, 0: altered}, manifest, arch
            )


def test_scoped_variable_replay_matches_physical_wires_and_overlap_order() -> None:
    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys)
    for wire, initial in ((0, True), (1, True), (0, False)):
        with mapped.box():
            scratch = mapped.add_var("scratch", initial)
            with mapped.if_test(scratch):
                mapped.x(wire)
    program = split_into_qpus(mapped, arch)
    source = program.local_circuits[0]
    reordered = source.copy_empty_like()
    reordered.data = [source.data[index] for index in (1, 0, 2)]
    locals_by_qpu = {**program.local_circuits, 0: reordered}
    assert reassemble_distributed_program(mapped, locals_by_qpu, [], arch) == reordered

    reordered.data = [source.data[index] for index in (2, 1, 0)]
    with pytest.raises(ValueError, match="scoped classical store"):
        reassemble_distributed_program(mapped, locals_by_qpu, [], arch)
    reordered.data = [
        source.data[0].replace(qubits=(source.qubits[1],)),
        source.data[1],
        source.data[2],
    ]
    with pytest.raises(ValueError, match="scoped classical store"):
        reassemble_distributed_program(mapped, locals_by_qpu, [], arch)
    reordered.data = list(source.data) + [source.data[0]]
    with pytest.raises(ValueError, match="unexpected classical store"):
        reassemble_distributed_program(mapped, locals_by_qpu, [], arch)
    reordered.data = list(source.data)[1:]
    with pytest.raises(ValueError, match="scoped classical store"):
        reassemble_distributed_program(mapped, locals_by_qpu, [], arch)


@pytest.mark.parametrize(
    ("shared_wire", "move_after"), [(True, False), (True, True), (False, True)]
)
def test_scoped_store_replay_keeps_order_on_remote_operands(
    tmp_path: Path, shared_wire: bool, move_after: bool
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    first, second = arch.block_of_qpu(1).compute
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, first)
    with mapped.box():
        private = mapped.add_var("private", True)
        with mapped.if_test(private):
            mapped.x(0)
    mapped.cx(0 if shared_wire else 1, second)

    program = split_into_qpus(mapped, arch)
    assert (
        reassemble_distributed_program(
            mapped, program.local_circuits, program.remote_ops, arch
        )
        == mapped
    )
    local = program.local_circuits[0]
    left, scoped, right = tuple(local.data)
    if not shared_wire:
        # The second marker borrows wire zero only to follow the first marker.
        assert right.qubits == (local.qubits[1], local.qubits[0])
    reordered = local.copy_empty_like()
    reordered.data = [left, right, scoped] if move_after else [scoped, left, right]
    modified = replace(program, local_circuits={**program.local_circuits, 0: reordered})
    files = write_distributed_program(modified, tmp_path / "bundle")
    records = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    manifest = [
        replace(op, params=record["params"])
        for op, record in zip(program.remote_ops, records, strict=True)
    ]
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    saved = _load_qasm_circuit(path)
    saved_programs = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in range(2)}
    for reference, programs in (
        (mapped, modified.local_circuits),
        (saved, saved_programs),
    ):
        if shared_wire:
            with pytest.raises(
                ValueError, match="scoped classical store across a remote marker"
            ):
                reassemble_distributed_program(reference, programs, manifest, arch)
        else:
            merged = reassemble_distributed_program(reference, programs, manifest, arch)
            assert [item.operation.name for item in merged.data] == ["cx", "cx", "box"]


@pytest.mark.parametrize("gate", ["h", "sxdg", "x", "namesake"])
def test_isolated_store_replay_checks_active_clifford_order(
    tmp_path: Path, gate: str
) -> None:
    from dataclasses import replace

    from qiskit.circuit import Gate
    from qiskit.circuit.library import SXdgGate, XGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(1, 1)
    mapped = QuantumCircuit(arch.n_phys)
    branch_gate = SXdgGate() if gate == "sxdg" else XGate()
    with mapped.box():
        private = mapped.add_var("private", True)
        with mapped.if_test(private):
            mapped.append(branch_gate, [0])
    if gate == "namesake":
        ordinary = QuantumCircuit(1)
        ordinary.x(0)
        authored = Gate("h", 1, [])
        authored.definition = ordinary
        mapped.append(authored, [0])
    else:
        getattr(mapped, "z" if gate == "sxdg" else gate)(0)

    executed = QuantumCircuit(1)
    executed.append(branch_gate, [0])
    executed.append(mapped.data[-1].operation, [0])
    moved = QuantumCircuit(1)
    moved.append(mapped.data[-1].operation, [0])
    moved.append(branch_gate, [0])
    equivalent = Operator(executed).equiv(Operator(moved))
    assert equivalent == (gate in {"x", "namesake"})

    program = split_into_qpus(mapped, arch)
    assert (
        reassemble_distributed_program(mapped, program.local_circuits, [], arch)
        == mapped
    )
    local = program.local_circuits[0]
    reordered = local.copy_empty_like()
    reordered.data = list(reversed(local.data))
    modified = replace(program, local_circuits={0: reordered})
    files = write_distributed_program(modified, tmp_path / "bundle")
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    saved = _load_qasm_circuit(path)
    saved_local = _load_qasm_circuit(files["qpu_0"])
    for reference, local_program in ((mapped, reordered), (saved, saved_local)):
        if equivalent:
            merged = reassemble_distributed_program(
                reference, {0: local_program}, [], arch
            )
            assert merged.data[-1].operation.name == "box"
        else:
            with pytest.raises(
                ValueError, match="changed the isolated Clifford action"
            ):
                reassemble_distributed_program(reference, {0: local_program}, [], arch)


@pytest.mark.parametrize("exact_basis", [False, True])
def test_isolated_store_replay_matches_real_compiled_one_wire_actions(
    tmp_path: Path, exact_basis: bool
) -> None:
    from qiskit.circuit import BoxOp
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        _route_keeping_order,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    mapped = QuantumCircuit(2)
    with mapped.box():
        private = mapped.add_var("private", True)
        with mapped.if_test(private):
            mapped.x(0)
    mapped.h(0)
    mapped.y(1)
    program = split_into_qpus(mapped, arch)
    routed = _route_keeping_order(
        program.local_circuits[0],
        initial_layout=[1, 0],
        basis_gates=(
            ["s", "sx", "x", "y", "cx"] if exact_basis else ["rz", "sx", "x", "cx"]
        ),
        coupling_map=arch.build_intra_coupling_map(0),
        optimization_level=3,
        seed_transpiler=0,
    )
    placed = routed.qubits[1]
    names = [item.operation.name for item in routed.data if placed in item.qubits]
    assert names[0] == "box" and len(names) > 1
    if exact_basis:
        assert set(names[1:]) <= {"s", "sx", "x", "y"}
    else:
        assert "rz" in names
    files = write_distributed_program(
        DistributedProgram({0: routed}, []), tmp_path / "bundle"
    )
    saved = _load_qasm_circuit(files["qpu_0"])

    expected = QuantumCircuit(2)
    expected.x(0)
    expected.h(0)
    expected.y(1)
    for local in (routed, saved):
        merged = reassemble_distributed_program(
            mapped, {0: local}, [], arch, restore_layout=True
        )
        decoded = QuantumCircuit(2, global_phase=merged.global_phase)
        for item in merged.data:
            wires = [merged.find_bit(qubit).index for qubit in item.qubits]
            if isinstance(item.operation, BoxOp):
                (body,) = item.operation.blocks
                assert body.data[0].operation.rvalue.value
                branch = body.data[1].operation.blocks[0]
                decoded.global_phase += body.global_phase + branch.global_phase
                for active in branch.data:
                    decoded.append(active.operation, wires)
            else:
                decoded.append(item.operation, wires)
        assert Operator(decoded).equiv(Operator(expected))

    if exact_basis:
        mutant = routed.copy_empty_like()
        mutant._layout = routed.layout
        mutant.data = sorted(
            routed.data, key=lambda item: isinstance(item.operation, BoxOp)
        )
        with pytest.raises(ValueError, match="changed the isolated Clifford action"):
            reassemble_distributed_program(
                mapped, {0: mutant}, [], arch, restore_layout=True
            )


@pytest.mark.parametrize("terminal", [False, True])
def test_routed_scoped_stores_require_proven_placement(
    tmp_path: Path, terminal: bool
) -> None:
    from numpy.testing import assert_allclose
    from qiskit import __version__ as qiskit_version
    from qiskit.circuit import BoxOp
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        _local_routing_permutation,
        _route_local_program,
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    cfg = MultiQPUConfig(
        n_qpus=1, compute_qubits_per_qpu=4, comm_qubits_per_qpu=0, intra_topology="line"
    )
    arch = MultiQPUArchitecture(cfg)
    mapped = QuantumCircuit(4)
    mapped.cx(0, 3)
    for wire, initial in ((0, True), (3, False)):
        with mapped.box():
            scratch = mapped.add_var("scratch", initial)
            with mapped.if_test(scratch):
                mapped.x(wire)
    if not terminal:
        mapped.cx(0, 3)

    program = split_into_qpus(mapped, arch)
    native_input = program.local_circuits[0]
    input_position = {qubit: index for index, qubit in enumerate(native_input.qubits)}
    remainder = []
    if qiskit_version.startswith("2.0."):
        # The legacy SABRE pass panics when a lexical box follows a needed
        # swap. Route the actual prefix and place the suffix using its layout.
        remainder = list(native_input.data)[1:]
        prefix = native_input.copy_empty_like()
        prefix.append(native_input.data[0])
        native_input = prefix
    routed = _route_local_program(
        native_input,
        arch.build_intra_coupling_map(0),
        list(range(4)),
        basis_gates=list(cfg.basis_gates),
        optimization_level=0,
        layout_method="trivial",
        routing_method="sabre",
        seed_transpiler=0,
    )
    if remainder:
        assert routed.layout is not None
        ending = routed.layout.final_index_layout()
        for item in remainder:
            routed.append(
                item.replace(
                    qubits=[
                        routed.qubits[ending[input_position[qubit]]]
                        for qubit in item.qubits
                    ]
                )
            )
    assert sorted(
        routed.find_bit(item.qubits[0]).index
        for item in routed.data
        if isinstance(item.operation, BoxOp)
    ) != [0, 3]
    routed_by_qpu = {0: routed}
    permutation = _local_routing_permutation(routed_by_qpu, arch)
    saved_files = write_distributed_program(
        DistributedProgram(routed_by_qpu, []), tmp_path / "bundle"
    )
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(mapped), encoding="utf-8")
    saved = _load_qasm_circuit(mapped_path)
    saved_by_qpu = {0: _load_qasm_circuit(saved_files["qpu_0"])}

    expected = QuantumCircuit(4)
    expected.cx(0, 3)
    expected.x(0)
    for reference, local in ((mapped, routed_by_qpu), (saved, saved_by_qpu)):
        if not terminal:
            with pytest.raises(ValueError, match="scoped classical store"):
                reassemble_distributed_program(
                    reference,
                    local,
                    [],
                    arch,
                    restore_layout=True,
                    routing_permutation=permutation,
                )
            continue
        merged = reassemble_distributed_program(
            reference,
            local,
            [],
            arch,
            restore_layout=True,
            routing_permutation=permutation,
        )
        decoded = QuantumCircuit(4)
        for item in merged.data:
            wires = [merged.find_bit(qubit).index for qubit in item.qubits]
            if isinstance(item.operation, BoxOp):
                (body,) = item.operation.blocks
                if body.data[0].operation.rvalue.value:
                    decoded.x(wires[0])
            else:
                decoded.append(item.operation, wires)
        assert_allclose(Operator(decoded).data, Operator(expected).data, atol=1e-15)


@pytest.mark.parametrize(
    ("scope", "width", "high_bit"),
    [("if_test", 65, 64), ("while_loop", 65, 65), ("if_test", 130, 129)],
)
def test_saved_remote_manifest_checks_wide_legacy_conditions_exactly(
    tmp_path: Path, scope: str, width: int, high_bit: int
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys, width)
    value = (1 << high_bit) + 1
    with getattr(mapped, scope)((mapped.cregs[0], value)):
        mapped.cx(0, other)
    program = split_into_qpus(mapped, arch)
    (remote,) = program.remote_ops
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    condition = record["control"]["condition"]
    assert condition["right"] == {
        "kind": "value",
        "type": "Uint",
        "width": max(width, high_bit + 1),
        "value": value,
    }
    assert type(condition["right"]["value"]) is int
    if high_bit >= width:
        assert condition["left"]["kind"] == "cast"
        assert condition["left"]["width"] == high_bit + 1
    manifest = [replace(remote, params=record["params"], control=record["control"])]
    path = tmp_path / "mapped.qasm"
    source = qasm3_text(mapped)
    assert str(value) in source
    path.write_text(source, encoding="utf-8")
    saved = _load_qasm_circuit(path)
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in range(2)}
    for reference in (mapped, saved):
        merged = reassemble_distributed_program(reference, local, manifest, arch)
        assert qasm3_text(merged) == source

    path.write_text(source.replace(str(value), str(value - 1)), encoding="utf-8")
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(_load_qasm_circuit(path), local, manifest, arch)


@pytest.mark.parametrize("width", [65, 130])
@pytest.mark.parametrize("remote_store", [False, True])
def test_saved_register_stores_match_exact_wide_literals(
    tmp_path: Path, width: int, remote_store: bool
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit import IfElseOp, Store
    from qiskit.circuit.classical import expr, types

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    source = QuantumCircuit(arch.n_phys, width)
    # This exact wide integer also fits binary64 on SDKs that store it there.
    value = (1 << (width - 1)) | (1 << (width - 53))
    register = source.cregs[0]
    literal = expr.Value(value, types.Uint(width))
    assert int(literal.value) == value
    source.x(0)
    if not remote_store:
        source.store(register, literal)
    with source.if_test((source.clbits[0], False)):
        source.cx(0, other)
        if remote_store:
            source.store(register, literal)

    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(source), encoding="utf-8")
    mapped = _load_qasm_circuit(mapped_path)
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}

    def decoded_value(node: expr.Expr) -> int:
        if isinstance(node, expr.Value):
            return int(node.value)
        assert isinstance(node, expr.Binary)
        left = decoded_value(node.left)
        right = decoded_value(node.right)
        if node.op is expr.Binary.Op.SHIFT_LEFT:
            return left << right
        assert node.op is expr.Binary.Op.BIT_OR
        return left | right

    for reference in (source, mapped):
        restored = reassemble_distributed_program(reference, local, [manifest], arch)
        scope = restored
        if remote_store:
            (conditional,) = (
                item.operation
                for item in restored.data
                if isinstance(item.operation, IfElseOp)
            )
            scope = conditional.blocks[0]
        (store,) = (
            item.operation for item in scope.data if isinstance(item.operation, Store)
        )
        assert decoded_value(store.rvalue) == value

    path = mapped_path if remote_store else files["qpu_0"]
    original = path.read_text(encoding="utf-8")
    assignment = f"c = {value};"
    assert assignment in original
    path.write_text(original.replace(assignment, f"c = {value + 1};"), encoding="utf-8")
    edited = _load_qasm_circuit(path)
    with pytest.raises(
        ValueError, match="different classical control|classical effects.*store"
    ):
        reassemble_distributed_program(
            edited if remote_store else source,
            local if remote_store else {**local, 0: edited},
            [manifest],
            arch,
        )


@pytest.mark.parametrize("width", [65, 1101])
@pytest.mark.parametrize("remote", [False, True])
def test_saved_lexical_stores_match_exact_wide_literals(
    tmp_path: Path, width: int, remote: bool
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit.classical import expr, types

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    source = QuantumCircuit(arch.n_phys, 1)
    value = (1 << 64) + (1 << 12)
    source.x(other)
    source.measure(other, 0)
    with source.if_test((source.clbits[0], True)):
        scratch = source.add_var("scratch", expr.Value(value, types.Uint(width)))
        source.store(source.clbits[0], expr.index(scratch, 12))
        source.x(0)
        if remote:
            source.cx(0, other)
    if not remote:
        with source.if_test((source.clbits[0], True)):
            source.cx(0, other)

    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(source), encoding="utf-8")
    mapped = _load_qasm_circuit(mapped_path)
    locals_by_qpu = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    for reference in (source, mapped):
        restored = reassemble_distributed_program(
            reference, locals_by_qpu, [manifest], arch
        )
        assert _instruction_trace(restored) == _instruction_trace(mapped)

    path = mapped_path if remote else files["qpu_0"]
    exported = path.read_text(encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(reloaded), encoding="utf-8")
    resaved = _load_qasm_circuit(path)
    reassemble_distributed_program(
        resaved if remote else source,
        locals_by_qpu if remote else {**locals_by_qpu, 0: resaved},
        [manifest],
        arch,
    )

    # The adjacent value clears the bit that the scope copies into c[0].
    initializer = f"scratch = {value};"
    assert initializer in exported
    path.write_text(
        exported.replace(initializer, f"scratch = {value - 1};"), encoding="utf-8"
    )
    altered = _load_qasm_circuit(path)
    with pytest.raises(
        ValueError, match="different classical control|classical effects.*store"
    ):
        reassemble_distributed_program(
            altered if remote else source,
            locals_by_qpu if remote else {**locals_by_qpu, 0: altered},
            [manifest],
            arch,
        )


@pytest.mark.parametrize("markers", ["preceding", "following", "both", "blocked"])
def test_intermediate_remote_marker_proves_routed_scoped_store_wire(
    tmp_path: Path, markers: str
) -> None:
    from dataclasses import replace

    from qiskit import __version__ as qiskit_version
    from qiskit.circuit import BoxOp
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        _QASM_ROUTING_LAYOUT,
        _hold_cross_qpu_order,
        _local_routing_permutation,
        _release_order_barriers,
        _route_local_program,
        qasm3_text,
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
        remote_barrier_label,
        write_distributed_program,
    )

    cfg = MultiQPUConfig(
        n_qpus=2, compute_qubits_per_qpu=3, comm_qubits_per_qpu=1, intra_topology="line"
    )
    arch = MultiQPUArchitecture(cfg)
    first, last = 0, 3
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(first, last)
    if markers in ("preceding", "both"):
        mapped.ccx(first, last, other)
    for wire in (first, last):
        with mapped.box():
            flag = mapped.add_var("flag", True)
            with mapped.if_test(flag):
                if wire == first:
                    mapped.z(wire)
                else:
                    mapped.x(wire)
    if markers == "blocked":
        mapped.swap(first, last)
    if markers != "preceding":
        mapped.ccx(first, last, other)
    mapped.cx(first, last)

    program = split_into_qpus(mapped, arch)
    routed = {}
    for qpu, (local, tie_label) in _hold_cross_qpu_order(program, mapped, arch).items():
        native_input = local
        remainder = []
        if qpu == 0 and qiskit_version.startswith("2.0."):
            # Legacy SABRE cannot move a lexical Box. The prefix still
            # supplies a real native permutation and a routed marker.
            first_box = next(
                index
                for index, item in enumerate(local.data)
                if isinstance(item.operation, BoxOp)
            )
            remainder = list(local.data)[first_box:]
            native_input = local.copy_empty_like()
            native_input.data = local.data[:first_box]
        block = arch.block_of_qpu(qpu)
        result = _route_local_program(
            native_input,
            arch.build_intra_coupling_map(qpu),
            block.compute + block.comm,
            order_label=tie_label,
            basis_gates=list(cfg.basis_gates),
            optimization_level=0,
            layout_method="trivial",
            routing_method="sabre",
            seed_transpiler=0,
        )
        if remainder:
            assert result.layout is not None
            ending = result.layout.final_index_layout()
            for item in remainder:
                result.append(
                    item.replace(
                        qubits=[
                            result.qubits[ending[local.find_bit(bit).index]]
                            for bit in item.qubits
                        ]
                    )
                )
        routed[qpu] = _release_order_barriers(result, tie_label)

    remote_ops = remap_remote_ops_to_routed(program.remote_ops, routed)
    remote = remote_ops[-1]
    permutation = _local_routing_permutation(routed, arch)
    files = write_distributed_program(
        DistributedProgram(routed, remote_ops), tmp_path / "bundle"
    )
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(mapped), encoding="utf-8")
    saved = _load_qasm_circuit(mapped_path)
    saved_programs = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in routed}
    if markers == "blocked":
        assert {
            routed[0].find_bit(item.qubits[0]).index
            for item in routed[0].data
            if isinstance(item.operation, BoxOp)
        } != {first, last}
        for reference, programs in ((mapped, routed), (saved, saved_programs)):
            with pytest.raises(ValueError, match="scoped classical store"):
                reassemble_distributed_program(
                    reference,
                    programs,
                    remote_ops,
                    arch,
                    restore_layout=True,
                    routing_permutation=permutation,
                )
        return

    def decode(circuit: QuantumCircuit) -> Operator:
        unfolded = QuantumCircuit(circuit.num_qubits, global_phase=circuit.global_phase)
        for item in circuit.data:
            wires = [circuit.find_bit(qubit).index for qubit in item.qubits]
            if isinstance(item.operation, BoxOp):
                (body,) = item.operation.blocks
                assert body.data[0].operation.rvalue.value
                branch = body.data[1].operation.blocks[0]
                unfolded.global_phase += body.global_phase + branch.global_phase
                for active in branch.data:
                    unfolded.append(active.operation, wires)
            else:
                unfolded.append(item.operation, wires)
        return Operator(unfolded)

    expected = decode(mapped)
    for reference, programs in ((mapped, routed), (saved, saved_programs)):
        merged = reassemble_distributed_program(
            reference,
            programs,
            remote_ops,
            arch,
            restore_layout=True,
            routing_permutation=permutation,
        )
        assert decode(merged).equiv(expected)
    merged = reassemble_distributed_program(
        saved, saved_programs, remote_ops, arch, restore_layout=True
    )
    assert decode(merged).equiv(expected)

    legacy_programs = {}
    for qpu in routed:
        source = files[f"qpu_{qpu}"].read_text(encoding="utf-8")
        without_layout = "".join(
            line
            for line in source.splitlines(keepends=True)
            if not line.startswith(_QASM_ROUTING_LAYOUT)
        )
        legacy_path = tmp_path / f"legacy_qpu_{qpu}.qasm"
        legacy_path.write_text(without_layout, encoding="utf-8")
        legacy_programs[qpu] = _load_qasm_circuit(legacy_path)
    with pytest.raises(ValueError, match="needs a final routing layout"):
        reassemble_distributed_program(
            saved, legacy_programs, remote_ops, arch, restore_layout=True
        )
    wrong_endpoint = next(
        qubit for qubit in arch.block_of_qpu(0).compute if qubit != remote.q0_phys
    )
    with pytest.raises(ValueError, match="names q0_phys"):
        reassemble_distributed_program(
            mapped,
            routed,
            [*remote_ops[:-1], replace(remote, q0_phys=wrong_endpoint)],
            arch,
        )

    local = routed[0]
    shifted, physical = next(
        (source, placed)
        for source, (_, placed) in zip(
            (first, last, other), remote.operands, strict=True
        )
        if source != placed
    )
    shifted_box = next(
        index
        for index, item in enumerate(local.data)
        if isinstance(item.operation, BoxOp)
        and item.qubits == (local.qubits[physical],)
    )
    items = list(local.data)
    box = items[shifted_box]
    mutant = local.copy_empty_like()
    mutant._layout = local.layout
    mutant.data = [
        box.replace(qubits=(local.qubits[shifted],)) if index == shifted_box else item
        for index, item in enumerate(items)
    ]
    with pytest.raises(ValueError, match="scoped classical store"):
        reassemble_distributed_program(mapped, {**routed, 0: mutant}, remote_ops, arch)
    mutant.data = items[:shifted_box] + items[shifted_box + 1 :] + [box]
    with pytest.raises(ValueError, match="scoped classical store"):
        reassemble_distributed_program(mapped, {**routed, 0: mutant}, remote_ops, arch)

    if markers == "both":
        marker_label = remote_barrier_label(len(remote_ops) - 1)
        end = next(
            index
            for index, item in enumerate(items)
            if item.operation.label == marker_label
        )
        marker = items[end]
        mutant.data = (
            items[:end]
            + [marker.replace(qubits=marker.qubits[::-1])]
            + items[end + 1 :]
        )
        programs = {**routed, 0: mutant}
        conflicting = remap_remote_ops_to_routed(program.remote_ops, programs)
        with pytest.raises(ValueError, match="remote marker placements disagree"):
            reassemble_distributed_program(mapped, programs, conflicting, arch)
        written = write_distributed_program(
            DistributedProgram(programs, conflicting), tmp_path / "conflict"
        )
        conflicting_saved = {
            qpu: _load_qasm_circuit(written[f"qpu_{qpu}"]) for qpu in programs
        }
        with pytest.raises(ValueError, match="remote marker placements disagree"):
            reassemble_distributed_program(saved, conflicting_saved, conflicting, arch)


@pytest.mark.parametrize("remote", [False, True])
def test_saved_local_variable_allows_an_inert_loop_exit_capture(
    tmp_path: Path, remote: bool
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    other = arch.block_of_qpu(1).compute[0]
    flags = ClassicalRegister(2, "flags")
    mapped = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), flags)
    mapped.measure(other, flags[0])
    with mapped.for_loop(range(2)):
        scratch = mapped.add_var("scratch", False)
        with mapped.if_test((flags[0], True)):
            mapped.break_loop()
        mapped.store(scratch, True)
        mapped.store(flags[1], scratch)
        if remote:
            mapped.cx(0, other)
        else:
            mapped.x(0)
    with mapped.if_test((flags[1], True)):
        mapped.x(arch.block_of_qpu(1).compute[1])

    program = split_into_qpus(mapped, arch)
    assert len(program.remote_ops) == int(remote)
    files = write_distributed_program(program, tmp_path / "bundle")
    records = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    manifest = [
        replace(op, params=record["params"], control=record["control"])
        for op, record in zip(program.remote_ops, records, strict=True)
    ]
    path = tmp_path / "mapped.qasm"
    source = qasm3_text(mapped)
    path.write_text(source, encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in range(2)}
    merged = reassemble_distributed_program(loaded, local, manifest, arch)
    (loop,) = merged.data[1].operation.blocks
    (local_var,) = loop.iter_declared_vars()
    (jump_branch,) = loop.data[1].operation.blocks
    assert list(jump_branch.iter_captured_vars()) == [local_var]
    assert [item.operation.name for item in jump_branch.data] == ["break_loop"]
    assert loop.data[3].operation.rvalue == local_var

    changed = source.replace("    break;", "    flags[1] = scratch;\n    break;")
    assert changed != source
    path.write_text(changed, encoding="utf-8")
    with pytest.raises(
        ValueError, match="changed the classical effects|different classical control"
    ):
        reassemble_distributed_program(_load_qasm_circuit(path), local, manifest, arch)


@pytest.mark.parametrize(
    "kind", ["if", "else", "else-store", "switch", "while", "dynamic"]
)
@pytest.mark.parametrize("effect", ["measure", "store"])
@pytest.mark.parametrize("reload", [False, True])
def test_local_replay_ignores_classical_accesses_in_unreachable_arms(
    tmp_path: Path, kind: str, effect: str, reload: bool
) -> None:
    from qiskit.circuit import ControlFlowOp
    from qiskit.circuit.classical import expr

    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 2)
    mapped.measure(other, 0)

    def classical_work() -> None:
        if effect == "measure":
            mapped.measure(0, 0)
        else:
            mapped.store(mapped.clbits[0], True)
        mapped.x(0)

    if kind == "switch":
        with mapped.switch(expr.lift(2)) as case:
            with case(1):
                classical_work()
    elif kind == "while":
        with mapped.while_loop(expr.lift(False)):
            classical_work()
    else:
        predicate = (
            expr.lift(mapped.clbits[0]) if kind == "dynamic" else expr.logic_not(True)
        )
        with mapped.if_test(predicate) as otherwise:
            classical_work()
        if kind in ("else", "else-store"):
            with otherwise:
                if kind == "else-store":
                    mapped.store(mapped.clbits[1], True)
                mapped.z(0)
    mapped.x(other)
    mapped.measure(other, 0)

    program = split_into_qpus(mapped, arch)
    original = program.local_circuits[0]
    (item,) = original.data
    blocks = list(item.operation.blocks)
    blocks[0] = blocks[0].copy_empty_like()
    blocks[0].x(0)
    edited = original.copy_empty_like()
    edited.append(item.operation.replace_blocks(blocks), item.qubits, item.clbits)
    local = {**program.local_circuits, 0: edited}
    changed = None
    if kind == "else-store":
        live = blocks[1]
        lvalue = live.data[0].operation.lvalue
        wrong = live.copy_empty_like()
        wrong.store(lvalue, False)
        wrong.z(0)
        changed = original.copy_empty_like()
        changed.append(
            item.operation.replace_blocks([blocks[0], wrong]), item.qubits, item.clbits
        )

    if reload:
        pytest.importorskip("qiskit_qasm3_import")
        from quport.cli import _load_qasm_circuit

        def reload_circuit(circuit: QuantumCircuit, name: str) -> QuantumCircuit:
            path = tmp_path / f"{name}.qasm"
            path.write_text(qasm3_text(circuit), encoding="utf-8")
            return _load_qasm_circuit(path)

        mapped = reload_circuit(mapped, "mapped")
        local = {
            qpu: reload_circuit(circuit, f"qpu_{qpu}") for qpu, circuit in local.items()
        }
        if changed is not None:
            changed = reload_circuit(changed, "changed")

    if kind == "dynamic":
        with pytest.raises(
            ValueError, match="different classical|changed the classical"
        ):
            reassemble_distributed_program(mapped, local, [], arch)
        return

    merged = reassemble_distributed_program(mapped, local, [], arch)
    (retained,) = [
        item.operation
        for item in merged.data
        if isinstance(item.operation, ControlFlowOp)
    ]
    assert [item.operation.name for item in retained.blocks[0].data] == ["x"]
    if kind in ("else", "else-store"):
        expected = ["store", "z"] if kind == "else-store" else ["z"]
        assert [item.operation.name for item in retained.blocks[1].data] == expected
    assert [
        item.operation.name
        for item in merged.data
        if any(merged.find_bit(qubit).index == other for qubit in item.qubits)
    ] == ["measure", "x", "measure"]
    if changed is not None:
        with pytest.raises(ValueError, match="changed the classical effects"):
            reassemble_distributed_program(mapped, {**local, 0: changed}, [], arch)


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
@pytest.mark.parametrize("while_loop", [False, True])
@pytest.mark.parametrize("gate_tail", [False, True])
def test_replay_ignores_terminal_work_after_unconditional_loop_exit(
    tmp_path: Path, remote: bool, jump: str, while_loop: bool, gate_tail: bool
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    other = arch.block_of_qpu(1).compute[0]
    flags = ClassicalRegister(3, "flags")
    mapped = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), flags)
    mapped.measure(other, flags[0])
    loop = (
        mapped.while_loop((flags[0], True)) if while_loop else mapped.for_loop(range(2))
    )
    with loop:
        scratch = mapped.add_var("scratch", False)
        mapped.store(flags[0], scratch)
        if remote:
            mapped.cx(0, other)
        else:
            mapped.x(0)
        getattr(mapped, jump)()
        mapped.store(scratch, True)
        if gate_tail:
            mapped.z(0)
        mapped.store(flags[1], scratch)
    mapped.measure(other, flags[0])

    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    records = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert len(records) == int(remote)
    manifests = [
        [
            replace(op, params=record["params"], control=record["control"])
            for op, record in zip(program.remote_ops, records, strict=True)
        ]
    ]
    if remote:
        (saved,) = manifests[0]
        assert saved.control is not None
        assert saved.control["classical_accesses"] == [0]
        # Older bundles also counted the syntactic access after the jump.
        manifests.append(
            [replace(saved, control=saved.control | {"classical_accesses": [0, 1]})]
        )
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in range(2)}
    expected = ["store", "store", "cx" if remote else "x", jump]
    dead = ["store", "z", "store"] if gate_tail else ["store", "store"]
    assert [
        item.operation.name for item in loaded.data[1].operation.blocks[0].data
    ] == expected
    for manifest in manifests:
        for reference in (mapped, loaded):
            merged = reassemble_distributed_program(reference, local, manifest, arch)
            (body,) = merged.data[1].operation.blocks
            names = [item.operation.name for item in body.data]
            assert names == (
                [*expected, *dead] if remote and reference is mapped else expected
            )
            assert body.data[1].operation.rvalue == next(
                iter(body.iter_declared_vars())
            )
    if remote:
        extra = replace(saved, control=saved.control | {"classical_accesses": [0, 2]})
        with pytest.raises(ValueError, match="different classical control"):
            reassemble_distributed_program(loaded, local, [extra], arch)

    target = path if remote else files["qpu_0"]
    original = target.read_text(encoding="utf-8")
    assert "scratch = false;" in original
    target.write_text(
        original.replace("scratch = false;", "scratch = true;"), encoding="utf-8"
    )
    changed = _load_qasm_circuit(target)
    with pytest.raises(
        ValueError, match="changed the classical effects|different classical control"
    ):
        if remote:
            reassemble_distributed_program(changed, local, manifests[-1], arch)
        else:
            reassemble_distributed_program(loaded, {**local, 0: changed}, [], arch)
    if remote and gate_tail:
        gate = "  z q[0];\n"
        jump_statement = f"  {jump.removesuffix('_loop')};"
        assert gate in original and jump_statement in original
        moved = original.replace(gate, "").replace(
            jump_statement, gate + jump_statement
        )
        target.write_text(moved, encoding="utf-8")
        with pytest.raises(ValueError, match="different classical control"):
            reassemble_distributed_program(
                _load_qasm_circuit(target), local, manifests[-1], arch
            )


@pytest.mark.parametrize("conditional", [False, True])
@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
@pytest.mark.parametrize(
    ("remote_body", "mixed"), [(False, False), (False, True), (True, True)]
)
def test_saved_marker_keeps_a_loop_exit_tail_barrier(
    tmp_path: Path, conditional: bool, jump: str, remote_body: bool, mixed: bool
) -> None:
    import json
    from dataclasses import replace

    from qiskit.converters import circuit_to_dag

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    other = arch.block_of_qpu(1).compute[0]
    flags = ClassicalRegister(3, "flags")
    mapped = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), flags)
    mapped.measure(other, flags[0])
    with mapped.for_loop(range(2)):
        scratch = mapped.add_var("scratch", False)
        mapped.store(flags[1], scratch)
        if remote_body:
            mapped.cx(0, other)
        else:
            mapped.x(0)
        if conditional:
            with mapped.if_test((flags[0], True)):
                getattr(mapped, jump)()
        else:
            getattr(mapped, jump)()
        mapped.barrier(0)
        if mixed:
            mapped.store(scratch, True)
            mapped.z(0)
            mapped.store(flags[2], scratch)
            mapped.barrier(0)
    mapped.cx(0, other)

    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    records = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert records[-1]["markers"] == [
        {"qpu": 0, "marker": 1 + int(mixed and not remote_body)},
        {"qpu": 1, "marker": int(remote_body)},
    ]
    manifest = [
        replace(remote, params=record["params"], control=record.get("control"))
        for remote, record in zip(program.remote_ops, records, strict=True)
    ]
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in range(2)}
    merged = reassemble_distributed_program(loaded, local, manifest, arch)
    if remote_body and not conditional:
        original = manifest[0].control
        assert original is not None
        assert original["classical_accesses"] == [1]
        # A prior manifest also counted the distinct bit written after the exit.
        legacy = [
            replace(manifest[0], control=original | {"classical_accesses": [1, 2]}),
            *manifest[1:],
        ]
        assert reassemble_distributed_program(loaded, local, legacy, arch) == merged
    operations = [item.operation.name for item in merged.data]
    assert sorted(operations) == ["cx", "for_loop", "measure"]
    assert operations[-1] == "cx"
    loop_index = operations.index("for_loop")
    if conditional:
        assert operations.index("measure") < loop_index
    (body,) = merged.data[loop_index].operation.blocks
    exit_name = "if_else" if conditional else jump
    expected = ["store", "store", "cx" if remote_body else "x", exit_name, "barrier"]
    if mixed:
        expected.extend(["store", "z", "store"] if conditional else [])
        expected.append("barrier")
    assert [item.operation.name for item in body.data] == expected
    names = [node.op.name for node in circuit_to_dag(body).topological_op_nodes()]
    assert names.index(exit_name) < names.index("barrier")
    if conditional:
        (branch,) = body.data[3].operation.blocks
        assert [item.operation.name for item in branch.data] == [jump]
    elif remote_body:
        source = path.read_text(encoding="utf-8")
        barrier = "  barrier q[0];\n"
        statement = f"  {jump.removesuffix('_loop')};\n"
        changed = source.replace(statement + barrier, barrier + statement, 1)
        assert changed != source
        path.write_text(changed, encoding="utf-8")
        with pytest.raises(ValueError, match="different classical control"):
            reassemble_distributed_program(
                _load_qasm_circuit(path), local, manifest, arch
            )
    elif mixed:
        source = files["qpu_0"].read_text(encoding="utf-8")
        changed = source.replace("  barrier q[0];\n", "", 1)
        assert changed != source
        files["qpu_0"].write_text(changed, encoding="utf-8")
        with pytest.raises(ValueError, match="puts its marker at barrier"):
            reassemble_distributed_program(
                loaded, {**local, 0: _load_qasm_circuit(files["qpu_0"])}, manifest, arch
            )


def test_saved_marker_keeps_a_mixed_tail_with_idle_formal_padding(
    tmp_path: Path,
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit import BreakLoopOp

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 2)
    body = QuantumCircuit(2, 2)
    scratch = body.add_var("scratch", False)
    body.store(body.clbits[0], scratch)
    body.x(0)
    body.append(BreakLoopOp(2, 2), [0, 1], [0, 1])
    body.barrier(0)
    body.store(scratch, True)
    body.store(body.clbits[1], scratch)
    mapped.for_loop(range(2), None, body, [0, 1], [0, 1])
    mapped.cx(0, other)

    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert record["markers"] == [{"qpu": 0, "marker": 1}, {"qpu": 1, "marker": 0}]
    (remote,) = program.remote_ops
    manifest = [replace(remote, params=record["params"])]
    path = tmp_path / "mapped.qasm"
    source = qasm3_text(mapped)
    assert "delay[0dt] q[1];" in source
    path.write_text(source, encoding="utf-8")
    saved = _load_qasm_circuit(path)
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in range(2)}
    merged = reassemble_distributed_program(saved, local, manifest, arch)
    assert [item.operation.name for item in merged.data] == ["for_loop", "cx"]
    (restored,) = merged.data[0].operation.blocks
    assert restored.num_qubits == 2
    assert [item.operation.name for item in restored.data] == [
        "store",
        "store",
        "x",
        "break_loop",
        "barrier",
    ]


@pytest.mark.parametrize("remote_loop", [False, True])
@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
def test_saved_marker_keeps_a_barrier_beside_a_dead_measurement(
    tmp_path: Path, remote_loop: bool, jump: str
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    other = arch.block_of_qpu(1).compute[0]
    source = QuantumCircuit(arch.n_phys, 3)
    with source.for_loop(range(2)):
        scratch = source.add_var("scratch", True)
        source.store(source.clbits[0], scratch)
        source.x(0)
        if remote_loop:
            source.cx(0, other)
        source.measure(0, 1)
        getattr(source, jump)()
        source.barrier(0)
        source.measure(0, 2)
    source.cx(0, other)

    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    records = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert records[-1]["markers"] == [
        {"qpu": 0, "marker": 1},
        {"qpu": 1, "marker": int(remote_loop)},
    ]
    manifest = [
        replace(op, params=record["params"], control=record.get("control"))
        for op, record in zip(program.remote_ops, records, strict=True)
    ]
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(source), encoding="utf-8")
    mapped = _load_qasm_circuit(mapped_path)
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    live = reassemble_distributed_program(source, local, manifest, arch)
    saved = reassemble_distributed_program(mapped, local, manifest, arch)
    assert _instruction_trace(live) == _instruction_trace(saved)
    (body,) = saved.data[0].operation.blocks
    assert [child.operation.name for child in body.data] == [
        "store",
        "store",
        "x",
        *(["cx"] if remote_loop else []),
        "measure",
        jump,
        "barrier",
    ]
    if remote_loop:
        control = manifest[0].control
        assert control is not None and control["classical_accesses"] == [0, 1]
        # Prior files also listed the bit of the measurement after the jump.
        previous = replace(
            manifest[0], control=control | {"classical_accesses": [0, 1, 2]}
        )
        assert (
            reassemble_distributed_program(mapped, local, [previous, manifest[1]], arch)
            == saved
        )

    path = mapped_path if remote_loop else files["qpu_0"]
    exported = path.read_text(encoding="utf-8")
    reachable = "c[1] = measure q[0];"
    assert reachable in exported
    path.write_text(
        exported.replace(reachable, "c[2] = measure q[0];"), encoding="utf-8"
    )
    changed = _load_qasm_circuit(path)
    with pytest.raises(
        ValueError, match="different classical control|classical effects.*store"
    ):
        reassemble_distributed_program(
            changed if remote_loop else mapped,
            local if remote_loop else {**local, 0: changed},
            manifest,
            arch,
        )


def _cross_qpu_compile(qc: QuantumCircuit, **settings: Any) -> Any:
    from quport.compiler import compile_distributed

    cfg = MultiQPUConfig(**settings)
    return compile_distributed(qc, cfg, seed=0, strategy="balanced"), (
        MultiQPUArchitecture(cfg)
    )


def test_routing_keeps_a_local_access_after_the_remote_read_it_follows() -> None:
    """Routing moved the measurement that overwrites c[0] ahead of the marker
    of the remote ``if`` that reads it, and chained them with its swaps: the
    routed programs demanded the bit be overwritten before it was read."""
    from quport.distributed import reassemble_distributed_program

    qc = QuantumCircuit(6, 1)
    qc.cx(0, 1)
    with qc.if_test((qc.clbits[0], 1)):  # spans both QPUs and reads c[0]
        qc.cx(1, 4)
        qc.x(2)
    qc.measure(5, 0)  # local, and overwrites c[0] after the read
    qc.cx(5, 1)
    res, arch = _cross_qpu_compile(
        qc,
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        optimization_level=3,
    )

    reassemble_distributed_program(
        res.physical_circuit, res.local_routed, res.routed_remote_ops, arch
    )
    for routed in res.local_routed.values():
        assert not any(
            instruction.operation.label == "quport_order"
            for instruction in routed.data
            if instruction.operation.name == "barrier"
        )


def test_routing_holds_cross_qpu_events_in_order_and_then_lets_go() -> None:
    from qiskit.circuit import Barrier

    from quport.distributed import _hold_cross_qpu_order, _release_order_barriers

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=3, comm_qubits_per_qpu=1)
    )
    mapped = QuantumCircuit(arch.n_phys, 3)
    mapped.measure(0, 0)  # read on QPU 1 below: shared
    mapped.measure(1, 1)  # read on QPU 1 below: shared
    mapped.measure(2, 2)  # nobody else reads it: private
    with mapped.if_test((mapped.clbits[0], 1)):
        mapped.x(4)
    with mapped.if_test((mapped.clbits[1], 1)):
        mapped.x(5)
    program = split_into_qpus(mapped, arch)

    held = _hold_cross_qpu_order(program, mapped, arch)
    first, first_label = held[0]
    second, _ = held[1]

    def shape(circuit: QuantumCircuit) -> list[tuple[str, list[int]]]:
        return [
            (i.operation.name, [circuit.find_bit(q).index for q in i.qubits])
            for i in circuit.data
        ]

    assert shape(first) == [
        ("measure", [0]),
        ("barrier", [0, 1]),
        ("measure", [1]),
        ("measure", [2]),
    ]
    assert shape(second) == [("if_else", [4]), ("barrier", [4, 5]), ("if_else", [5])]
    order = [i.operation for i in first.data if isinstance(i.operation, Barrier)]
    assert [barrier.label for barrier in order] == ["quport_order"]
    assert shape(_release_order_barriers(first, first_label)) == shape(
        program.local_circuits[0]
    )


def test_reassembly_keeps_a_block_routing_emptied_of_qubits() -> None:
    """Routing contracts a block whose body cancels to no qubits; reassembly
    skipped every instruction without qubits, so it dropped the block, or
    stalled when another QPU read the same bit afterwards."""
    from quport.distributed import reassemble_distributed_program

    settings = {"n_qpus": 2, "compute_qubits_per_qpu": 2, "comm_qubits_per_qpu": 1}
    single = QuantumCircuit(4, 2)
    single.h(0)
    single.measure(0, 0)
    with single.if_test((single.clbits[0], 1)):
        single.x(0)
        single.x(0)
    single.cx(0, 3)
    single.cx(1, 2)

    shared = QuantumCircuit(4, 2)
    shared.h(0)
    shared.measure(0, 0)
    with shared.if_test((shared.clbits[0], 1)):
        shared.x(1)
        shared.x(1)
    shared.cx(1, 2)
    shared.cx(2, 3)
    shared.cx(0, 3)
    shared.measure(1, 1)
    with shared.if_test((shared.clbits[0], 1)):
        shared.x(3)

    for qc in (single, shared):
        res, arch = _cross_qpu_compile(qc, optimization_level=3, **settings)
        emptied = [
            instruction
            for routed in res.local_routed.values()
            for instruction in routed.data
            if instruction.operation.name == "if_else" and not instruction.qubits
        ]
        assert emptied, "the fixture must have routing contract a block"

        merged = reassemble_distributed_program(
            res.physical_circuit, res.local_routed, res.routed_remote_ops, arch
        )

        assert merged.count_ops()["if_else"] == qc.count_ops()["if_else"]


def test_reassembly_refuses_a_store_that_routing_unrolled_into_a_program() -> None:
    """A custom instruction can carry a store in its definition; once routing
    unrolled it, reassembly skipped the store and the toggle was lost."""
    from qiskit import transpile
    from qiskit.circuit.classical import expr

    from quport.distributed import reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    body = QuantumCircuit(1, 1)
    body.measure(0, 0)
    body.store(body.clbits[0], expr.logic_not(body.clbits[0]))
    readflip = body.to_instruction()
    readflip.name = "readflip"
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.h(0)
    mapped.append(readflip, [0], [0])
    mapped.cx(0, 3)
    program = split_into_qpus(mapped, arch)
    routed = {
        qpu: transpile(local, basis_gates=["rz", "sx", "x", "cx"], optimization_level=1)
        for qpu, local in program.local_circuits.items()
    }

    with pytest.raises(ValueError, match="classical store"):
        reassemble_distributed_program(mapped, routed, program.remote_ops, arch)


def test_routing_keeps_the_order_of_a_block_it_contracts() -> None:
    """The order tie ran through each event's first qubit; routing dropped that
    idle wire from the block, the block moved ahead of the remote marker, and
    reassembly refused the routed bundle."""
    from quport.compiler import compile_distributed
    from quport.distributed import reassemble_distributed_program

    c = ClassicalRegister(2, "c")
    qc = QuantumCircuit(QuantumRegister(8, "q"), c)
    with qc.if_test((c[1], 1)):
        qc.cx(3, 7)
        qc.cx(3, 7)
        qc.x(7)
    qc.cx(1, 0)
    with qc.if_test((c, 0)):  # spans two QPUs: a remote op reading c
        qc.cx(3, 1)
    qc.cx(3, 7)
    with qc.if_test((c[1], 1)):  # local, read after the remote op
        qc.cx(0, 4)
        qc.cx(0, 4)  # cancels: routing contracts the block off qubit 0
        qc.x(4)
    for level in (1, 3):
        cfg = MultiQPUConfig(
            n_qpus=3,
            compute_qubits_per_qpu=3,
            comm_qubits_per_qpu=1,
            intra_topology="line",
            optimization_level=level,
        )
        res = compile_distributed(qc, cfg, seed=5031, strategy="cluster")

        reassemble_distributed_program(
            res.physical_circuit,
            res.local_routed,
            res.routed_remote_ops,
            MultiQPUArchitecture(cfg),
        )


def test_local_routing_keeps_two_final_measurements_into_one_bit_in_order() -> None:
    """Qiskit's routing put the final measurements back in qubit order, so the
    earlier of two measurements into c[0] decided it."""
    from qiskit import transpile
    from qiskit.providers.basic_provider import BasicSimulator

    from quport.compiler import compile_distributed

    qc = QuantumCircuit(8, 1)
    for a, b in ((0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)):
        qc.cx(a, b)
    qc.x(3)
    qc.cx(0, 3)
    qc.measure(3, 0)  # 1, overwritten by
    qc.measure(1, 0)  # 0
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=4,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        optimization_level=0,
    )
    res = compile_distributed(qc, cfg, seed=3, strategy="balanced")
    simulator = BasicSimulator()

    for routed in res.local_routed.values():
        if any(instruction.operation.name == "measure" for instruction in routed.data):
            counts = (
                simulator.run(transpile(routed, simulator), shots=64, seed_simulator=1)
                .result()
                .get_counts()
            )
            assert counts == {"0": 64}


def test_a_remote_operation_names_every_operand_and_marker() -> None:
    """The manifest named only two QPUs, so the marker and operand on a third
    could not be found from the files, and nothing held the operation there."""
    import json
    import re

    from qiskit import qasm3

    from quport.compiler import compile_distributed
    from quport.distributed import remap_remote_ops_to_routed

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=3, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(4)
    mapped.ccx(0, 2, 4)  # QPUs 0, 1 and 2
    entry = split_into_qpus(mapped, arch).remote_ops[0].to_dict()

    assert entry["operands"] == [
        {"qpu": 0, "phys": 0},
        {"qpu": 1, "phys": 2},
        {"qpu": 2, "phys": 4},
    ]
    assert entry["markers"] == [
        {"qpu": 0, "marker": 0},
        {"qpu": 1, "marker": 0},
        {"qpu": 2, "marker": 0},
    ]

    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        optimization_level=1,
    )
    qc = QuantumCircuit(6, 1)
    for a, b in ((0, 1), (2, 3), (4, 5)):
        for _ in range(4):
            qc.cx(a, b)
    qc.h(0)
    qc.measure(0, 0)
    qc.barrier(5)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
        qc.x(3)
        qc.x(5)
    res = compile_distributed(qc, cfg, seed=1, strategy="balanced")
    wide = [op for op in res.routed_remote_ops if len(op.markers) == 3]
    assert wide, "the fixture must have a block across three QPUs"
    statements = {
        qpu: [
            [int(n) for n in re.findall(r"\$(\d+)", arguments)]
            for arguments in re.findall(r"barrier ([^;]*);", qasm3.dumps(circuit))
        ]
        for qpu, circuit in res.local_routed.items()
    }
    for op in wide:
        entry = json.loads(json.dumps(op.to_dict()))
        for marker in entry["markers"]:
            mine = [o["phys"] for o in entry["operands"] if o["qpu"] == marker["qpu"]]
            barrier = statements[marker["qpu"]][marker["marker"]]
            assert barrier[: len(mine)] == mine
    assert remap_remote_ops_to_routed(res.routed_remote_ops, res.local_routed) == (
        res.routed_remote_ops
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"operands": ((0, 1), (1, 3))}, "start with"),
        ({"operands": ((0, 0), (0, 0), (1, 3))}, "distinct"),
        ({"operands": ((0, 0), (1, 3, 4))}, "pair"),
        ({"markers": ((0, 0), (0, 1))}, "each QPU once"),
        ({"markers": ((1, 0), (0, 0))}, "order"),
        ({"markers": ((0, 2), (1, 0))}, "qpu0_marker"),
    ],
)
def test_remote_op_refuses_operands_or_markers_that_disagree(
    change: dict[str, Any], message: str
) -> None:
    import dataclasses

    from quport.distributed import RemoteOp

    op = RemoteOp(
        name="cx",
        q0_phys=0,
        q1_phys=3,
        qpu0=0,
        qpu1=1,
        params=(),
        clbits=(),
        index=0,
        qpu0_marker=0,
        qpu1_marker=0,
        operands=((0, 0), (1, 3)),
        markers=((0, 0), (1, 0)),
    )
    op.to_dict()

    with pytest.raises(ValueError, match=message):
        dataclasses.replace(op, **change).to_dict()


def test_writing_a_bundle_removes_programs_an_earlier_bundle_left() -> None:
    import tempfile

    from quport.distributed import write_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    out = Path(tempfile.mkdtemp())
    first = QuantumCircuit(arch.n_phys)
    first.h(0)
    first.cx(0, 3)
    first.x(4)
    write_distributed_program(split_into_qpus(first, arch), out)
    (out / "qpu_notes.qasm").write_text("not a program", encoding="utf-8")
    second = QuantumCircuit(arch.n_phys)
    second.h(0)
    second.cx(0, 1)  # QPU 1 now has nothing to do

    written = write_distributed_program(
        split_into_qpus(second, arch), out, include_empty_circuits=False
    )

    assert sorted(written) == ["qpu_0", "remote_ops"]
    assert sorted(path.name for path in out.iterdir()) == [
        "qpu_0.qasm",
        "qpu_notes.qasm",
        "remote_ops.json",
    ]


_SWAP_BASIS = ("rz", "sx", "x", "cx", "swap")


def test_markers_stay_in_order_when_routing_could_elide_a_swap() -> None:
    """From level 2 Qiskit elides a SWAP by renaming every later qubit, which
    moved a marker off the wire chaining it to the QPU's previous one, and
    reassembly refused compile_distributed's own routed bundle."""
    from quport.compiler import compile_distributed
    from quport.distributed import reassemble_distributed_program

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        optimization_level=3,
        basis_gates=_SWAP_BASIS,
    )
    qc = QuantumCircuit(6)
    for kind, a, b in [
        ("swap", 4, 0),
        ("cx", 3, 4),
        ("cx", 1, 2),
        ("cx", 1, 2),
        ("cx", 3, 4),
        ("cx", 3, 5),
        ("swap", 4, 2),
        ("swap", 1, 5),
        ("cx", 1, 3),
    ]:
        getattr(qc, kind)(a, b)
    res = compile_distributed(qc, cfg, seed=0, strategy="balanced")

    reassemble_distributed_program(
        res.physical_circuit,
        res.local_routed,
        res.routed_remote_ops,
        MultiQPUArchitecture(cfg),
    )


@pytest.mark.parametrize("level", [2, 3])
def test_a_routed_bundle_holds_its_classical_order_through_an_elided_swap(
    level: int,
) -> None:
    from quport.compiler import compile_distributed
    from quport.distributed import reassemble_distributed_program

    q = QuantumRegister(6, "q")
    c = ClassicalRegister(3, "c")
    qc = QuantumCircuit(q, c)
    qc.cx(5, 4)
    with qc.switch(c) as case:
        with case(0):
            qc.cx(5, 3)
        with case(case.DEFAULT):
            qc.x(5)
            qc.t(5)
    qc.measure(2, 0)
    with qc.if_test((c[0], 0)):
        qc.measure(2, 2)
        qc.x(0)
    qc.cx(5, 4)
    qc.measure(1, 1)
    qc.measure(4, 1)
    qc.swap(2, 5)
    qc.cx(2, 3)
    qc.measure(3, 0)
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=2,
        intra_topology="line",
        inter_topology="ring",
        optimization_level=level,
        basis_gates=_SWAP_BASIS,
    )
    res = compile_distributed(qc, cfg, seed=196, strategy="balanced")

    reassemble_distributed_program(
        res.physical_circuit,
        res.local_routed,
        res.routed_remote_ops,
        MultiQPUArchitecture(cfg),
    )


def _later_measurement_decides() -> QuantumCircuit:
    """Two measurements into c[0] on one qubit; the later reads H|0>."""
    qc = QuantumCircuit(4, 1)
    qc.swap(0, 1)
    qc.ccx(2, 0, 3)
    qc.measure(3, 0)  # always 0
    qc.swap(3, 0)
    qc.h(3)
    qc.measure(3, 0)  # 50/50, and the one that must decide c[0]
    return qc


def _counts(circuit: QuantumCircuit) -> dict[str, int]:
    from qiskit import transpile
    from qiskit.providers.basic_provider import BasicSimulator

    simulator = BasicSimulator()
    return dict(
        simulator.run(transpile(circuit, simulator), shots=400, seed_simulator=7)
        .result()
        .get_counts()
    )


@pytest.mark.parametrize("level", [2, 3])
def test_routing_keeps_measurements_on_one_qubit_in_order_past_an_elided_swap(
    level: int,
) -> None:
    """The two measurements share a wire, so no tie was added; the elided SWAP
    then moved the later one off it, and the earlier outcome decided c[0]."""
    from quport.compiler import compile_distributed
    from quport.pipeline import map_and_transpile, transpile_baseline

    qc = _later_measurement_decides()
    small = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        optimization_level=level,
        basis_gates=_SWAP_BASIS,
    )
    wide = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=4,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        optimization_level=level,
        basis_gates=_SWAP_BASIS,
    )
    routed = compile_distributed(qc, wide, seed=37, strategy="balanced").local_routed
    outputs = [
        transpile_baseline(qc, small, seed=37).mapped_circuit,
        map_and_transpile(qc, small, seed=37, strategy="balanced").mapped_circuit,
        max(routed.values(), key=lambda circuit: len(circuit.data)),
    ]

    for output in outputs:
        counts = _counts(output)
        assert set(counts) == {"0", "1"}, counts
        assert min(counts.values()) > 120, counts


@pytest.mark.parametrize(
    ("basis", "optimization_level"),
    [(_SWAP_BASIS, 1), (("u", "cx", "swap"), 3)],
)
def test_routing_without_a_held_order_is_plain_transpile(
    basis: tuple[str, ...], optimization_level: int
) -> None:
    """Without an order or compatibility adjustment, use the Qiskit preset."""
    from qiskit import qasm3, transpile
    from qiskit.transpiler import CouplingMap

    from quport.distributed import _route_keeping_order
    from quport.pipeline import random_benchmark_circuit

    qc = random_benchmark_circuit(5, 6, 3)
    options = dict(
        coupling_map=CouplingMap.from_line(5),
        initial_layout=list(range(5)),
        basis_gates=list(basis),
        optimization_level=optimization_level,
        layout_method="trivial",
        routing_method="sabre",
        seed_transpiler=3,
    )

    assert qasm3.dumps(_route_keeping_order(qc, **options)) == qasm3.dumps(
        transpile(qc, **options)
    )


def test_reassembly_takes_operands_and_markers_as_lists() -> None:
    """A manifest rebuilt from JSON holds lists; reassembly compared them
    with tuples and called the manifest mismatched."""
    import dataclasses

    from quport.distributed import reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.cx(0, 3)
    program = split_into_qpus(mapped, arch)
    listed = [
        dataclasses.replace(
            op,
            operands=[list(pair) for pair in op.operands],  # type: ignore[arg-type]
            markers=[list(pair) for pair in op.markers],  # type: ignore[arg-type]
        )
        for op in program.remote_ops
    ]

    reassemble_distributed_program(mapped, program.local_circuits, listed, arch)


def test_reassembly_keeps_the_global_phase() -> None:
    """The programs started at phase zero and the merge added none, so the
    reassembled circuit matched the mapped one only up to a phase."""
    import math

    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.distributed import reassemble_distributed_program

    cfg = MultiQPUConfig(
        n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0, optimization_level=1
    )
    arch = MultiQPUArchitecture(cfg)
    qc = QuantumCircuit(2, global_phase=math.pi / 2)
    qc.h(0)
    qc.cx(0, 1)
    res = compile_distributed(qc, cfg, seed=0, strategy="balanced")
    physical = res.physical_circuit
    program = split_into_qpus(physical, arch)

    for local, ops in (
        (res.local_routed, res.routed_remote_ops),
        (program.local_circuits, program.remote_ops),
    ):
        merged = reassemble_distributed_program(physical, local, ops, arch)
        reference = QuantumCircuit(merged.num_qubits)
        reference.compose(physical, qubits=range(physical.num_qubits), inplace=True)
        assert Operator(merged) == Operator(reference)


def test_reassembly_rebinds_an_imported_global_phase_parameter() -> None:
    from qiskit import qasm3
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.distributed import reassemble_distributed_program

    pytest.importorskip("qiskit_qasm3_import")
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    )
    phase = Parameter("theta")
    mapped = QuantumCircuit(arch.n_phys, global_phase=phase)
    mapped.x(0)
    imported = qasm3.loads(
        'OPENQASM 3.0; include "stdgates.inc"; input float[64] theta; '
        "qubit[2] q; x q[0]; gphase(theta);"
    )
    assert list(imported.parameters) != [phase]

    merged = reassemble_distributed_program(mapped, {0: imported}, [], arch)

    assert list(merged.parameters) == [phase]
    assert Operator(merged.assign_parameters({phase: 0.5})) == Operator(
        mapped.assign_parameters({phase: 0.5})
    )


@pytest.mark.parametrize("coordinated", [False, True])
def test_reassembly_rebinds_both_inputs_in_a_symbolic_global_phase(
    tmp_path: Path, coordinated: bool
) -> None:
    from dataclasses import replace

    import numpy as np
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    theta, omega = Parameter("theta"), Parameter("omega")
    mapped = QuantumCircuit(arch.n_phys, global_phase=theta / (3 + omega))
    mapped.rx(theta + omega, 0)
    mapped.rz(omega, other)
    mapped.cx(0, other)
    program = split_into_qpus(mapped, arch)
    bundle = program if coordinated else replace(program, qasm_input_names=None)
    files = write_distributed_program(bundle, tmp_path / "bundle")
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    source_path = tmp_path / "mapped.qasm"
    source_path.write_text(qasm3_text(mapped), encoding="utf-8")
    values = {"theta": 0.613, "omega": 0.174}
    expected = Operator(mapped.assign_parameters(values)).data

    for reference in (mapped, _load_qasm_circuit(source_path)):
        merged = reassemble_distributed_program(
            reference, local, program.remote_ops, arch
        )
        assert set(merged.parameters) == set(reference.parameters)
        np.testing.assert_allclose(
            Operator(merged.assign_parameters(values)).data,
            expected,
            rtol=0,
            atol=1e-14,
        )


def test_manifest_params_with_no_json_form_are_compared_by_type() -> None:
    """A unitary's matrix and a branch body are written as text, which NumPy's
    print options and the terminal's width change, so a genuine manifest read
    back in another process was refused as naming other parameters."""
    import dataclasses
    import json

    import numpy as np
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import random_unitary

    from quport.distributed import reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.append(UnitaryGate(random_unitary(4, seed=3)), [0, 3])
    mapped.measure(0, 0)
    with mapped.if_test((mapped.clbits[0], 1)):
        mapped.cx(1, 4)
    program = split_into_qpus(mapped, arch)

    def as_read_back(op: Any, **change: Any) -> Any:
        op = dataclasses.replace(op, definition_sha256=None, unitary_body_sha256=None)
        params = json.loads(json.dumps(op.to_dict()["params"]))
        for value in params:
            if isinstance(value, dict) and "repr" in value:
                value["repr"] = "drawn at another width"
                value.update(change)
        return dataclasses.replace(op, params=params)

    with np.printoptions(precision=3):
        read_back = [as_read_back(op) for op in program.remote_ops]
    reassemble_distributed_program(mapped, program.local_circuits, read_back, arch)

    retyped = [as_read_back(program.remote_ops[0], type="QuantumCircuit")]
    retyped += read_back[1:]
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(mapped, program.local_circuits, retyped, arch)


def test_saved_overlapping_classical_aliases_keep_wire_identity(tmp_path: Path) -> None:
    import json
    from dataclasses import replace

    from qiskit import qasm3
    from qiskit.circuit import Clbit
    from qiskit.circuit.classical import expr, types

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    bits = [Clbit() for _ in range(4)]
    forward = ClassicalRegister(bits=[bits[1], bits[3]], name="forward")
    reverse = ClassicalRegister(bits=[bits[3], bits[1]], name="reverse")
    first = ClassicalRegister(bits=[bits[3]], name="first")
    mapped = QuantumCircuit(arch.n_phys)
    mapped.add_bits(bits)
    mapped.add_register(forward, reverse, first)
    mapped.measure(0, bits[2])
    mapped.store(forward, reverse)
    mapped.store(expr.index(reverse, expr.cast(bits[2], types.Uint(1))), bits[3])
    with mapped.if_test((first, 1)):
        mapped.cx(0, 3)
        mapped.store(reverse, forward)

    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (manifest,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    remote = replace(
        program.remote_ops[0],
        params=tuple(manifest["params"]),
        control=manifest["control"],
    )
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    exported = qasm3_text(mapped)
    assert "bit[4] quport_classical_bits;" in exported
    assert "let forward = quport_classical_bits[{1, 3}];" in exported
    assert "let reverse = quport_classical_bits[{3, 1}];" in exported
    assert "let first = quport_classical_bits[{3}];" in exported

    path = tmp_path / "mapped.qasm"
    path.write_text(exported, encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    for reference in (mapped, loaded):
        recovered = reassemble_distributed_program(reference, local, [remote], arch)
        assert recovered.num_clbits == 4
        assert [
            (reg.name, [recovered.find_bit(bit).index for bit in reg])
            for reg in recovered.cregs
        ] == [("forward", [1, 3]), ("reverse", [3, 1]), ("first", [3])]
        assert qasm3_text(recovered) == exported
    assert qasm3_text(loaded) == exported

    local_path = files["qpu_0"]
    local_path.write_text(
        local_path.read_text(encoding="utf-8").replace(
            "let reverse = quport_classical_bits[{3, 1}];",
            "let reverse = quport_classical_bits[{1, 3}];",
        ),
        encoding="utf-8",
    )
    local[0] = _load_qasm_circuit(local_path)
    with pytest.raises(ValueError, match="different classical alias wires"):
        reassemble_distributed_program(loaded, local, [remote], arch)

    plain = QuantumCircuit(2, 2)
    plain.h(0)
    plain.measure([0, 1], [0, 1])
    assert qasm3_text(plain) == qasm3.dumps(plain)


def test_classical_alias_backing_does_not_shadow_lexical_storage(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    path = tmp_path / "shadowed.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; '
        'bit[3] data = "010"; let reversed = data[{2, 1, 0}]; qubit q; '
        "if (reversed[1]) { uint[2] quport_classical_bits = 2; "
        "if (data[1]) { uint[2] quport_classical_bits_0 = 0; "
        "data[2] = quport_classical_bits[1] | quport_classical_bits_0[0]; "
        "if (data == 6) { x q; } } }",
        encoding="utf-8",
    )
    exported = qasm3_text(_load_qasm_circuit(path))
    assert "bit[3] quport_classical_bits_1;" in exported
    assert "uint[2] quport_classical_bits;" in exported
    assert "uint[2] quport_classical_bits_0;" in exported
    path.write_text(exported, encoding="utf-8")
    assert qasm3_text(_load_qasm_circuit(path)) == exported


def test_saved_nested_local_control_rebinds_overlapping_aliases(tmp_path: Path) -> None:
    from qiskit.circuit import Clbit
    from qiskit.circuit.classical import expr
    from qiskit.circuit.library import GlobalPhaseGate

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    bits = [Clbit() for _ in range(4)]
    forward = ClassicalRegister(bits=[bits[1], bits[3]], name="forward")
    reverse = ClassicalRegister(bits=[bits[3], bits[1]], name="cx")
    mapped = QuantumCircuit(arch.n_phys, global_phase=0.25)
    mapped.add_bits(bits)
    mapped.add_register(forward, reverse)
    mapped.measure(0, bits[3])
    with mapped.if_test((forward, 2)):
        with mapped.if_test((reverse, 1)):
            mapped.x(1)
            mapped.store(expr.index(reverse, 0), bits[2])
            mapped.append(GlobalPhaseGate(0.125), [])
    mapped.cx(1, 2)
    mapped.measure(2, bits[1])

    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    assert loaded.cregs[1].name != reverse.name

    for reference in (mapped, loaded):
        merged = reassemble_distributed_program(
            reference, local, program.remote_ops, arch
        )
        outer = merged.data[1].operation
        inner = outer.blocks[0].data[0].operation
        register, comparison = inner.condition
        assert (register, comparison) == (merged.cregs[1], 1)
        assert [merged.find_bit(bit).index for bit in register] == [3, 1]
        body = inner.blocks[0]
        store = body.data[1].operation
        assert store.lvalue.var == merged.clbits[3]
        assert store.rvalue.var == merged.clbits[2]
        assert body.global_phase == 0.125
        assert qasm3_text(merged) == qasm3_text(loaded)


@pytest.mark.parametrize("kind", ["if", "while", "switch", "box", "for"])
def test_live_remote_control_body_matches_its_saved_reference(
    tmp_path: Path, kind: str
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit import Clbit
    from qiskit.circuit.classical import expr
    from qiskit.circuit.library import CZGate, GlobalPhaseGate

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=3, comm_qubits_per_qpu=0)
    )
    bits = [Clbit() for _ in range(5)]
    reverse = ClassicalRegister(bits=[bits[2], bits[1], bits[0]], name="reverse")
    mixed = ClassicalRegister(bits=[bits[1], bits[3], bits[4]], name="mixed")
    mapped = QuantumCircuit(arch.n_phys)
    mapped.add_bits(bits)
    mapped.add_register(reverse, mixed)
    mapped.measure(0, bits[1])

    def apply_body() -> None:
        mapped.cx(0, 3)
        with mapped.if_test((bits[1], True)):
            mapped.cx(0, 2)
            mapped.store(expr.index(mixed, 1), bits[2])
            mapped.measure(2, bits[3])
            mapped.append(GlobalPhaseGate(-1e-17), [])
        if kind == "while":
            mapped.store(reverse, 0)

    if kind == "switch":
        with mapped.switch(reverse) as case:
            with case(3):
                apply_body()
            with case(case.DEFAULT):
                mapped.z(0)
    else:
        scopes = {
            "if": lambda: mapped.if_test((reverse, 3)),
            "while": lambda: mapped.while_loop((reverse, 3)),
            "box": lambda: mapped.box(duration=5, unit="ns"),
            "for": lambda: mapped.for_loop(range(2)),
        }
        with scopes[kind]():
            apply_body()

    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (live,) = program.remote_ops
    (saved,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    persisted = replace(live, params=tuple(saved["params"]), control=saved["control"])
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(mapped), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    assert len(loaded.data[1].clbits) < len(mapped.data[1].clbits)
    expected = reassemble_distributed_program(loaded, local, [persisted], arch)
    actual = reassemble_distributed_program(loaded, local, [live], arch)
    assert qasm3_text(actual) == qasm3_text(expected) == qasm3_text(loaded)

    body_slot = next(
        index
        for index, value in enumerate(live.params)
        if isinstance(value, QuantumCircuit)
    )
    for change in ("gate", "phase"):
        arguments = list(live.params)
        body = arguments[body_slot].copy()
        if change == "gate":
            body.data[0] = body.data[0].replace(operation=CZGate())
        else:
            body.global_phase = 0.125
        arguments[body_slot] = body
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(
                loaded, local, [replace(live, params=tuple(arguments))], arch
            )
    if kind == "for":
        wrong_range = replace(
            live, params=(live.params[0] | {"last": 2}, *live.params[1:])
        )
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(loaded, local, [wrong_range], arch)
    if kind == "box":
        assert live.control is not None
        reduced = {
            key: value for key, value in live.control.items() if key != "box_duration"
        }
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(
                loaded, local, [replace(live, control=reduced)], arch
            )


@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
@pytest.mark.parametrize("conditional", [False, True])
def test_live_remote_loop_matches_saved_jumps_and_scalar_phases(
    tmp_path: Path, jump: str, conditional: bool
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit import Clbit
    from qiskit.circuit.library import GlobalPhaseGate

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )

    def source(exit_name: str = jump, phase: float = -1e-17) -> QuantumCircuit:
        bits = [Clbit() for _ in range(3)]
        forward = ClassicalRegister(bits=bits[:2], name="forward")
        backward = ClassicalRegister(bits=bits[:2][::-1], name="backward")
        circuit = QuantumCircuit(arch.n_phys)
        circuit.add_bits(bits)
        circuit.add_register(forward, backward)
        with circuit.for_loop(range(2)):
            circuit.cx(0, 2)
            if conditional:
                with circuit.if_test((backward, 1)):
                    getattr(circuit, exit_name)()
                circuit.append(GlobalPhaseGate(phase), [])
                circuit.h(2)
            else:
                circuit.append(GlobalPhaseGate(phase), [])
                getattr(circuit, exit_name)()
        return circuit

    original = source()
    program = split_into_qpus(original, arch)
    (live,) = program.remote_ops
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    saved = replace(live, params=tuple(record["params"]), control=record["control"])
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(original), encoding="utf-8")
    mapped = _load_qasm_circuit(path)
    expected = reassemble_distributed_program(mapped, local, [saved], arch)
    assert reassemble_distributed_program(mapped, local, [live], arch) == expected

    other_jump = "continue_loop" if jump == "break_loop" else "break_loop"
    changed_parameters = []
    for changed in (source(other_jump), source(phase=1e-17)):
        (remote,) = split_into_qpus(changed, arch).remote_ops
        changed_parameters.append(remote.params)
    if conditional:
        original_body = live.params[2]
        item = original_body.data[1]
        branch = item.operation.copy()
        register, _ = branch.condition
        branch.condition = (register, 2)
        body = original_body.copy_empty_like()
        for index, child in enumerate(original_body.data):
            body.append(item.replace(operation=branch) if index == 1 else child)
        changed_parameters.append((*live.params[:2], body))
    for changed in changed_parameters:
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(
                mapped, local, [replace(live, params=changed)], arch
            )


@pytest.mark.parametrize("unsigned", [False, True])
def test_live_remote_control_matches_reloaded_local_variables(
    tmp_path: Path, unsigned: bool
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit.classical import expr, types

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]

    def source(initial: int = 4, use_alternate: bool = False) -> QuantumCircuit:
        circuit = QuantumCircuit(arch.n_phys, 1)
        circuit.x(other)
        circuit.measure(other, 0)
        with circuit.if_test((circuit.clbits[0], True)):
            if unsigned:
                scratch = circuit.add_var("scratch", expr.Value(initial, types.Uint(3)))
                alternate = circuit.add_var("alternate", expr.Value(0, types.Uint(3)))
                value = expr.index(alternate if use_alternate else scratch, 2)
            else:
                scratch = circuit.add_var("scratch", bool(initial))
                alternate = circuit.add_var("alternate", False)
                value = alternate if use_alternate else scratch
            circuit.store(circuit.clbits[0], value)
            circuit.x(0)
            circuit.cx(0, other)
        return circuit

    authored = source()
    program = split_into_qpus(authored, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (live,) = program.remote_ops
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    saved = replace(live, params=tuple(record["params"]), control=record["control"])
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(authored), encoding="utf-8")
    mapped = _load_qasm_circuit(path)
    original_body = live.params[0]
    reloaded_body = mapped.data[-1].operation.blocks[0]
    assert tuple(original_body.iter_declared_vars()) != tuple(
        reloaded_body.iter_declared_vars()
    )

    expected = reassemble_distributed_program(mapped, local, [saved], arch)
    assert reassemble_distributed_program(mapped, local, [live], arch) == expected
    for changed in (source(initial=0), source(use_alternate=True)):
        (different,) = split_into_qpus(changed, arch).remote_ops
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(
                mapped, local, [replace(live, params=different.params)], arch
            )


@pytest.mark.parametrize("scope", ["if", "box"])
def test_live_remote_control_proves_a_staged_symbolic_body(
    tmp_path: Path, scope: str
) -> None:
    import json
    from dataclasses import replace

    from numpy.testing import assert_allclose
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    path = tmp_path / "mapped.qasm"

    def load(text: str) -> QuantumCircuit:
        path.write_text(text, encoding="utf-8")
        return _load_qasm_circuit(path)

    call = "pair(theta+échelle,theta+gain) q[0],q[2];"
    region = (
        f"bit flag; if (flag) {{ {call} }}"
        if scope == "if"
        else f"box[5ns] {{ {call} }}"
    )
    authored = (
        'OPENQASM 3.0; include "stdgates.inc"; '
        "input float[64] theta; input float[64] échelle; input float[64] gain; "
        "gate pair(a,b) l,r { rz(a) l; cx l,r; rx(b) r; } "
        f"qubit[4] q; {region} h q[0];"
    )
    original = load(authored).assign_parameters({"theta": 1e16})
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    program = split_into_qpus(original, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    (incoming,) = program.remote_ops
    (saved,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    persisted = replace(
        incoming, params=tuple(saved["params"]), control=saved["control"]
    )

    names = {"échelle": "__chelle", "gain": "gain"}
    loaded = load(
        qasm3_text(
            original, _input_names={p: names[p.name] for p in original.parameters}
        )
    )
    assert [p.name for p in loaded.parameters] == ["__chelle", "gain"]
    merged = reassemble_distributed_program(loaded, local, [incoming], arch)
    from_json = reassemble_distributed_program(loaded, local, [persisted], arch)
    assert qasm3_text(merged) == qasm3_text(from_json)
    reference = original.data[0].operation.blocks[0]
    actual = merged.data[0].operation.blocks[0]
    assert_allclose(
        Operator(actual.assign_parameters({"__chelle": -1e16, "gain": -1.0})).data,
        Operator(reference.assign_parameters({"échelle": -1e16, "gain": -1.0})).data,
        rtol=0,
        atol=1e-15,
    )

    body_slot = next(
        index
        for index, value in enumerate(incoming.params)
        if isinstance(value, QuantumCircuit)
    )
    for changed_text, theta in (
        (authored.replace("rz(", "ry(", 1), 1e16),
        (
            authored.replace("theta+échelle,theta+gain", "theta+gain,theta+échelle"),
            1e16,
        ),
        (authored, 1e16 + 2),
    ):
        changed = load(changed_text).assign_parameters({"theta": theta})
        params = list(incoming.params)
        params[body_slot] = changed.data[0].operation.blocks[0]
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(
                loaded, local, [replace(incoming, params=tuple(params))], arch
            )

    params = list(incoming.params)
    reordered = params[body_slot].copy()
    first = reordered.data[0]
    reordered.data[0] = first.replace(qubits=tuple(reversed(first.qubits)))
    params[body_slot] = reordered
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(
            loaded, local, [replace(incoming, params=tuple(params))], arch
        )

    ambiguous = loaded.copy()
    ambiguous.rz(Parameter("échelle"), 1)
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(ambiguous, local, [incoming], arch)

    grouped = authored.replace(
        "pair(a,b) l,r { rz(a) l;", "pair(a,b,c) l,r { rz(a-(b+c)) l;"
    ).replace(
        "pair(theta+échelle,theta+gain)", "pair(theta+échelle,theta+gain,échelle/8)"
    )
    source = load(grouped).assign_parameters({"theta": 0.1875})
    grouped_program = split_into_qpus(source, arch)
    grouped_files = write_distributed_program(grouped_program, tmp_path / "grouped")
    grouped_local = {
        qpu: _load_qasm_circuit(grouped_files[f"qpu_{qpu}"]) for qpu in (0, 1)
    }
    grouped_mapped = load(
        qasm3_text(source, _input_names={p: names[p.name] for p in source.parameters})
    )
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(
            grouped_mapped, grouped_local, grouped_program.remote_ops, arch
        )


@pytest.mark.parametrize("authored", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_classical_register_read_survives_a_lexical_initializer_with_the_same_name(
    tmp_path: Path, authored: bool, overlap: bool
) -> None:
    from qiskit.circuit import Clbit
    from qiskit.circuit.classical import expr

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    path = tmp_path / "alias_initializer.qasm"
    if authored:
        declarations = (
            "bit[4] c; let a = c[{3, 1}];" if overlap else "bit[2] a; bit flag;"
        )
        guard = "c[3]" if overlap else "flag"
        path.write_text(
            'OPENQASM 3.1; include "stdgates.inc"; '
            f"{declarations} qubit q; if ({guard}) {{ "
            "if (a == 2) { z q; } uint[2] a = uint[2](a); "
            "if (a == 1) { x q; } }",
            encoding="utf-8",
        )
        source = _load_qasm_circuit(path)
    else:
        bits = [Clbit() for _ in range(4 if overlap else 3)]
        register = ClassicalRegister(
            bits=[bits[3], bits[1]] if overlap else bits[:2], name="a"
        )
        source = QuantumCircuit(1)
        source.add_bits(bits)
        if overlap:
            source.add_register(ClassicalRegister(bits=bits, name="c"))
        source.add_register(register)
        with source.if_test((bits[-1], True)):
            with source.if_test((register, 2)):
                source.z(0)
            local = source.add_var("a", expr.lift(register))
            with source.if_test(expr.equal(local, 1)):
                source.x(0)

    exported = qasm3_text(source)
    path.write_text(exported, encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    block = loaded.data[0].operation.blocks[0]
    register = loaded.cregs[-1]
    assert block.data[0].operation.condition == (register, 2)
    initializer = block.data[1].operation
    value = initializer.rvalue
    if isinstance(value, expr.Cast):
        value = value.operand
    assert isinstance(value, expr.Var)
    assert value.var == register
    assert [loaded.find_bit(bit).index for bit in value.var] == (
        [3, 1] if overlap else [0, 1]
    )
    assert initializer.lvalue.standalone
    assert block.data[2].operation.condition.left == initializer.lvalue
    assert qasm3_text(loaded) == exported


def test_qasm3_text_preserves_symbolic_phase_before_an_early_loop_exit() -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import BreakLoopOp, Parameter

    from quport.distributed import qasm3_text

    phase, index = Parameter("quport_global_phase"), Parameter("i")
    body = QuantumCircuit(1, global_phase=phase + index)
    body.x(0)
    body.append(BreakLoopOp(1, 0), [0])
    circuit = QuantumCircuit(1, global_phase=0.375)
    circuit.for_loop(range(2), index, body, [0], [])
    source = qasm3_text(circuit)
    assert source.index("\n  gphase(") < source.index("\n  break;")
    assert "input float[64] quport_global_phase;" in source

    loaded = qasm3.loads(source)
    assert loaded.global_phase == pytest.approx(0.375)
    _, loaded_index, loaded_body = loaded.data[0].operation.params
    (loaded_phase,) = loaded_body.global_phase.parameters - {loaded_index}
    assert loaded_phase.name == phase.name
    assert (
        float(loaded_body.global_phase.bind({loaded_phase: 0.25, loaded_index: 1}))
        == 1.25
    )
    assert body.global_phase == phase + index
    assert len(body.data) == 2


@pytest.mark.parametrize("form", ["direct", "gate", "parameter"])
def test_native_compilation_preserves_an_explicit_root_phase(form: str) -> None:
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator
    from qiskit.transpiler import CouplingMap

    from quport.distributed import _route_keeping_order
    from quport.pipeline import _translate_to_basis

    phase = -1e-17
    parameter = Parameter("theta")
    circuit = QuantumCircuit(1)
    if form == "gate":
        body = QuantumCircuit(1, name="phaseful")
        body.x(0)
        body.append(GlobalPhaseGate(phase), [])
        circuit.append(body.to_gate(), [0])
    else:
        circuit.x(0)
        circuit.append(GlobalPhaseGate(parameter if form == "parameter" else phase), [])

    basis = ["x", "cx"]
    translated = _translate_to_basis(circuit, basis, seed=0)
    routed = _route_keeping_order(
        translated,
        basis_gates=basis,
        coupling_map=CouplingMap.from_full(1),
        initial_layout=[0],
        optimization_level=0,
        seed_transpiler=0,
    )
    for output in (translated, routed):
        if form == "parameter":
            output = output.assign_parameters({parameter: phase})
        assert Operator(output).data[1, 0] == pytest.approx(
            1 + phase * 1j, rel=0, abs=1e-20
        )


@pytest.mark.parametrize("optimization_level", range(4))
@pytest.mark.parametrize("width", [0, 3])
def test_routing_keeps_scalar_phases_between_loop_exit_boundaries(
    width: int, optimization_level: int
) -> None:
    from qiskit.circuit import CASE_DEFAULT, Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.transpiler import CouplingMap

    from quport.distributed import _route_keeping_order

    angle = Parameter("theta")
    circuit = QuantumCircuit(width, 2)
    with circuit.for_loop(range(2)):
        circuit.append(GlobalPhaseGate(0.125), [])
        with circuit.if_test((circuit.clbits[1], True), label="first"):
            circuit.break_loop()
        circuit.append(GlobalPhaseGate(0.25), [])
        if width:
            circuit.cx(0, 2)
        with circuit.switch(circuit.clbits[0], label="second") as case:
            with case(CASE_DEFAULT):
                circuit.continue_loop()
        circuit.append(GlobalPhaseGate(angle), [])

    routed = _route_keeping_order(
        circuit,
        basis_gates=["cx", "u"],
        coupling_map=CouplingMap.from_line(3),
        initial_layout=list(range(width)),
        optimization_level=optimization_level,
        seed_transpiler=0,
    )
    (loop,) = routed.data
    (body,) = loop.operation.blocks
    sequence = [
        (
            (item.operation.name, item.operation.label, item.operation.params[0])
            if type(item.operation) is GlobalPhaseGate
            else (item.operation.name, item.operation.label)
        )
        for item in body.data
        if item.operation.name in {"global_phase", "if_else", "switch_case"}
        and (
            type(item.operation) is not GlobalPhaseGate
            or item.operation.params[0] in (0.125, 0.25, angle)
        )
    ]
    assert sequence == [
        ("global_phase", None, 0.125),
        ("if_else", "first"),
        ("global_phase", None, 0.25),
        ("switch_case", "second"),
        ("global_phase", None, angle),
    ]
    for item in body.data:
        if item.operation.name in {"if_else", "switch_case"}:
            assert item.operation.blocks[0].data[0].operation.label is None


@pytest.mark.parametrize("optimization_level", range(4))
@pytest.mark.parametrize("annotated", [False, True])
def test_basis_and_routing_keep_generated_gate_phase_after_loop_exit(
    optimization_level: int, annotated: bool
) -> None:
    from qiskit.circuit import AnnotatedOperation, InverseModifier
    from qiskit.circuit.library import SXGate
    from qiskit.quantum_info import Operator
    from qiskit.transpiler import CouplingMap

    from quport.distributed import _route_keeping_order
    from quport.pipeline import _translate_to_basis

    circuit = QuantumCircuit(1, 1)
    with circuit.for_loop(range(2)) as index:
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.break_loop()
        if annotated:
            circuit.append(AnnotatedOperation(SXGate(), InverseModifier()), [0])
        else:
            circuit.h(0)
        circuit.rx(index, 0)

    basis = ["cx", "u"]
    translated = _translate_to_basis(circuit, basis, seed=0)
    routed = _route_keeping_order(
        translated,
        basis_gates=basis,
        coupling_map=CouplingMap.from_full(1),
        initial_layout=[0],
        optimization_level=optimization_level,
        seed_transpiler=0,
    )
    expected = QuantumCircuit(1)
    if annotated:
        expected.sxdg(0)
    else:
        expected.h(0)
    expected.rx(0.625, 0)
    for output in (translated, routed):
        (loop,) = output.data
        (body,) = loop.operation.blocks
        assert float(body.global_phase) == 0.0
        assert body.data[0].operation.name == "if_else"
        executed = body.copy_empty_like()
        for item in body.data[1:]:
            assert item.operation.name in {"global_phase", "u"}
            executed.append(item)
        bound = executed.assign_parameters({loop.operation.params[1]: 0.625})
        assert Operator(bound) == Operator(expected)


@pytest.mark.parametrize("quotient", [False, True])
def test_reloaded_remote_block_preserves_canceling_symbolic_statements(
    quotient: bool, tmp_path: Path
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    pytest.importorskip("qiskit_qasm3_import")
    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    theta, drive = Parameter("theta"), Parameter("drive")
    phase = theta / drive if quotient else theta
    with source.if_test((source.clbits[0], True)):
        source.append(GlobalPhaseGate(phase), [])
        source.append(GlobalPhaseGate(-phase), [])
        source.cx(0, 3)

    program = split_into_qpus(source, arch)
    (remote,) = program.remote_ops
    saved = json.loads(json.dumps(remote.to_dict()))
    manifest = replace(remote, params=tuple(saved["params"]), control=saved["control"])
    path = tmp_path / "canceling.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    reloaded = _load_qasm_circuit(str(path))
    merged = reassemble_distributed_program(
        reloaded, program.local_circuits, [manifest], arch
    )
    (control,) = merged.data
    (body,) = control.operation.blocks
    first, second, gate = body.data
    assert type(first.operation) is type(second.operation) is GlobalPhaseGate
    assert gate.operation.name == "cx"
    binding = {parameter: 0.5 for parameter in merged.parameters}
    phases = [float(item.operation.params[0].bind(binding)) for item in (first, second)]
    assert sum(phases) == 0
    if quotient:
        with pytest.raises(ZeroDivisionError):
            merged.assign_parameters({"theta": 0.5, "drive": 0.0})


def test_basis_translation_sums_numeric_phases_at_entry() -> None:
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    angle = 1e-17
    circuit = QuantumCircuit(1)
    for term in (1.0, angle, -1.0):
        circuit.append(GlobalPhaseGate(term), [])
    circuit.x(0)

    translated = _translate_to_basis(circuit, ["x"], seed=0)
    assert Operator(translated).data[0, 1] == complex(1.0, angle)


def test_basis_and_routing_sum_numeric_phases_within_each_loop_exit_segment(
    tmp_path: Path,
) -> None:
    from importlib.util import find_spec

    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator
    from qiskit.transpiler import CouplingMap

    from quport.cli import _load_qasm_circuit
    from quport.distributed import _route_keeping_order, qasm3_text
    from quport.pipeline import _translate_to_basis

    angle = 1e-17
    circuit = QuantumCircuit(1, 1)
    with circuit.for_loop(range(2)):
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.break_loop()
        for term in (1.0, angle, -1.0):
            circuit.append(GlobalPhaseGate(term), [])
        circuit.x(0)
        with circuit.if_test((circuit.clbits[0], False)):
            circuit.continue_loop()
        for term in (2.0, -angle, -2.0):
            circuit.append(GlobalPhaseGate(term), [])
        circuit.x(0)

    basis = ["cx", "x"]
    translated = _translate_to_basis(circuit, basis, seed=0)
    routed = _route_keeping_order(
        translated,
        basis_gates=basis,
        coupling_map=CouplingMap.from_full(1),
        initial_layout=[0],
        optimization_level=3,
        seed_transpiler=0,
    )
    outputs = [translated, routed]
    if find_spec("qiskit_qasm3_import") is not None:
        path = tmp_path / "phases.qasm"
        path.write_text(qasm3_text(routed), encoding="utf-8")
        outputs.append(_load_qasm_circuit(str(path)))
    for output in outputs:
        (loop,) = output.data
        (body,) = loop.operation.blocks
        first_exit, *middle, last_exit, late_phase, late_x = body.data
        assert first_exit.operation.name == last_exit.operation.name == "if_else"
        assert late_x.operation.name == "x"
        assert late_phase.operation.params == [-angle]
        executed = body.copy_empty_like()
        for item in middle:
            executed.append(item)
        assert Operator(executed).data[0, 1] == complex(1.0, angle)


@pytest.mark.parametrize("change", ["reverse", "drop", "duplicate"])
def test_transpilation_rejects_changed_loop_exits_around_a_phase(change: str) -> None:
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.distributed import _transpile_preserving_residual_phases

    circuit = QuantumCircuit(0, 2)
    with circuit.for_loop(range(2)):
        with circuit.if_test((circuit.clbits[1], True)):
            circuit.break_loop()
        circuit.append(GlobalPhaseGate(0.125), [])
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.continue_loop()

    def alter_exits(prepared: QuantumCircuit) -> QuantumCircuit:
        loop = prepared.data[0].operation
        original = loop.blocks[0]
        marker, first, second = original.data
        reordered = {
            "reverse": (second, first),
            "drop": (first,),
            "duplicate": (first, second, first),
        }[change]
        body = original.copy_empty_like()
        for item in (marker, *reordered):
            body.append(item)
        out = prepared.copy_empty_like()
        out.append(prepared.data[0].replace(operation=loop.replace_blocks((body,))))
        return out

    with pytest.raises(
        ValueError, match="changed the loop exits around a scalar phase"
    ):
        _transpile_preserving_residual_phases(circuit, alter_exits)


@pytest.mark.parametrize("drop_gate", [False, True])
def test_transpilation_refuses_a_moved_or_lost_phased_gate(drop_gate: bool) -> None:
    from quport.distributed import _transpile_preserving_residual_phases

    circuit = QuantumCircuit(1, 1)
    with circuit.for_loop(range(2)):
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.continue_loop()
        circuit.h(0)

    def alter_gate(prepared: QuantumCircuit) -> QuantumCircuit:
        loop = prepared.data[0].operation
        original = loop.blocks[0]
        marker, early_exit, gate = original.data
        body = original.copy_empty_like()
        body.append(marker)
        if not drop_gate:
            body.append(gate)
        body.append(early_exit)
        out = prepared.copy_empty_like()
        out.append(prepared.data[0].replace(operation=loop.replace_blocks((body,))))
        return out

    message = "lost a phased gate" if drop_gate else "moved a phased gate"
    with pytest.raises(ValueError, match=message):
        _transpile_preserving_residual_phases(circuit, alter_gate)


@pytest.mark.parametrize("explicit", [False, True])
def test_qasm3_text_preserves_small_conditional_phases(explicit: bool) -> None:
    import math

    import numpy as np

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Gate
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    def phased_gate(phase: float) -> Gate:
        definition = QuantumCircuit(1, name="phase_box")
        definition.x(0)
        if explicit:
            definition.append(GlobalPhaseGate(phase), [])
        else:
            definition.global_phase = phase
        return definition.to_gate()

    plain = phased_gate(0.0)
    phased = phased_gate(1e-15)
    source = QuantumCircuit(2)
    source.append(plain, [0])
    source.append(plain.control(ctrl_state=0), [0, 1])
    source.append(phased.control(ctrl_state=0), [0, 1])
    source.append(phased, [1])
    # This angle is close enough to pi for Qiskit's display printer to round.
    source.p(math.pi + 1e-10, 0)

    reloaded = qasm3.loads(qasm3_text(source))
    np.testing.assert_allclose(
        Operator(reloaded).data, Operator(source).data, atol=1e-16, rtol=0
    )


def test_qasm3_text_preserves_an_explicit_global_phase_gate() -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.distributed import qasm3_text

    phase = Parameter("theta")
    circuit = QuantumCircuit(1, global_phase=0.25)
    circuit.x(0)
    circuit.append(GlobalPhaseGate(phase), [])

    loaded = qasm3.loads(qasm3_text(circuit))
    assert [item.operation.name for item in loaded.data] == ["x"]
    assert loaded.assign_parameters({"theta": 0.5}).global_phase == pytest.approx(0.75)
    assert circuit.global_phase == 0.25
    assert isinstance(circuit.data[1].operation, GlobalPhaseGate)


@pytest.mark.parametrize("width", [0, 1])
def test_qasm3_text_rejects_recursive_gate_definitions(width: int) -> None:
    from qiskit.circuit import Gate
    from qiskit.qasm3.exceptions import QASM3ExporterError

    from quport.distributed import qasm3_text

    gate = Gate("recursive_gate", width, [])
    definition = QuantumCircuit(width)
    definition.append(gate, definition.qubits, copy=False)
    gate.definition = definition
    source = QuantumCircuit(width)
    source.append(gate, source.qubits, copy=False)

    with pytest.raises(
        QASM3ExporterError, match="recursive definition.*recursive_gate"
    ):
        qasm3_text(source)


def test_qasm3_text_inlines_nested_zero_qubit_custom_gates() -> None:
    pytest.importorskip("qiskit_qasm3_import")
    import numpy as np
    from qiskit import qasm3
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    angle = Parameter("scalar_phase")
    inner = QuantumCircuit(name="inner_scalar", global_phase=angle / 2)
    outer = QuantumCircuit(name="outer_scalar", global_phase=0.019)
    outer.append(inner.to_gate(), [])
    outer.append(GlobalPhaseGate(0.17), [])
    scalar = outer.to_gate()
    definition = scalar.definition

    body = QuantumCircuit(1, name="phased_h")
    body.h(0)
    body.append(scalar, [])
    circuit = QuantumCircuit(1)
    circuit.append(body.to_gate(), [0])
    circuit.append(scalar, [])
    source = qasm3_text(circuit)
    loaded = qasm3.loads(source)

    assert "inner_scalar" not in source and "outer_scalar" not in source
    assert source.count("gphase(0.019);") == 2
    assert source.count("gphase(0.17);") == 2
    values = {"scalar_phase": 0.44}
    np.testing.assert_allclose(
        Operator(loaded.assign_parameters(values)).data,
        Operator(circuit.assign_parameters(values)).data,
        rtol=0,
        atol=1e-15,
    )
    assert scalar.definition is definition
    assert definition.global_phase == 0.019
    assert len(definition.data) == 2


@pytest.mark.parametrize("binding", ["unbound", "numeric", "shared", "expression"])
def test_qasm3_text_round_trips_partially_bound_nested_custom_gates(
    binding: str,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    import numpy as np
    from qiskit import qasm3
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    first, second, extra = map(Parameter, ["first", "second", "extra"])
    body = QuantumCircuit(1, name="angled_inner", global_phase=first - second)
    body.rx(first, 0)
    body.ry(first + 2 * second, 0)
    outer = QuantumCircuit(1, name="angled_outer")
    outer.append(body.to_gate(), [0])
    circuit = QuantumCircuit(1)
    circuit.append(outer.to_gate(), [0])
    replacements = {
        "numeric": 0.137,
        "shared": 2 * second,
        "expression": second + extra,
    }
    if binding != "unbound":
        circuit = circuit.assign_parameters({first: replacements[binding]})
    gate = circuit.data[0].operation
    definition = gate.definition
    parameters = tuple(gate.params)

    loaded = qasm3.loads(qasm3_text(circuit))
    values = {
        parameter.name: (index + 1) * 0.31
        for index, parameter in enumerate(circuit.parameters)
    }
    assert {parameter.name for parameter in loaded.parameters} == values.keys()
    np.testing.assert_allclose(
        Operator(loaded.assign_parameters(values)).data,
        Operator(circuit.assign_parameters(values)).data,
        rtol=0,
        atol=1e-15,
    )
    assert gate.definition is definition
    assert tuple(gate.params) == parameters


def test_qasm3_text_preserves_custom_gate_argument_order_through_renames() -> None:
    pytest.importorskip("qiskit_qasm3_import")
    import numpy as np
    from qiskit import qasm3
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    alpha, beta, rx, rx0 = map(Parameter, ["alpha", "beta", "rx", "rx0"])
    body = QuantumCircuit(1, name="aliased_formals", global_phase=alpha / 2)
    body.ry(beta, 0)
    circuit = QuantumCircuit(1)
    circuit.append(body.to_gate({beta: rx0, alpha: rx}), [0])

    loaded = qasm3.loads(qasm3_text(circuit))
    np.testing.assert_array_equal(
        Operator(loaded.assign_parameters({"rx_0": 0.4, "rx0": 0.8})).data,
        Operator(circuit.assign_parameters({rx: 0.4, rx0: 0.8})).data,
    )


@pytest.mark.parametrize("phase", [1e-15, 0.3817269451286057])
def test_qasm3_text_preserves_decimal_phases_in_custom_gates(phase: float) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    import numpy as np
    from qiskit import qasm3
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    body = QuantumCircuit(1, name="phase_h", global_phase=phase)
    body.h(0)
    gate = body.to_gate()
    definition = gate.definition
    circuit = QuantumCircuit(1, global_phase=phase)
    circuit.append(gate, [0])

    loaded = qasm3.loads(qasm3_text(circuit))
    assert loaded.global_phase == phase
    assert loaded.data[0].operation.definition.global_phase == phase
    np.testing.assert_array_equal(Operator(loaded).data, Operator(circuit).data)
    assert gate.definition is definition
    assert definition.global_phase == phase


def test_qasm3_retains_full_precision_of_symbolic_phase_coefficients() -> None:
    import math

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Parameter

    from quport.distributed import qasm3_text

    first = math.pi / 2
    second = math.nextafter(first, math.inf)
    alpha, beta = Parameter("alpha"), Parameter("beta")
    circuit = QuantumCircuit(1, global_phase=first * alpha + second * beta)
    circuit.x(0)

    source = qasm3_text(circuit)
    assert repr(first) in source
    assert repr(second) in source
    loaded = qasm3.loads(source)
    first_phase = loaded.assign_parameters({"alpha": 0.5, "beta": 0}).global_phase
    second_phase = loaded.assign_parameters({"alpha": 0, "beta": 0.5}).global_phase
    assert float(first_phase) == first / 2
    assert float(second_phase) == second / 2


@pytest.mark.parametrize("exponent", [-3, -2, -1, 1, 2])
def test_qasm3_text_reloads_integral_phase_powers_with_distinct_names(
    tmp_path: Path, exponent: int
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    import numpy as np
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    # θ and ϑ normalize to the same Python identifier. OpenQASM also
    # allows "class" as an identifier.
    theta, variant, offset = map(Parameter, ("θ", "ϑ", "class"))
    phase = (theta - variant) ** exponent + offset
    circuit = QuantumCircuit(1, global_phase=phase)
    circuit.x(0)

    path = tmp_path / "power.qasm"
    path.write_text(qasm3_text(circuit), encoding="utf-8")
    loaded = _load_qasm_circuit(str(path))
    assert {parameter.name for parameter in loaded.parameters} == {"θ", "ϑ", "class"}
    for values in (
        {"θ": 1.5, "ϑ": 0.5, "class": 0.125},
        {"θ": 1.0, "ϑ": 3.0, "class": 0.25},
    ):
        np.testing.assert_allclose(
            Operator(loaded.assign_parameters(values)).data,
            Operator(circuit.assign_parameters(values)).data,
            rtol=0.0,
            atol=1e-15,
        )
    if exponent < 0:
        with pytest.raises(ZeroDivisionError):
            loaded.assign_parameters({"θ": 1, "ϑ": 1, "class": 0})


@pytest.mark.parametrize(
    ("exponent", "value"),
    [
        (2, -2.8551032227445335e-16),
        (3, -488607.4667404198),
        (-2, 1e155),
        (-2, 1e-154),
        (0.5, 2.0),
        (0, 0.7),
    ],
)
def test_qasm3_text_keeps_phase_power_evaluation(
    tmp_path: Path, exponent: float, value: float
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    theta = Parameter("theta")
    circuit = QuantumCircuit(1, global_phase=theta**exponent)
    path = tmp_path / "power.qasm"
    path.write_text(qasm3_text(circuit), encoding="utf-8")

    loaded = _load_qasm_circuit(str(path))
    assert (
        loaded.assign_parameters({"theta": value}).global_phase
        == circuit.assign_parameters({theta: value}).global_phase
    )


@pytest.mark.parametrize(
    "case",
    [
        "wide_offset",
        "product_quotient",
        "chained_product",
        "sum_product",
        "sine_product_quotient",
        "cosine_sum_product",
        "nested_function",
        "rational_offset",
        "subtract_sum",
        "subtract_difference",
        "subtract_sum_with_product",
        "power_of_grouped_difference",
        "fractional_power_of_grouped_difference",
        "reciprocal_power_of_grouped_difference",
        "grouped_symbolic_exponent",
        "symbolic_power_base",
        "partially_bound_symbolic_power",
        "quotient_of_sum",
        "quotient_of_sum_with_product",
        "sine_of_quotient_of_sum",
        "embedded_quotient_of_sum",
        "real_divisor",
        "signed_integer_divisor",
        "parallel_quotients",
        "symbolic_divisor",
        "grouped_reflected_divisor",
    ],
)
def test_qasm3_text_preserves_bound_symbolic_scalar(tmp_path: Path, case: str) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.exceptions import CircuitError
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    a, b, c, d = map(Parameter, "abcd")
    cases = {
        "wide_offset": (a + 1e20, {"a": 0.0}),
        "product_quotient": (a * (b / c), {"a": 1e-200, "b": 1e200, "c": -1e-200}),
        "chained_product": (a * (b * c), {"a": 1e16, "b": 0.1, "c": 0.1}),
        "sum_product": (a + (b * c + d), {"a": 1e16, "b": 0.125, "c": 2, "d": -1e16}),
        "sine_product_quotient": (
            (a * (b / c)).sin(),
            {"a": 1e-200, "b": 1e200, "c": -1e-200},
        ),
        "cosine_sum_product": (
            (a + (b * c + d)).cos(),
            {"a": 1e16, "b": 0.125, "c": 2, "d": -1e16},
        ),
        "nested_function": (
            (a * (b / c)).sin().arctan(),
            {"a": 1e-200, "b": 1e200, "c": -1e-200},
        ),
        "rational_offset": ((a + b + 1) / 3, {"a": 1e16, "b": -1e16}),
        "subtract_sum": (a - (b + c), {"a": 0.125, "b": 1e16, "c": -1e16}),
        "subtract_difference": (
            a - (b - c),
            {"a": 1e16, "b": 1e16, "c": 1e-200},
        ),
        "subtract_sum_with_product": (
            a - (b * c + d),
            {"a": 0.125, "b": 1e16, "c": 1, "d": -1e16},
        ),
        "power_of_grouped_difference": (
            (a - (b + c)) ** 2,
            {"a": 0.125, "b": 1e16, "c": -1e16},
        ),
        "fractional_power_of_grouped_difference": (
            (a - (b + c)) ** 2.5,
            {"a": 0.125, "b": 1e16, "c": -1e16},
        ),
        "reciprocal_power_of_grouped_difference": (
            (a - (b + c)) ** -2,
            {"a": 0.125, "b": 1e16, "c": -1e16 - 2},
        ),
        "grouped_symbolic_exponent": (
            2 ** (a - (b + c)),
            {"a": 0.125, "b": 1e16, "c": -1e16},
        ),
        "symbolic_power_base": (
            d ** (a - (b + c)),
            {"a": 0.125, "b": 1e16, "c": -1e16, "d": 2.5},
        ),
        "partially_bound_symbolic_power": (
            ((d + 1) ** (a - (b + c))).assign(d, 2.5),
            {"a": 0.125, "b": 1e16, "c": -1e16},
        ),
        "quotient_of_sum": ((a + b + 1) / 3, {"a": 1e16, "b": 2}),
        "quotient_of_sum_with_product": (
            (a + b * c + 1) / 3,
            {"a": 1e16, "b": 2, "c": 1},
        ),
        "sine_of_quotient_of_sum": (
            ((a + b + 1) / 3).sin(),
            {"a": 1e16, "b": 2},
        ),
        "embedded_quotient_of_sum": (
            a + (b + c + 1) / 3,
            {"a": -3333333333333334, "b": 1e16, "c": 2},
        ),
        "real_divisor": (
            (a - (b + c)) / 2.5180624551723756e62,
            {"a": 0.125, "b": 1e16, "c": -1e16},
        ),
        "signed_integer_divisor": (
            (a - (b + c)) / -3,
            {"a": 0.125, "b": 1e16, "c": -1e16},
        ),
        "parallel_quotients": (
            a / 3 - (b / 3 + c / 3),
            {"a": 0.125, "b": 1e16, "c": -1e16},
        ),
        "symbolic_divisor": (
            (a - (b + c)) / d,
            {"a": 0.125, "b": 1e16, "c": -1e16, "d": 2.0},
        ),
        "grouped_reflected_divisor": (
            2 / (a - (b + c)),
            {"a": 0.125, "b": 1e16, "c": -1e16 - 2},
        ),
    }
    angle, values = cases[case]
    source = QuantumCircuit(1)
    source.append(GlobalPhaseGate(angle), [])
    path = tmp_path / "scalar.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    expected = source.assign_parameters(values).data[0].operation.params[0]
    actual = loaded.assign_parameters(values).data[0].operation.params[0]
    assert actual == expected
    if case == "symbolic_power_base":
        for circuit in (source, loaded):
            with pytest.raises(CircuitError):
                circuit.assign_parameters({"a": 0.5, "b": 0, "c": 0, "d": -2})
            with pytest.raises(ZeroDivisionError):
                circuit.assign_parameters({"a": -1, "b": 0, "c": 0, "d": 0})


@pytest.mark.parametrize("base", [0, -0.0, -2, -2.5])
@pytest.mark.parametrize("custom_gate", [False, True])
def test_qasm3_text_preserves_bound_nonpositive_power_bases(
    tmp_path: Path, base: int | float, custom_gate: bool
) -> None:
    import math

    pytest.importorskip("qiskit_qasm3_import")
    import numpy as np
    from qiskit.circuit import Parameter
    from qiskit.circuit.exceptions import CircuitError
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    a, b, c, d, removed = map(Parameter, ("a", "b", "c", "d", "removed"))
    substitutions = {removed: b + c}
    angle = (d ** (a - removed)).subs(substitutions).assign(d, base)
    substitutions[removed] = b - c
    source = QuantumCircuit(1)
    if custom_gate:
        body = QuantumCircuit(1, name="substituted_power", global_phase=angle)
        body.x(0)
        source.append(body.to_gate(), [0])
    else:
        source.append(GlobalPhaseGate(angle), [])

    path = tmp_path / "nonpositive.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    loaded = _load_qasm_circuit(path)

    def evaluate(circuit: QuantumCircuit, values: dict[str, int | float]) -> complex:
        bound = circuit.assign_parameters(values)
        if custom_gate:
            return complex(Operator(bound).data[1, 0])
        return complex(bound.data[0].operation.params[0])

    for values in (
        {"a": 0.125, "b": 1e16, "c": -1e16},
        {"a": 1, "b": 10**16, "c": -(10**16)},
        {"a": 2, "b": 0, "c": 0},
        {"a": -1, "b": 0, "c": 0},
        {"a": 0.5, "b": 0, "c": 0},
    ):
        try:
            expected = evaluate(source, values)
        except (CircuitError, TypeError, ZeroDivisionError) as exc:
            with pytest.raises(type(exc)):
                evaluate(loaded, values)
        else:
            actual = evaluate(loaded, values)
            np.testing.assert_equal(actual, expected)
            if expected.real == 0.0:
                assert math.copysign(1, actual.real) == math.copysign(1, expected.real)


def test_qasm3_text_preserves_a_signed_zero_base_without_grouping(
    tmp_path: Path,
) -> None:
    import math

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    a, b = map(Parameter, "ab")
    source = QuantumCircuit(1)
    source.append(GlobalPhaseGate((b**a).assign(b, -0.0)), [])
    path = tmp_path / "signed-zero.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    for exponent in (1, 2, -1):
        try:
            expected = source.assign_parameters({"a": exponent})
        except ZeroDivisionError:
            with pytest.raises(ZeroDivisionError):
                loaded.assign_parameters({"a": exponent})
        else:
            actual = loaded.assign_parameters({"a": exponent})
            before = expected.data[0].operation.params[0]
            after = actual.data[0].operation.params[0]
            assert after == before
            assert math.copysign(1, after) == math.copysign(1, before)


@pytest.mark.parametrize(
    "form",
    [
        "single",
        "chained",
        "simultaneous",
        "gate_scope",
        "sine",
        "inverse_function",
        "nested_function",
        "gate_function",
        "fractional_power",
        "gate_fractional_power",
        "reciprocal_power",
        "gate_reciprocal_power",
        "reflected_power",
        "gate_reflected_power",
        "gate_symbolic_power",
        "real_divisor",
        "gate_real_divisor",
        "gate_reflected_divisor",
    ],
)
def test_qasm3_text_preserves_symbolic_phase_substitutions(
    tmp_path: Path, form: str
) -> None:
    import ast

    pytest.importorskip("qiskit_qasm3_import")
    import numpy as np
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    a, b, c, removed, carried = map(Parameter, ("a", "b", "c", "removed", "carried"))
    values = {"a": 0.125, "b": 1e16, "c": -1e16}
    if form == "chained":
        angle = (a - removed).subs({removed: carried + c}).subs({carried: b})
    elif form == "simultaneous":
        angle = (a - (removed + carried)).subs({removed: carried + c, carried: b})
        values["carried"] = 0.0
    elif form in {"sine", "gate_function"}:
        angle = (a - removed).sin().subs({removed: b + c})
    elif form == "inverse_function":
        angle = (a - removed).arcsin().subs({removed: b + c})
    elif form == "nested_function":
        angle = ((a - removed) / 3).sin().exp().subs({removed: b + c})
    elif form == "fractional_power":
        angle = ((a - removed) ** 0.5000000000000001).subs({removed: b + c})
    elif form == "gate_fractional_power":
        angle = ((a - removed) ** 2.5).sin().subs({removed: b + c})
    elif form in {"reciprocal_power", "gate_reciprocal_power"}:
        exponent = -2 if form == "gate_reciprocal_power" else -0.5
        angle = ((a - removed) ** exponent).subs({removed: b + c})
        values["c"] -= 2
    elif form == "reflected_power":
        angle = (2.0 ** -(a - removed)).subs({removed: b + c})
    elif form == "gate_reflected_power":
        angle = (2.0 ** ((a - removed) ** 2)).subs({removed: b + c})
    elif form == "gate_symbolic_power":
        angle = ((1 + carried) ** (a - removed)).subs({removed: b + c})
        values["carried"] = 2.5
    elif form in {"real_divisor", "gate_real_divisor"}:
        angle = ((a - removed) / -0.3).subs({removed: b + c})
    elif form == "gate_reflected_divisor":
        angle = (2 / (a - removed)).subs({removed: b + c})
        values["c"] -= 2
    else:
        angle = (a - removed).subs({removed: b + c})

    source = QuantumCircuit(1)
    has_gate_definition = form in {
        "gate_scope",
        "gate_function",
        "gate_fractional_power",
        "gate_reciprocal_power",
        "gate_reflected_power",
        "gate_symbolic_power",
        "gate_real_divisor",
        "gate_reflected_divisor",
    }
    if has_gate_definition:
        body = QuantumCircuit(1, name="substituted_phase", global_phase=angle)
        body.x(0)
        source.append(body.to_gate(), [0])
    else:
        source.append(GlobalPhaseGate(angle), [])
    path = tmp_path / "substituted.qasm"
    written = qasm3_text(source)
    if form == "gate_function":
        line = next(line.strip() for line in written.splitlines() if "gphase(" in line)
        phase_call = ast.parse(
            line.removeprefix("gphase(").removesuffix(");"), mode="eval"
        ).body
        assert isinstance(phase_call, ast.Call)
        assert isinstance(phase_call.func, ast.Name) and phase_call.func.id == "sin"
        argument = phase_call.args[0]
        assert isinstance(argument, ast.BinOp) and isinstance(argument.op, ast.Sub)
        assert isinstance(argument.right, ast.BinOp) and isinstance(
            argument.right.op, ast.Add
        )
    path.write_text(written, encoding="utf-8")
    expected = source.assign_parameters(values)
    actual = _load_qasm_circuit(path).assign_parameters(values)
    if has_gate_definition:
        np.testing.assert_allclose(Operator(actual).data, Operator(expected).data)
    else:
        assert (
            actual.data[0].operation.params[0] == expected.data[0].operation.params[0]
        )


@pytest.mark.parametrize("change", ["different", "equivalent", "removed"])
@pytest.mark.parametrize(
    "wrapper",
    [
        "linear",
        "function",
        "fractional_power",
        "reciprocal_power",
        "reflected_power",
        "symbolic_power_base",
        "real_divisor",
        "rational_factor",
        "gate_real_divisor",
    ],
)
def test_qasm3_text_uses_the_symbolic_snapshot_after_substitution_map_changes(
    tmp_path: Path, change: str, wrapper: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    import numpy as np
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    a, b, c, d, removed = map(Parameter, ("a", "b", "c", "d", "removed"))
    bindings = {removed: a - (b + c)}
    expression = d + removed
    if wrapper == "function":
        expression = expression.arctan()
    elif wrapper == "fractional_power":
        expression **= 2.5
    elif wrapper == "reciprocal_power":
        expression **= -0.5
    elif wrapper == "reflected_power":
        expression = 2.0**expression
    elif wrapper == "symbolic_power_base":
        expression = d**expression
    elif wrapper in {"real_divisor", "gate_real_divisor"}:
        expression /= -0.3
    elif wrapper == "rational_factor":
        expression = 2 * expression / -3
    angle = expression.subs(bindings)
    if change == "removed":
        del bindings[removed]
    elif change == "equivalent":
        bindings[removed] = a - b - c
    else:
        bindings[removed] = a - (b - c)
    source = QuantumCircuit(1)
    if wrapper == "gate_real_divisor":
        body = QuantumCircuit(1, name="substituted_phase", global_phase=angle)
        body.x(0)
        source.append(body.to_gate(), [0])
    else:
        source.append(GlobalPhaseGate(angle), [])
    path = tmp_path / "substituted.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    values = {"a": 0.125, "b": 1e16, "c": -1e16, "d": 0.5}
    expected = source.assign_parameters(values)
    actual = _load_qasm_circuit(path).assign_parameters(values)
    if wrapper == "gate_real_divisor":
        np.testing.assert_allclose(Operator(actual).data, Operator(expected).data)
    else:
        assert (
            actual.data[0].operation.params[0] == expected.data[0].operation.params[0]
        )


def test_legacy_phase_replay_bounds_substitution_expansion() -> None:
    from qiskit.circuit import Parameter

    from quport.distributed import _phase_replay_expression

    a, previous = map(Parameter, ("a", "p0"))
    angle = a - previous
    if not hasattr(angle, "_symbol_expr"):
        pytest.skip("only legacy Qiskit replays nested substitution records")
    for index in range(1, 24):
        following = Parameter(f"p{index}")
        angle = angle.subs({previous: following + following})
        previous = following
    assert _phase_replay_expression(angle, legacy=True) is None


def test_qasm3_text_preserves_grouped_subtraction_in_a_gate_definition(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    a, b, c = map(Parameter, "abc")
    body = QuantumCircuit(1, name="phased", global_phase=a - (b + c))
    body.x(0)
    source = QuantumCircuit(1)
    source.append(body.to_gate(), [0])
    path = tmp_path / "definition.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    values = {"a": 0.125, "b": 1e16, "c": -1e16}
    expected = Operator(source.assign_parameters(values)).data[1, 0]
    loaded = _load_qasm_circuit(path)
    actual = Operator(loaded.assign_parameters(values)).data[1, 0]
    assert actual == expected


@pytest.mark.parametrize("product", [False, True])
def test_qasm3_text_preserves_symbolic_arithmetic_for_direct_bind(
    tmp_path: Path, product: bool
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    a, b, c = map(Parameter, "abc")
    angle = a * (b * c) if product else a + (b + c)
    values = (
        {"a": 1e16, "b": 0.1, "c": 0.1}
        if product
        else {
            "a": 1e16,
            "b": -1e16,
            "c": 0.125,
        }
    )
    source = QuantumCircuit(1)
    source.append(GlobalPhaseGate(angle), [])
    path = tmp_path / "grouped.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    loaded = _load_qasm_circuit(path).data[0].operation.params[0]
    expected = angle.bind(
        {parameter: values[parameter.name] for parameter in angle.parameters}
    )
    actual = loaded.bind(
        {parameter: values[parameter.name] for parameter in loaded.parameters}
    )
    assert float(actual) == float(expected)


def test_qasm3_text_keeps_rational_phase_power(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    theta = Parameter("theta")
    circuit = QuantumCircuit(1, global_phase=theta ** (theta / theta / 2))
    path = tmp_path / "rational-power.qasm"
    path.write_text(qasm3_text(circuit), encoding="utf-8")

    loaded = _load_qasm_circuit(str(path))
    assert loaded.assign_parameters({"theta": 2.25}).global_phase == 1.5


def test_qasm3_text_reloads_reciprocal_loop_index_phase(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    circuit = QuantumCircuit(1)
    index = Parameter("i")
    with circuit.for_loop([2, -2], index):
        circuit.append(GlobalPhaseGate(index**-3), [])
        circuit.x(0)

    path = tmp_path / "loop.qasm"
    path.write_text(qasm3_text(circuit), encoding="utf-8")
    loaded = _load_qasm_circuit(str(path))
    values, loaded_index, body = loaded.data[0].operation.params
    assert tuple(values) == (2, -2)
    for value, angle in ((2, 0.125), (-2, -0.125)):
        bound = body.assign_parameters({loaded_index: value})
        assert float(bound.global_phase) == 0.0
        assert bound.data[0].operation.params == [angle]


def test_qasm3_text_reloads_phase_powers_in_custom_gate(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    import numpy as np
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    theta = Parameter("theta")
    definition = QuantumCircuit(1, name="phased_power", global_phase=theta**2)
    definition.x(0)
    circuit = QuantumCircuit(1)
    circuit.append(definition.to_gate(), [0])

    path = tmp_path / "custom.qasm"
    path.write_text(qasm3_text(circuit), encoding="utf-8")
    loaded = _load_qasm_circuit(str(path))
    values = {"theta": -2.8551032227445335e-16}
    np.testing.assert_array_equal(
        Operator(loaded.assign_parameters(values)).data,
        Operator(circuit.assign_parameters(values)).data,
    )


@pytest.mark.parametrize(
    ("function", "value"),
    [
        ("sin", -0.35),
        ("cos", -0.35),
        ("tan", -0.35),
        ("arcsin", -0.35),
        ("arccos", -0.35),
        ("arctan", -0.35),
        ("exp", -0.35),
        ("log", 0.35),
        ("abs", -0.35),
        ("sign", -0.35),
        ("conjugate", -0.35),
    ],
)
def test_qasm3_text_reloads_scalar_phase_functions(
    tmp_path: Path, function: str, value: float
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    theta = Parameter("theta")
    circuit = QuantumCircuit(1, global_phase=getattr(theta, function)())
    source = qasm3_text(circuit)
    if function.startswith("arc"):
        assert f"gphase({function}(" in source
    path = tmp_path / "function.qasm"
    path.write_text(source, encoding="utf-8")

    loaded = _load_qasm_circuit(str(path))
    assert (
        loaded.assign_parameters({"theta": value}).global_phase
        == circuit.assign_parameters({theta: value}).global_phase
    )


def test_qasm3_text_reloads_nonlinear_custom_gate_phase(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    import numpy as np
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    theta, phi = map(Parameter, ("theta", "phi"))
    phase = theta * phi + 1 / (theta + phi + 1) + (theta - phi).sin()
    definition = QuantumCircuit(1, name="nonlinear_phase", global_phase=phase)
    definition.h(0)
    circuit = QuantumCircuit(1)
    circuit.append(definition.to_gate(), [0])
    path = tmp_path / "nonlinear.qasm"
    path.write_text(qasm3_text(circuit), encoding="utf-8")
    restored = _load_qasm_circuit(str(path))

    for values in ({"theta": 0.7, "phi": -0.2}, {"theta": -0.1, "phi": 0.6}):
        np.testing.assert_allclose(
            Operator(restored.assign_parameters(values)).data,
            Operator(circuit.assign_parameters(values)).data,
            rtol=0,
            atol=1e-15,
        )


def test_qasm3_text_preserves_rational_cancellation_inside_custom_gate(
    tmp_path: Path,
) -> None:
    from math import nextafter

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    theta = Parameter("theta")
    body = QuantumCircuit(1, name="rational_phase", global_phase=(theta + 1) / 3)
    body.h(0)
    circuit = QuantumCircuit(1)
    circuit.append(body.to_gate(), [0])
    path = tmp_path / "rational.qasm"
    path.write_text(qasm3_text(circuit), encoding="utf-8")
    restored = _load_qasm_circuit(str(path))

    values = {"theta": nextafter(-1.0, 0.0)}
    actual_gate = restored.assign_parameters(values).data[0].operation
    expected_gate = circuit.assign_parameters(values).data[0].operation
    assert actual_gate.definition.global_phase == expected_gate.definition.global_phase


def test_qasm3_text_reloads_function_phase_after_optional_loop_exit(
    tmp_path: Path,
) -> None:
    from math import sin

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    theta, index = map(Parameter, ("theta", "i"))
    circuit = QuantumCircuit(1, 1)
    with circuit.for_loop([1, 2], index):
        with circuit.if_test((circuit.clbits[0], 1)):
            circuit.break_loop()
        circuit.append(GlobalPhaseGate((theta + index).sin()), [])
        circuit.x(0)
    path = tmp_path / "phase-after-exit.qasm"
    path.write_text(qasm3_text(circuit), encoding="utf-8")

    restored = _load_qasm_circuit(str(path))
    bound = restored.assign_parameters({"theta": 0.125})
    _, loop_index, block = bound.data[0].operation.params
    assert block.assign_parameters({loop_index: 2}).global_phase == 0.0
    assert [item.operation.name for item in block.data] == [
        "if_else",
        "global_phase",
        "x",
    ]
    phase = block.data[1].operation.params[0]
    assert float(phase.bind({loop_index: 2})) == pytest.approx(sin(2.125), abs=1e-15)


def test_qasm3_text_keeps_distinct_phases_in_same_name_gate_definitions() -> None:
    pytest.importorskip("qiskit_qasm3_import")
    import numpy as np
    from qiskit import qasm3
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    plain = QuantumCircuit(1, name="phase_x")
    plain.x(0)
    phased = plain.copy()
    phased.global_phase = 1e-15
    outer = QuantumCircuit(1, name="outer")
    outer.append(plain.to_gate(), [0])
    phased_outer = outer.copy_empty_like()
    phased_outer.append(phased.to_gate(), [0])

    circuit = QuantumCircuit(1)
    circuit.append(outer.to_gate(), [0])
    phased_gate = phased_outer.to_gate()
    circuit.append(phased_gate, [0])
    circuit.append(phased_gate, [0])

    source = qasm3_text(circuit)
    loaded = qasm3.loads(source)
    assert source.count("gphase(1e-15);") == 1
    assert loaded.data[0].operation.name == "outer"
    assert loaded.data[1].operation.name != "outer"
    assert loaded.data[2].operation.name == loaded.data[1].operation.name
    np.testing.assert_array_equal(Operator(loaded).data, Operator(circuit).data)


@pytest.mark.parametrize("representation", ["bound", "symbolic", "nested"])
def test_qasm3_text_preserves_the_axis_of_large_equatorial_rotations(
    tmp_path: Path, representation: str
) -> None:
    import numpy as np
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    angle, axis = Parameter("theta"), Parameter("phi")
    source = QuantumCircuit(1, name="r")
    source.r(angle, axis, 0)
    source.r(0.48, -axis, 0)
    if representation == "nested":
        wrapper = QuantumCircuit(1)
        wrapper.append(source.to_gate(), [0])
        source = wrapper

    values = {"theta": 1e16, "phi": 1e16}
    reference = source.assign_parameters(values)
    path = tmp_path / "rotations.qasm"
    path.write_text(
        qasm3_text(reference if representation == "bound" else source),
        encoding="utf-8",
    )
    reloaded = _load_qasm_circuit(path)
    if representation != "bound":
        reloaded = reloaded.assign_parameters(values)

    np.testing.assert_allclose(
        Operator(reloaded).data, Operator(reference).data, rtol=0, atol=1e-14
    )


@pytest.mark.parametrize("bind_before_export", [False, True])
@pytest.mark.parametrize("control_state", [0, 1])
def test_qasm3_text_preserves_independent_large_cu3_azimuths(
    tmp_path: Path, bind_before_export: bool, control_state: int
) -> None:
    import numpy as np
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import CU3Gate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    theta, phi, lam = map(Parameter, ("theta", "phi", "lam"))
    source = QuantumCircuit(2)
    source.append(CU3Gate(theta, phi, lam, ctrl_state=control_state), [0, 1])
    values = {"theta": 1e16, "phi": 0.3125, "lam": 1e20}
    reference = source.assign_parameters(values)
    path = tmp_path / "controlled.qasm"
    path.write_text(
        qasm3_text(reference if bind_before_export else source), encoding="utf-8"
    )
    reloaded = _load_qasm_circuit(path)
    if not bind_before_export:
        reloaded = reloaded.assign_parameters(values)
    np.testing.assert_allclose(
        Operator(reloaded).data, Operator(reference).data, rtol=0, atol=1e-14
    )


@pytest.mark.parametrize(("modifier", "power"), [("inv", -1), ("pow(-2)", -2)])
def test_qasm3_text_preserves_phase_in_nested_gate_modifiers(
    tmp_path: Path, modifier: str, power: int
) -> None:
    import numpy as np
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    path = tmp_path / "source.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; input float[64] alpha; qubit[3] q;'
        " gate g(a) w { gphase(a); x w; }"
        f" negctrl @ {modifier} @ ctrl @ g(alpha) q[0], q[1], q[2];",
        encoding="utf-8",
    )
    source = _load_qasm_circuit(path)
    angle = 0.375
    phase = np.exp(1j * power * angle)
    expected = np.eye(8, dtype=complex)
    if power % 2:
        expected[2, 2] = expected[6, 6] = 0
        expected[2, 6] = expected[6, 2] = phase
    else:
        expected[2, 2] = expected[6, 6] = phase
    path.write_text(qasm3_text(source), encoding="utf-8")
    for circuit in (source, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"alpha": angle})
        np.testing.assert_allclose(Operator(bound).data, expected, rtol=0, atol=1e-14)


def test_saved_mcphase_manifest_keeps_distinct_call_expressions(tmp_path: Path) -> None:
    import json
    from dataclasses import replace

    import numpy as np
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import MCPhaseGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    alpha, beta = Parameter("alpha"), Parameter("beta")
    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    source = QuantumCircuit(arch.n_phys)
    for angle in (-alpha + 0.25 * beta, 2 * alpha):
        gate = MCPhaseGate(angle, 1, ctrl_state=0)
        assert gate.definition is not None
        source.append(gate, [0, other])
    program = split_into_qpus(source, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    records = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    manifest = [
        replace(operation, params=tuple(record["params"]))
        for operation, record in zip(program.remote_ops, records, strict=True)
    ]
    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    merged = reassemble_distributed_program(
        _load_qasm_circuit(path), local, manifest, arch
    )
    bound = merged.assign_parameters({"alpha": 0.375, "beta": -0.125})
    phase = np.exp(1j * (0.375 - 0.125 / 4))
    expected = np.diag(
        [
            phase if index >> other & 1 and not index & 1 else 1
            for index in range(1 << arch.n_phys)
        ]
    )
    np.testing.assert_allclose(Operator(bound).data, expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("conditioned", [False, True])
@pytest.mark.parametrize("angle_form", ["literal", "parameter", "product"])
def test_persisted_open_controlled_phase_checks_the_executable_body(
    tmp_path: Path, conditioned: bool, angle_form: str
) -> None:
    import json
    import re
    from dataclasses import replace

    import numpy as np
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import CPhaseGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport._phase import (
        _DeferredControlledPhaseGate,
        _symbolic_phase_scale_loses_small_inputs,
    )
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        RemoteOp,
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    theta = Parameter("theta")
    angle = 0.375
    symbolic = angle_form != "literal"
    multiplier = -3 if angle_form == "product" else 1
    mapped = QuantumCircuit(arch.n_phys, int(conditioned))
    argument = theta if symbolic else angle
    if angle_form == "product":
        argument = multiplier * theta
    gate = CPhaseGate(argument, ctrl_state=0)
    if conditioned:
        with mapped.if_test((mapped.clbits[0], True)):
            mapped.append(gate, [0, other])
    else:
        mapped.append(gate, [0, other])

    program = split_into_qpus(mapped, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    proof = record["control"]["body_gates"][0] if conditioned else record
    assert len(proof["definition_sha256"]) == 64
    manifest = replace(
        program.remote_ops[0],
        params=tuple(record["params"]),
        control=record.get("control"),
        definition_sha256=record.get("definition_sha256"),
    )
    if conditioned:
        legacy = replace(manifest, control={**record["control"], "body_gates": []})
    else:
        legacy = replace(manifest, definition_sha256=None)
    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    original = qasm3_text(mapped)
    path = tmp_path / "mapped.qasm"
    path.write_text(original, encoding="utf-8")
    loaded = _load_qasm_circuit(path)

    def replay(saved: RemoteOp) -> QuantumCircuit:
        return reassemble_distributed_program(loaded, local, [saved], arch)

    def compare(
        circuit: QuantumCircuit, value: float, tolerance: float = 1e-14
    ) -> None:
        if symbolic:
            circuit = circuit.assign_parameters({"theta": value})
        wires = list(range(circuit.num_qubits))
        if conditioned:
            instruction = circuit.data[0]
            wires = [circuit.find_bit(qubit).index for qubit in instruction.qubits]
            circuit = instruction.operation.blocks[0]
        control, target = (wires.index(phys) for phys in (0, other))
        expected = np.diag(
            [
                (
                    np.exp(1j * (multiplier * value))
                    if index >> target & 1 and not index >> control & 1
                    else 1
                )
                for index in range(1 << circuit.num_qubits)
            ]
        )
        np.testing.assert_allclose(
            Operator(circuit).data, expected, rtol=0, atol=tolerance
        )

    merged = replay(manifest)
    if angle_form == "product":
        operation = merged.data[0].operation
        if conditioned:
            operation = operation.blocks[0].data[0].operation
        needs_upgrade = _symbolic_phase_scale_loses_small_inputs()
        assert isinstance(operation, _DeferredControlledPhaseGate) == needs_upgrade
        if needs_upgrade:
            path.write_text(qasm3_text(merged), encoding="utf-8")
            compare(_load_qasm_circuit(path), 1e-16, 1e-28)
        for value in (1e-16, 5e-309, float(2**53 + 2)):
            compare(replay(manifest), value, value * 1e-12 if value <= 1e-16 else 1e-14)
    compare(merged, angle)
    compare(replay(legacy), angle)

    message = (
        "different classical control" if conditioned else "different gate definition"
    )
    for changed in (
        re.sub(r"(?m)^(  cp\()(\w+)(\) )", r"\1-\2\3", original, count=1),
        original.replace("  x _gate_q_0;", "  x _gate_q_1;", 2),
    ):
        assert changed != original
        path.write_text(changed, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            reassemble_distributed_program(
                _load_qasm_circuit(path), local, [manifest], arch
            )


@pytest.mark.parametrize("conditioned", [False, True])
def test_saved_open_controlled_phase_keeps_same_named_custom_gate_distinct(
    tmp_path: Path, conditioned: bool
) -> None:
    from contextlib import nullcontext
    from dataclasses import replace

    import numpy as np
    from qiskit.circuit.library import CPhaseGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text, reassemble_distributed_program

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    source = QuantumCircuit(arch.n_phys, int(conditioned))
    authored = QuantumCircuit(2, name="cp_o0")
    authored.x(0)
    authored.cp(-0.25, 0, 1)
    authored.x(0)
    with source.if_test((source.clbits[0], True)) if conditioned else nullcontext():
        for gate in (CPhaseGate(0.375, ctrl_state=0), authored.to_gate()):
            source.append(gate, [0, other])
    program = split_into_qpus(source, arch)
    if conditioned:
        (entry,) = program.remote_ops
        native, custom = entry.control["body_gates"]
        assert native["gate"] == "cp_o0"
        assert "gate" not in custom
        assert native["definition_sha256"] != custom["definition_sha256"]
    else:
        native, custom = program.remote_ops
        assert native.name == custom.name == "cp_o0"
        assert native.definition_sha256 != custom.definition_sha256
    manifest = [
        replace(entry, params=tuple(entry.to_dict()["params"]))
        for entry in program.remote_ops
    ]
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    calls = loaded.data[0].operation.blocks[0].data if conditioned else loaded.data
    assert calls[0].operation.name != calls[1].operation.name
    merged = reassemble_distributed_program(
        loaded, program.local_circuits, manifest, arch
    )
    if conditioned:
        source = source.data[0].operation.blocks[0]
        merged = merged.data[0].operation.blocks[0]
    np.testing.assert_allclose(
        Operator(merged).data, Operator(source).data, rtol=0, atol=1e-14
    )


@pytest.mark.parametrize("boxed", [False, True])
@pytest.mark.parametrize("kind", ["stock", "cold", "warmed", "cached", "renamed"])
def test_qasm3_text_uses_native_unitary_storage(
    tmp_path: Path, boxed: bool, kind: str
) -> None:
    import numpy as np
    from qiskit.circuit.library import UnitaryGate, XGate, ZGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    stored = XGate().to_matrix()
    override = ZGate().to_matrix()

    class MatrixOverride(UnitaryGate):
        def to_matrix(self) -> np.ndarray:
            return override

        def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
            matrix = np.asarray(override, dtype=dtype)
            return matrix.copy() if copy else matrix

    if kind in {"stock", "cached"}:
        operation = UnitaryGate(stored)
    else:
        operation = MatrixOverride(stored)
    if kind == "warmed":
        assert operation.definition is not None
    if kind == "cached":
        definition = QuantumCircuit(1)
        definition.z(0)
        operation.definition = definition
    if kind == "renamed":
        operation.name = "authored_unitary"

    source = QuantumCircuit(1)
    if boxed:
        with source.box():
            source.append(operation, [0], copy=False)
    else:
        source.append(operation, [0], copy=False)
    path = tmp_path / "matrix.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    restored = _load_qasm_circuit(path)
    if boxed:
        restored = restored.data[0].operation.blocks[0]
    expected = override if kind == "renamed" else stored
    if kind == "renamed":
        assert restored.data[0].operation.name == "authored_unitary"
    np.testing.assert_allclose(Operator(restored).data, expected, rtol=0, atol=1e-15)
    if kind in {"cached", "warmed"}:
        np.testing.assert_allclose(
            Operator(operation.definition).data, override, rtol=0, atol=1e-15
        )


def test_qasm3_text_uses_renamed_unitary_definition_when_matrix_unavailable(
    tmp_path: Path,
) -> None:
    import numpy as np
    from qiskit.circuit.library import HGate, UnitaryGate, XGate
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    class DefinitionOnly(UnitaryGate):
        def to_matrix(self) -> np.ndarray:
            raise QiskitError("matrix unavailable")

    gate = DefinitionOnly(XGate().to_matrix())
    gate.name = "definition_only"
    definition = QuantumCircuit(1)
    definition.h(0)
    gate.definition = definition
    source = QuantumCircuit(1)
    source.append(gate, [0], copy=False)

    path = tmp_path / "definition.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    restored = _load_qasm_circuit(path)
    assert restored.data[0].operation.name == "definition_only"
    np.testing.assert_allclose(
        Operator(restored).data, HGate().to_matrix(), rtol=0, atol=1e-15
    )


@pytest.mark.parametrize("boxed", [False, True])
def test_qasm3_text_reports_nonfinite_native_unitary_angles(boxed: bool) -> None:
    from qiskit.circuit.library import UnitaryGate

    from quport.distributed import qasm3_text

    operation = UnitaryGate([[float("nan"), 0.0], [0.0, 1.0]], check_input=False)
    source = QuantumCircuit(1)
    if boxed:
        with source.box():
            source.append(operation, [0])
    else:
        source.append(operation, [0])

    with pytest.raises(ValueError, match="must be a finite real value in OpenQASM 3"):
        qasm3_text(source)


def test_qasm3_text_honors_authored_mcphase_definition(tmp_path: Path) -> None:
    import numpy as np
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import MCPhaseGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    theta = Parameter("theta")
    definition = QuantumCircuit(2)
    definition.p(-2 * theta, 0)
    gate = MCPhaseGate(-theta, 1)
    gate.definition = definition
    source = QuantumCircuit(2)
    source.append(gate, source.qubits)
    path = tmp_path / "authored.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    loaded = _load_qasm_circuit(path).assign_parameters({"theta": 0.375})
    phase = np.exp(-0.75j)
    np.testing.assert_allclose(
        Operator(loaded).data, np.diag([1, phase, 1, phase]), rtol=0, atol=1e-14
    )


@pytest.mark.parametrize("form", ["stock", "authored", "tiny explicit", "tiny stock"])
def test_qasm3_text_preserves_native_diagonal_gate_phases(
    tmp_path: Path, form: str
) -> None:
    import numpy as np
    from qiskit.circuit.library import DiagonalGate, GlobalPhaseGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    tiny = -1e-17
    angles = (
        [tiny] * 8
        if form == "tiny stock"
        else [0.9, -2.7, 0.3, 0.5, 2.8, -1.8, 0.2, 1.1]
    )
    entries = np.exp(1j * np.array(angles))
    gate = DiagonalGate(entries)
    if form in ("authored", "tiny explicit"):
        definition = QuantumCircuit(3)
        definition.z(2)
        phase = tiny if form == "tiny explicit" else 0.375
        if form == "tiny explicit":
            definition.append(GlobalPhaseGate(phase), [])
        else:
            definition.global_phase = phase
        gate.definition = definition
        expected = np.diag([1] * 4 + [-1] * 4) * np.exp(1j * phase)
    else:
        expected = np.diag(entries)
    source = QuantumCircuit(3)
    source.append(gate, source.qubits)
    if form == "tiny stock":
        # Preserve what the native definition executes, including any SDK
        # normalization of a negative phase before the exporter sees it.
        expected = np.eye(8) * np.exp(1j * gate.definition.global_phase)
    path = tmp_path / "diagonal.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    np.testing.assert_allclose(
        Operator(_load_qasm_circuit(path)).data,
        expected,
        rtol=0,
        atol=1e-19 if form.startswith("tiny") else 1e-14,
    )


def test_saved_diagonal_manifest_checks_payload_and_exported_phase(
    tmp_path: Path,
) -> None:
    import json
    from dataclasses import replace

    import numpy as np
    from qiskit.circuit.library import DiagonalGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys)
    source.h(0)
    source.append(DiagonalGate(np.exp(1j * np.array([0.1, 0.2, 0.3, 0.4]))), [0, 1])
    entries = np.exp(1j * np.array([0.8, -0.75, 2.4, -2.2]))
    source.append(DiagonalGate(entries), [1, arch.block_of_qpu(1).compute[0]])
    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert all(entry["type"] == "complex" for entry in record["params"])
    remote = replace(
        program.remote_ops[0],
        params=tuple(record["params"]),
        definition_sha256=record["definition_sha256"],
    )
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    for mapped in (source, reloaded):
        merged = reassemble_distributed_program(mapped, local, [remote], arch)
        np.testing.assert_allclose(
            Operator(merged).data, Operator(source).data, rtol=0, atol=1e-14
        )

    different_diagonal = replace(remote, params=(1 + 0j, *remote.params[1:]))
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(reloaded, local, [different_diagonal], arch)

    changed = source.copy()
    shifted = DiagonalGate(entries)
    shifted.definition.global_phase += 0.125
    changed.data[2] = changed.data[2].replace(operation=shifted)
    path.write_text(qasm3_text(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="different gate definition"):
        reassemble_distributed_program(_load_qasm_circuit(path), local, [remote], arch)


@pytest.mark.parametrize("threshold", [1000, 1])
def test_bundle_round_trips_native_permutation(tmp_path: Path, threshold: int) -> None:
    import json
    from dataclasses import replace

    import numpy as np
    from qiskit.circuit.library import PermutationGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(3, 1)
    wires = [arch.block_of_qpu(qpu).compute[0] for qpu in [2, 0, 1]]
    source = QuantumCircuit(arch.n_phys)
    source.x(wires[0])
    source.append(PermutationGate([1, 2, 0]), wires)
    program = split_into_qpus(source, arch)
    with np.printoptions(threshold=threshold, edgeitems=1):
        files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    (live,) = program.remote_ops
    assert record["params"] == [{"type": "ndarray", "repr": "[1 2 0]"}]
    assert record.get("definition_sha256") is None
    saved = replace(live, params=tuple(record["params"]))
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    mapped = tmp_path / "mapped.qasm"
    text = qasm3_text(source)
    mapped.write_text(text, encoding="utf-8")
    loaded = _load_qasm_circuit(mapped)

    expected = Operator(source).data
    for reference in (source, loaded):
        for remote in (live, saved):
            merged = reassemble_distributed_program(reference, local, [remote], arch)
            np.testing.assert_array_equal(Operator(merged).data, expected)

    for unverified_params in (
        (np.array([2, 0, 1]),),
        ({"type": "ndarray", "repr": "[2 0 1]"},),
        ({"type": "ndarray", "repr": "[1 ... 0]"},),
    ):
        wrong = replace(saved, params=unverified_params)
        for reference, diagnostic in (
            (source, "gives parameters"),
            (loaded, "names gate"),
        ):
            with pytest.raises(ValueError, match=diagnostic):
                reassemble_distributed_program(reference, local, [wrong], arch)

    lines = text.splitlines(keepends=True)
    lines.pop(
        next(i for i, line in enumerate(lines) if line.lstrip().startswith("swap "))
    )
    mapped.write_text("".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match="names gate"):
        reassemble_distributed_program(_load_qasm_circuit(mapped), local, [saved], arch)


def test_bundle_preserves_the_native_qft_over_a_cached_definition(
    tmp_path: Path,
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit import Gate
    from qiskit.circuit.library import QFTGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    wires = [arch.block_of_qpu(qpu).compute[0] for qpu in (0, 1)]
    override = QuantumCircuit(2)
    override.z(0)
    qft = QFTGate(2)
    qft.definition = override
    source = QuantumCircuit(arch.n_phys)
    source.append(qft, wires)
    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (live,) = program.remote_ops
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert len(record["definition_sha256"]) == 64
    saved = replace(live, params=tuple(record["params"]))
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    merged = reassemble_distributed_program(loaded, local, [saved], arch)
    np.testing.assert_allclose(
        Operator(merged).data, Operator(source).data, rtol=0, atol=1e-15
    )
    assert qft.definition == override

    wrong = QuantumCircuit(arch.n_phys)
    ordinary = Gate("qft", 2, [])
    ordinary.definition = override
    wrong.append(ordinary, wires)
    path.write_text(qasm3_text(wrong), encoding="utf-8")
    with pytest.raises(ValueError, match="different gate definition"):
        reassemble_distributed_program(_load_qasm_circuit(path), local, [saved], arch)


@pytest.mark.parametrize("scope", ["if", "for", "box"])
@pytest.mark.parametrize(
    ("kind", "wrapped"),
    [
        ("permutation", False),
        ("permutation", True),
        ("qft", False),
        ("qft", True),
        ("rxx", False),
        ("ryy", False),
        ("rzz", False),
        ("rzx", False),
    ],
)
def test_remote_control_bundle_round_trips_portable_native_gates(
    tmp_path: Path, scope: str, kind: str, wrapped: bool
) -> None:
    import json
    from dataclasses import replace

    import numpy as np
    from qiskit.circuit import Gate
    from qiskit.circuit.library import (
        PermutationGate,
        QFTGate,
        RXXGate,
        RYYGate,
        RZXGate,
        RZZGate,
    )
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(3, 1)
    wires = [arch.block_of_qpu(qpu).compute[0] for qpu in [2, 0, 1]]
    rotations = {"rxx": RXXGate, "ryy": RYYGate, "rzx": RZXGate, "rzz": RZZGate}

    def make_source(*, changed: bool = False) -> QuantumCircuit:
        source = QuantumCircuit(arch.n_phys, 1)
        gate: Gate
        if kind == "permutation":
            gate = PermutationGate([2, 0, 1] if changed else [1, 2, 0])
        elif kind == "qft":
            # The cached body differs from native execution. Only the plain
            # gate should export that body instead of the stock transform.
            gate = Gate("qft", 3, []) if changed else QFTGate(3)
            definition = QuantumCircuit(3)
            definition.z(0)
            gate.definition = definition
        else:
            gate = rotations[kind](0.625 if changed else 0.375)
        if wrapped:
            definition = QuantumCircuit(3, name="wrapper")
            definition.append(gate, [0, 1, 2])
            definition.x(0)
            gate = definition.to_gate()
        scopes = {
            "if": lambda: source.if_test((source.clbits[0], False)),
            "for": lambda: source.for_loop(range(2)),
            "box": lambda: source.box(duration=5, unit="ns"),
        }
        with scopes[scope]():
            source.append(gate, wires[: gate.num_qubits])
            source.z(wires[0])
        return source

    def body_operator(circuit: QuantumCircuit) -> Operator:
        (item,) = circuit.data
        body = QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
        body.compose(
            item.operation.blocks[0],
            [circuit.find_bit(bit).index for bit in item.qubits],
            [circuit.find_bit(bit).index for bit in item.clbits],
            inplace=True,
        )
        return Operator(body)

    source = make_source()
    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (live,) = program.remote_ops
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    control = record["control"]
    native, standard = control["body_gates"]
    assert native["instruction"] == 0
    assert len(native["definition_sha256"]) == 64
    if kind in rotations:
        assert native["gate"] == kind
        assert native["angles"] == [0.375]
    assert standard == {"block": 0, "instruction": 1, "gate": "z", "angles": []}
    saved = replace(live, params=tuple(record["params"]), control=control)
    legacy = replace(saved, control=control | {"body_gates": [standard]})
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }

    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)
    path.write_text(original, encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    expected = body_operator(source).data
    tolerance = 0 if kind == "permutation" else 2e-15
    for remote in (live, saved, legacy):
        merged = reassemble_distributed_program(loaded, local, [remote], arch)
        np.testing.assert_allclose(
            body_operator(merged).data, expected, rtol=0, atol=tolerance
        )

    if kind in rotations:
        wrong_angles = replace(
            saved,
            control=control | {"body_gates": [native | {"angles": [0.625]}, standard]},
        )
        with pytest.raises(ValueError, match="different .*body gates"):
            reassemble_distributed_program(loaded, local, [wrong_angles], arch)
        changed_body = original.replace("rz(", "rx(", 1)
        assert changed_body != original
        path.write_text(changed_body, encoding="utf-8")
        with pytest.raises(ValueError, match="different .*body gates"):
            reassemble_distributed_program(
                _load_qasm_circuit(path), local, [saved], arch
            )

    changed = make_source(changed=True)
    assert not np.allclose(body_operator(changed).data, expected, rtol=0, atol=2e-15)
    path.write_text(qasm3_text(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="different .*body gates"):
        reassemble_distributed_program(_load_qasm_circuit(path), local, [saved], arch)
    (different,) = split_into_qpus(changed, arch).remote_ops
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(
            loaded, local, [replace(live, params=different.params)], arch
        )


@pytest.mark.parametrize("width", [1, 2, 3])
@pytest.mark.parametrize(
    ("scope", "name"),
    [
        ("box", "unitary"),
        ("if", "unitary"),
        ("for", "unitary"),
        ("if", "diagonal"),
        ("box", "matrix+angle"),
    ],
)
@pytest.mark.parametrize("wrapped", [False, True])
def test_remote_control_bundle_proves_packed_unitary_matrix_and_body(
    tmp_path: Path, width: int, scope: str, wrapped: bool, name: str
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit import Gate
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Operator, random_unitary

    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(3, 1)
    wires = [arch.block_of_qpu(qpu).compute[0] for qpu in [2, 0, 1]]
    matrix = random_unitary(1 << width, seed=222).data

    def source(value: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(arch.n_phys, 1)
        gate: Gate = UnitaryGate(value)
        gate.name = name
        gate.definition = QuantumCircuit(width)
        gate.definition.z(0)  # Native execution uses the packed matrix.
        if wrapped:
            wrapper = QuantumCircuit(width, name="matrix_wrapper", global_phase=0.125)
            wrapper.h(0)
            wrapper.append(gate, wrapper.qubits)
            wrapper.z(width - 1)
            gate = wrapper.to_gate()
        scopes = {
            "box": lambda: circuit.box(duration=5, unit="ns"),
            "if": lambda: circuit.if_test((circuit.clbits[0], False)),
            "for": lambda: circuit.for_loop(range(2)),
        }
        with scopes[scope]():
            circuit.append(gate, wires[:width])
            circuit.z(wires[-1])  # Keep the one-wire fixture remote too.
        return circuit

    def body_matrix(circuit: QuantumCircuit) -> np.ndarray:
        (item,) = circuit.data
        body = QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
        body.compose(
            item.operation.blocks[0],
            [circuit.find_bit(bit).index for bit in item.qubits],
            [circuit.find_bit(bit).index for bit in item.clbits],
            inplace=True,
        )
        return Operator(body).data

    mapped = source(matrix)
    program = split_into_qpus(mapped, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    (live,) = program.remote_ops
    (record,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    control = record["control"]
    certificate, standard = control["body_gates"]
    (component,) = certificate["unitaries"]
    assert component["path"] == ([1] if wrapped else [])
    assert len(component["matrix"]) == 1 << width
    assert len(component["body_sha256"]) == len(certificate["definition_sha256"]) == 64
    saved = replace(live, params=tuple(record["params"]), control=control)
    legacy = replace(saved, control=control | {"body_gates": [standard]})
    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    artifact = tmp_path / "mapped.qasm"
    artifact.write_text(qasm3_text(mapped), encoding="utf-8")
    loaded = _load_qasm_circuit(artifact)
    expected = body_matrix(mapped)
    for reference in (mapped, loaded):
        for remote in (live, saved, legacy):
            merged = reassemble_distributed_program(reference, local, [remote], arch)
            np.testing.assert_allclose(
                body_matrix(merged), expected, rtol=0, atol=2e-14
            )

    # Qiskit considers the nearby live circuits equal, but the packed matrix
    # still differs. Changing the matrix claim alone also invalidates its digest.
    shifted = source(np.exp(1e-13j) * matrix)
    (different,) = split_into_qpus(shifted, arch).remote_ops
    wrong_live = replace(live, params=different.params)
    for reference in (mapped, loaded):
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(reference, local, [wrong_live], arch)
    nearby = different.to_dict()["control"]["body_gates"][0]["unitaries"][0]["matrix"]
    wrong_evidence = certificate | {"unitaries": [component | {"matrix": nearby}]}
    wrong_saved = replace(
        saved, control=control | {"body_gates": [wrong_evidence, standard]}
    )
    with pytest.raises(ValueError, match="different .*body gates"):
        reassemble_distributed_program(loaded, local, [wrong_saved], arch)

    artifact.write_text(qasm3_text(source(np.eye(1 << width))), encoding="utf-8")
    with pytest.raises(ValueError, match="different .*body gates"):
        reassemble_distributed_program(
            _load_qasm_circuit(artifact), local, [saved], arch
        )


def test_unitary_bundle_memoizes_shared_matrix_free_definitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qiskit.circuit import Gate
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Operator

    from quport import distributed

    arch = _wide_gate_arch(2, 1)
    wires = [arch.block_of_qpu(qpu).compute[0] for qpu in (0, 1)]
    leaf = QuantumCircuit(2, name="ordinary")
    leaf.x(0)
    ordinary = leaf.to_gate()
    for level in range(12):
        definition = QuantumCircuit(2)
        for _ in range(2):
            definition.append(ordinary, [0, 1], copy=False)
        ordinary = Gate(f"repeated_{level}", 2, [])
        ordinary.definition = definition

    matrix = np.diag([1, 1, 1, -1])
    wrapper = QuantumCircuit(2, name="matrix_wrapper")
    wrapper.append(UnitaryGate(matrix), [0, 1])
    wrapper.append(ordinary, [0, 1])
    mapped = QuantumCircuit(arch.n_phys)
    with mapped.box():
        mapped.append(wrapper.to_gate(), wires)

    digest_count = 0
    sha256 = distributed.hashlib.sha256

    def count_digest(*args: Any, **kwargs: Any) -> Any:
        nonlocal digest_count
        digest_count += 1
        return sha256(*args, **kwargs)

    monkeypatch.setattr(distributed.hashlib, "sha256", count_digest)
    program = split_into_qpus(mapped, arch)
    # Each ordinary definition should be visited once, even though its uses
    # expand to thousands of operations in the enclosing gate.
    assert digest_count < 100
    (live,) = program.remote_ops
    assert len(live.to_dict()["control"]["body_gates"][0]["unitaries"]) == 1
    digest_count = 0
    merged = distributed.reassemble_distributed_program(
        mapped, program.local_circuits, [live], arch
    )
    assert digest_count < 100
    expected = QuantumCircuit(arch.n_phys)
    expected.append(UnitaryGate(matrix), wires)
    actual = QuantumCircuit(arch.n_phys)
    (item,) = merged.data
    actual.compose(
        item.operation.blocks[0],
        qubits=[merged.find_bit(bit).index for bit in item.qubits],
        inplace=True,
    )
    np.testing.assert_allclose(
        Operator(actual).data, Operator(expected).data, rtol=0, atol=1e-14
    )


def test_unitary_bundle_proves_the_correct_use_of_a_shared_definition(
    tmp_path: Path,
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit import Gate
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport import distributed
    from quport.cli import _load_qasm_circuit

    arch = _wide_gate_arch(2, 1)
    wires = [arch.block_of_qpu(qpu).compute[0] for qpu in (0, 1)]
    unitary = UnitaryGate(np.diag([1, 1, 1, -1]))
    portable = Gate("unitary", 2, [])
    portable.definition = unitary.definition
    ordinary = QuantumCircuit(2, name="ordinary_branch")
    ordinary.append(portable, [0, 1])
    certified = QuantumCircuit(2, name="certified_branch")
    certified.append(unitary, [0, 1])
    wrapper = QuantumCircuit(2, name="matrix_wrapper")
    wrapper.append(ordinary.to_gate(), [0, 1])
    wrapper.append(certified.to_gate(), [0, 1])
    mapped = QuantumCircuit(arch.n_phys)
    with mapped.box():
        mapped.append(wrapper.to_gate(), wires)

    program = split_into_qpus(mapped, arch)
    files = distributed.write_distributed_program(program, tmp_path / "bundle")
    (live,) = program.remote_ops
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    (gate,) = record["control"]["body_gates"]
    assert [part["path"] for part in gate["unitaries"]] == [[1, 0]]
    saved = replace(live, params=tuple(record["params"]), control=record["control"])
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(distributed.qasm3_text(mapped), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    # Consolidate the equivalent definitions after import. The second use of
    # the same definition still needs its own matrix proof.
    portable_wrapper = loaded.data[0].operation.blocks[0].data[0].operation
    definition = portable_wrapper.definition
    shared = definition.copy_empty_like()
    first = definition.data[0].operation
    for item in definition.data:
        shared.append(first, item.qubits, copy=False)
    portable_wrapper.definition = shared
    expected = Operator(mapped.data[0].operation.blocks[0]).data
    for remote in (live, saved):
        merged = distributed.reassemble_distributed_program(
            loaded, local, [remote], arch
        )
        np.testing.assert_allclose(
            Operator(merged.data[0].operation.blocks[0]).data,
            expected,
            rtol=0,
            atol=1e-14,
        )


@pytest.mark.parametrize("phase_form", ["header", "scalar_before", "tiny_after"])
def test_unitary_bundle_preserves_scalar_phases_in_a_plain_diagonal_wrapper(
    tmp_path: Path, phase_form: str
) -> None:
    import hashlib
    import json
    from dataclasses import replace

    from qiskit.circuit.library import GlobalPhaseGate, UnitaryGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport import distributed
    from quport.cli import _load_qasm_circuit

    arch = _wide_gate_arch(2, 1)
    wires = [arch.block_of_qpu(qpu).compute[0] for qpu in (0, 1)]
    matrix = np.diag([1, 1, 1, -1]).astype(complex)
    phase = -1e-17 if phase_form == "tiny_after" else 0.125

    def source(angle: float) -> QuantumCircuit:
        wrapper = QuantumCircuit(2, name="diagonal")
        if phase_form == "header":
            wrapper.global_phase = angle
        elif phase_form == "scalar_before" and angle:
            wrapper.append(GlobalPhaseGate(angle), [])
        wrapper.append(UnitaryGate(matrix), [0, 1])
        if phase_form == "tiny_after" and angle:
            wrapper.append(GlobalPhaseGate(angle), [])
        circuit = QuantumCircuit(arch.n_phys)
        with circuit.box():
            circuit.append(wrapper.to_gate(), wires)
        return circuit

    mapped = source(phase)
    program = split_into_qpus(mapped, arch)
    files = distributed.write_distributed_program(program, tmp_path / "bundle")
    (live,) = program.remote_ops
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    control = record["control"]
    (gate,) = control["body_gates"]
    (component,) = gate["unitaries"]
    assert component["path"] == [0]
    saved = replace(live, params=tuple(record["params"]), control=control)
    manifests = [live, saved]
    if phase_form == "header":
        # Older manifests wrote the header as a trailing float instead of an
        # exact phase sum, while binding the same packed leaf and body digest.
        leaf_digest = distributed._unitary_definition_digest(
            component["body_sha256"], matrix
        )
        payload = [2, [{"qubits": [0, 1], "definition_sha256": leaf_digest}], phase]
        encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode(
            "ascii"
        )
        legacy_digest = hashlib.sha256(encoded).hexdigest()
        assert legacy_digest != gate["definition_sha256"]
        old = control | {"body_gates": [gate | {"definition_sha256": legacy_digest}]}
        manifests.extend([replace(live, control=old), replace(saved, control=old)])

    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(distributed.qasm3_text(mapped), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    expected = Operator(mapped.data[0].operation.blocks[0]).data
    for remote in manifests:
        merged = distributed.reassemble_distributed_program(
            loaded, local, [remote], arch
        )
        np.testing.assert_allclose(
            Operator(merged.data[0].operation.blocks[0]).data,
            expected,
            rtol=0,
            atol=1e-14,
        )

    path.write_text(distributed.qasm3_text(source(0)), encoding="utf-8")
    with pytest.raises(ValueError, match="different .*body gates"):
        distributed.reassemble_distributed_program(
            _load_qasm_circuit(path), local, [saved], arch
        )


def test_bundle_round_trips_native_pauli_words(tmp_path: Path) -> None:
    import json
    from dataclasses import replace

    import numpy as np
    from qiskit.circuit.library import PauliGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys)
    source.h(0)
    pauli = PauliGate("XZ")
    # The native operation uses the Pauli word even with a cached definition.
    pauli.definition = QuantumCircuit(2)
    source.append(pauli, [0, 1])
    source.append(PauliGate("YY"), [1, arch.block_of_qpu(1).compute[0]])
    source.append(PauliGate("IZ"), [0, 1])
    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert record["params"] == ["YY"]
    op = program.remote_ops[0]
    remote = replace(
        op,
        params=tuple(record["params"]),
        definition_sha256=record["definition_sha256"],
    )
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    legacy = replace(op, params=("YY",), definition_sha256=None)
    for mapped, manifest in (
        (source, remote),
        (reloaded, remote),
        (source, legacy),
        (reloaded, legacy),
    ):
        merged = reassemble_distributed_program(mapped, local, [manifest], arch)
        np.testing.assert_allclose(
            Operator(merged).data, Operator(source).data, rtol=0, atol=1e-14
        )
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(
            reloaded, local, [replace(remote, params=("XX",))], arch
        )
    with pytest.raises(ValueError, match="names gate|gives parameters"):
        reassemble_distributed_program(
            reloaded, local, [replace(legacy, params=("XX",))], arch
        )

    changed = source.copy()
    changed.data[2] = changed.data[2].replace(operation=PauliGate("YI"))
    path.write_text(qasm3_text(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="different gate definition"):
        reassemble_distributed_program(_load_qasm_circuit(path), local, [remote], arch)
    with pytest.raises(ValueError, match="names gate|gives parameters"):
        reassemble_distributed_program(_load_qasm_circuit(path), local, [legacy], arch)


@pytest.mark.parametrize(
    ("word", "controls", "state", "custom_definition"),
    [
        ("X", 1, 1, False),
        ("XZY", 1, 0, False),
        ("XYZ", 2, 1, False),
        ("Y", 3, 1, False),
        ("XZ", 3, 7, False),
        ("Y", 4, 15, False),
        ("XZ", 4, 5, False),
        ("Y", 5, 21, False),
        ("Z", 6, 63, False),
        ("ZY", 1, 1, True),
    ],
)
def test_bundle_round_trips_controlled_pauli_words(
    tmp_path: Path, word: str, controls: int, state: int, custom_definition: bool
) -> None:
    import json
    from dataclasses import replace

    from numpy.testing import assert_allclose
    from qiskit.circuit.library import PauliGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport._qiskit_compat import _legacy_mcx_synthesis
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    with _legacy_mcx_synthesis():
        gate = PauliGate(word).control(controls, ctrl_state=state, annotated=False)
    arch = _wide_gate_arch(2, 3 if gate.num_qubits > 6 else 2)
    if custom_definition:
        definition = gate.definition.copy()
        definition.h(0)
        gate.definition = definition
    source = QuantumCircuit(arch.n_phys)
    source.h(1)
    operands = [3, 0, 4, 1, 5, 2, 6][: gate.num_qubits]
    source.append(gate, operands)
    source.z(3)
    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert record["params"] == [word]
    (live,) = program.remote_ops
    assert live.params == (word,)
    remote = replace(
        live,
        params=tuple(record["params"]),
        definition_sha256=record["definition_sha256"],
    )
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    path = tmp_path / "mapped.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    assert not reloaded.data[1].operation.params
    expected = Operator(source).data
    assert_allclose(Operator(reloaded).data, expected, rtol=0, atol=1e-14)
    legacy = replace(live, definition_sha256=None)
    cases = [(source, remote), (reloaded, remote), (source, legacy)]
    if not custom_definition:
        cases.append((reloaded, legacy))
    for mapped, manifest in cases:
        merged = reassemble_distributed_program(mapped, local, [manifest], arch)
        assert_allclose(Operator(merged).data, expected, rtol=0, atol=1e-14)
    if custom_definition:
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(reloaded, local, [legacy], arch)

    other_word = "I" + word[1:]
    with pytest.raises(ValueError, match="different gate definition"):
        reassemble_distributed_program(
            reloaded, local, [replace(remote, params=(other_word,))], arch
        )
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(
            reloaded, local, [replace(legacy, params=(other_word,))], arch
        )
    changed = source.copy()
    with _legacy_mcx_synthesis():
        changed_gate = PauliGate(other_word).control(
            controls, ctrl_state=state, annotated=False
        )
    changed.data[1] = changed.data[1].replace(operation=changed_gate)
    path.write_text(qasm3_text(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="different gate definition"):
        reassemble_distributed_program(_load_qasm_circuit(path), local, [remote], arch)

    if controls == 4:
        # Change a gate inside the synthesized MCX and leave the outer
        # controlled Pauli, its call, and the manifest word as written.
        exported = qasm3_text(source)
        start = exported.index("gate mcx ")
        end = exported.index("}", start)
        body = exported[start:end]
        changed_body = body.replace("  h ", "  x ", 1)
        assert changed_body != body
        path.write_text(
            exported[:start] + changed_body + exported[end:], encoding="utf-8"
        )
        with pytest.raises(ValueError, match="different gate definition"):
            reassemble_distributed_program(
                _load_qasm_circuit(path), local, [remote], arch
            )
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(
                _load_qasm_circuit(path), local, [legacy], arch
            )

    if controls == 2:
        # Verify the same name collision suffixes that the exporter adds to
        # otherwise identical native calls in a longer program.
        exported = qasm3_text(source)
        alias = gate.name + "_0"
        path.write_text(exported.replace(gate.name, alias), encoding="utf-8")
        aliased = reassemble_distributed_program(
            _load_qasm_circuit(path), local, [legacy], arch
        )
        assert_allclose(Operator(aliased).data, expected, rtol=0, atol=1e-14)

        # A different claimed state uses the same body with the old X flips.
        other_state = gate.name.removesuffix("_o1") + "_o2"
        assert other_state != gate.name
        path.write_text(exported.replace(gate.name, other_state), encoding="utf-8")
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(
                _load_qasm_circuit(path),
                local,
                [replace(legacy, name=other_state)],
                arch,
            )

        start = exported.index(f"gate {gate.name} ")
        end = exported.index("}", start)
        for change in ("  gphase(0.125);\n", "  x _gate_q_0;\n"):
            path.write_text(exported[:end] + change + exported[end:], encoding="utf-8")
            with pytest.raises(ValueError, match="gives parameters"):
                reassemble_distributed_program(
                    _load_qasm_circuit(path), local, [legacy], arch
                )


@pytest.mark.parametrize(
    "name",
    ["r", "xx_plus_yy", "cu", "cu3", "r_repeated", "cu_compound", "cu3_compound"],
)
def test_saved_controlled_gate_retains_its_symbolic_argument_order(
    tmp_path: Path, name: str
) -> None:
    import json
    from dataclasses import replace

    from numpy.testing import assert_allclose
    from qiskit.circuit import Parameter, ParameterExpression
    from qiskit.circuit.library import CU3Gate, CUGate, RGate, XXPlusYYGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    theta, axis = Parameter("theta"), Parameter("axis")
    base = {
        "r": RGate(theta, axis),
        "xx_plus_yy": XXPlusYYGate(theta, axis),
        "cu": CUGate(0.125, theta, axis, 0.375),
        "cu3": CU3Gate(0.125, theta, axis),
        "r_repeated": RGate(theta, theta),
        "cu_compound": CUGate(theta + axis, theta, axis, 0.375),
        "cu3_compound": CU3Gate(theta, theta + axis, axis),
    }[name]
    gate = base.control(1, ctrl_state=0, annotated=False)
    assert gate.params == base.params
    assert list(gate.definition.parameters) == (
        [theta] if name == "r_repeated" else [axis, theta]
    )
    source = QuantumCircuit(arch.n_phys)
    source.h(3)
    source.append(gate, [3, 0, 4][: gate.num_qubits])
    source.z(3)
    source.append(gate.copy(), [3, 1, 4][: gate.num_qubits])
    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    records = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    remotes = [
        replace(live, params=tuple(record["params"]))
        for live, record in zip(program.remote_ops, records, strict=True)
    ]
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    path = tmp_path / "mapped.qasm"
    exported = qasm3_text(source)
    path.write_text(exported, encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    exported = qasm3_text(reloaded)
    path.write_text(exported, encoding="utf-8")
    resaved = _load_qasm_circuit(path)

    def written_arguments(values: list) -> list:
        return [
            str(value) if isinstance(value, ParameterExpression) else value
            for value in values
        ]

    values = {"theta": 0.875, "axis": -0.375}
    if name == "r_repeated":
        del values["axis"]
    exact = Operator(source.assign_parameters(values)).data
    for circuit in (reloaded, resaved):
        for index in (1, 3):
            assert written_arguments(circuit.data[index].operation.params) == (
                written_arguments(gate.params)
            )
        merged = reassemble_distributed_program(circuit, local, remotes, arch)
        for output in (circuit, merged):
            assert_allclose(
                Operator(output.assign_parameters(values)).data,
                exact,
                rtol=0,
                atol=1e-14,
            )

    if name in {"r_repeated", "cu_compound", "cu3_compound"}:
        call = next(
            line for line in exported.splitlines() if line.startswith(gate.name + "(")
        )
        slot, replacement = (
            (", theta)", ", 0.25)") if name == "r_repeated" else (" + ", " - ")
        )
        altered = call.replace(slot, replacement, 1)
        assert altered != call
        path.write_text(exported.replace(call, altered, 1), encoding="utf-8")
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(
                _load_qasm_circuit(path), local, remotes, arch
            )


def test_resaved_custom_gate_keeps_its_unused_argument(tmp_path: Path) -> None:
    from numpy.testing import assert_allclose
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    path = tmp_path / "custom_gate.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; '
        "input float[64] theta; input float[64] axis; "
        "gate shape(a, unused, b) left, right { rz(a) left; cx left, right; rx(b) right; } "
        "qubit[4] q; h q[0]; shape(theta, theta + axis, axis) q[3], q[0];",
        encoding="utf-8",
    )
    current = _load_qasm_circuit(path)
    arch = _wide_gate_arch(2, 1)
    program = split_into_qpus(current, arch)
    assert program.remote_ops[0].definition_sha256 is None
    files = write_distributed_program(program, tmp_path / "bundle")
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}

    expected = QuantumCircuit(4)
    expected.h(0)
    expected.rz(0.125, 3)
    expected.cx(3, 0)
    expected.rx(0.375, 0)
    for _ in range(2):
        path.write_text(qasm3_text(current), encoding="utf-8")
        current = _load_qasm_circuit(path)
        merged = reassemble_distributed_program(
            current, local, program.remote_ops, arch
        )
        assert_allclose(
            Operator(merged.assign_parameters({"theta": 0.125, "axis": 0.375})).data,
            Operator(expected).data,
            rtol=0,
            atol=1e-14,
        )


@pytest.mark.parametrize("disjoint", [False, True])
def test_symbolic_remote_gate_alias_preserves_positional_definition(
    tmp_path: Path, disjoint: bool
) -> None:
    import json
    from dataclasses import replace

    from numpy.testing import assert_allclose
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    second = ("gain", "offset") if disjoint else ("axis", "theta")
    path = tmp_path / "symbolic_alias.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; '
        "input float[64] theta; input float[64] axis; "
        "input float[64] gain; input float[64] offset; qubit[4] q; "
        "gate shape(a, b) left, right { gphase(0.125); rz(a) left; "
        "cx left, right; rx(b) right; rz(0.0625) left; } "
        f"shape(theta, axis) q[3], q[0]; shape({', '.join(second)}) q[3], q[1];",
        encoding="utf-8",
    )
    source = _load_qasm_circuit(path)
    arch = _wide_gate_arch(2, 1)
    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    records = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert len(records[0]["definition_sha256"]) == 64
    assert records[0]["definition_sha256"] == records[1]["definition_sha256"]
    remotes = [
        replace(
            op,
            params=tuple(record["params"]),
            definition_sha256=record["definition_sha256"],
        )
        for op, record in zip(program.remote_ops, records, strict=True)
    ]
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}

    values = {"theta": 0.375, "axis": -0.625, "gain": -0.125, "offset": 0.875}
    expected = QuantumCircuit(4, global_phase=0.25)
    for target, (a, b) in enumerate((("theta", "axis"), second)):
        expected.rz(values[a], 3)
        expected.cx(3, target)
        expected.rx(values[b], target)
        expected.rz(0.0625, 3)

    current = source
    for _ in range(2):
        exported = qasm3_text(current)
        path.write_text(exported, encoding="utf-8")
        current = _load_qasm_circuit(path)
        assert current.data[1].operation.name != remotes[1].name
        replay = reassemble_distributed_program(current, local, remotes, arch)
        actual = replay.assign_parameters(
            {p: values[p.name] for p in replay.parameters}
        )
        assert_allclose(
            Operator(actual).data, Operator(expected).data, rtol=0, atol=1e-14
        )

    legacy = [replace(op, definition_sha256=None) for op in remotes]
    reassemble_distributed_program(source, local, legacy, arch)
    with pytest.raises(ValueError, match="names gate"):
        reassemble_distributed_program(current, local, legacy, arch)

    start = exported.index(f"gate {current.data[1].operation.name}(")
    end = exported.index("}", start)
    body = exported[start:end]
    assert "cx " in body
    path.write_text(
        exported[:start] + body.replace("cx ", "cz ", 1) + exported[end:],
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="different gate definition"):
        reassemble_distributed_program(_load_qasm_circuit(path), local, remotes, arch)

    call = next(
        line
        for line in exported.splitlines()
        if line.startswith(current.data[1].operation.name + "(")
    )
    changed_call = call.replace(", ".join(second), ", ".join(reversed(second)), 1)
    assert changed_call != call
    path.write_text(exported.replace(call, changed_call, 1), encoding="utf-8")
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(_load_qasm_circuit(path), local, remotes, arch)


@pytest.mark.parametrize("formals", ["a", "a, b, unused", "a, unused, c"])
def test_compound_only_remote_gate_arguments_survive_repeated_exports(
    tmp_path: Path, formals: str
) -> None:
    import json
    from dataclasses import replace

    from numpy.testing import assert_allclose
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    single = formals == "a"
    unused_compound = formals == "a, unused, c"
    angle = "a" if single else "c" if unused_compound else "b"
    phase = 1e-16 if single else 0.0 if unused_compound else -0.125
    body_phase = f"gphase({phase}); " if phase else ""
    first = "(theta + axis)*gain"
    second = "(gain + axis)*theta"
    calls = [(first, 0.125), (second, 0.375)]
    arguments = [
        term if single else f"{term}, {term}, {fixed}" for term, fixed in calls
    ]
    path = tmp_path / "compound_only.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; '
        "input float[64] theta; input float[64] axis; input float[64] gain; "
        f"gate shape({formals}) l, r {{ {body_phase}rz(a/2.0) l; cx l,r; "
        f"rx({angle} + 0.25) r; }} qubit[4] q; "
        f"shape({arguments[0]}) q[2], q[0]; shape({arguments[1]}) q[3], q[1];",
        encoding="utf-8",
    )
    source = _load_qasm_circuit(path)
    arch = _wide_gate_arch(2, 1)
    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    saved = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert len(saved[0]["definition_sha256"]) == 64
    assert saved[0]["definition_sha256"] == saved[1]["definition_sha256"]
    remotes = [
        replace(operations, params=tuple(entry["params"]))
        for operations, entry in zip(program.remote_ops, saved, strict=True)
    ]
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    values = {"theta": 0.125, "axis": -0.375, "gain": 0.625}
    expected = QuantumCircuit(4, global_phase=2 * phase)
    for control, target, value in (
        (2, 0, (values["theta"] + values["axis"]) * values["gain"]),
        (3, 1, (values["gain"] + values["axis"]) * values["theta"]),
    ):
        expected.rz(value / 2, control)
        expected.cx(control, target)
        expected.rx((calls[target][1] if unused_compound else value) + 0.25, target)

    current = source
    for _ in range(2):
        exported = qasm3_text(current)
        path.write_text(exported, encoding="utf-8")
        current = _load_qasm_circuit(path)
        assert all(
            len(item.operation.params) == (1 if single else 3) for item in current.data
        )
        replay = reassemble_distributed_program(current, local, remotes, arch)
        assert_allclose(
            Operator(replay.assign_parameters(values)).data,
            Operator(expected).data,
            rtol=0,
            atol=1e-14,
        )

    edited = current.copy()
    instruction = edited.data[0]
    gate = instruction.operation.copy()
    body = gate.definition.copy()
    body.x(0)
    gate.definition = body
    edited.data[0] = instruction.replace(operation=gate)
    with pytest.raises(ValueError, match="different gate definition"):
        reassemble_distributed_program(edited, local, remotes, arch)

    changed = exported.replace("rx(", "ry(", 1)
    assert changed != exported
    path.write_text(changed, encoding="utf-8")
    with pytest.raises(ValueError, match="different gate definition"):
        reassemble_distributed_program(_load_qasm_circuit(path), local, remotes, arch)

    call = next(line for line in exported.splitlines() if line.endswith("q[3], q[1];"))
    changed_call = call.replace(" + ", " - ", 1)
    assert changed_call != call
    changed = exported.replace(call, changed_call, 1)
    path.write_text(changed, encoding="utf-8")
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(_load_qasm_circuit(path), local, remotes, arch)


@pytest.mark.parametrize(
    "binding",
    [
        (("theta", 0.1875),),
        (("theta", -0.1875),),
        (("theta", -0.0),),
        (("theta", 0.1875), ("phi", -0.125)),
        (("phi", -0.125), ("theta", 0.1875)),
    ],
)
def test_partially_bound_compound_gate_replays_the_original_numeric_stage(
    tmp_path: Path, binding: tuple[tuple[str, float], ...]
) -> None:
    import json
    import re
    from dataclasses import replace

    from numpy.testing import assert_allclose
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        _QASM_STAGED_INPUT_COMMENT,
        _read_qasm_staged_inputs,
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    path = tmp_path / "staged.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; '
        "input float[64] theta; input float[64] phi; input float[64] axis; "
        "input float[64] gain; input float[64] spare; "
        "gate pair(a,b,c,unused) l,r { rz(a-(b+c)) l; cx l,r; rx((a-b)-c) r; } "
        "qubit[4] q; pair((theta+axis)*gain,theta/8+gain,gain*gain+0.25,spare/4) "
        "q[2],q[0]; pair((gain+theta)*axis,axis/4-phi,axis*gain+0.125,spare/2) "
        "q[3],q[1];",
        encoding="utf-8",
    )
    bound = dict(binding)
    original = _load_qasm_circuit(path).assign_parameters(bound)
    remaining = {"theta", "phi", "axis", "gain", "spare"} - bound.keys()
    arch = _wide_gate_arch(2, 1)
    program = split_into_qpus(original, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    saved = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    remotes = [
        replace(
            remote,
            params=tuple(entry["params"]),
            definition_sha256=entry["definition_sha256"],
        )
        for remote, entry in zip(program.remote_ops, saved, strict=True)
    ]
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}

    current = original
    for _ in range(2):
        exported = qasm3_text(current)
        assert _QASM_STAGED_INPUT_COMMENT in exported
        path.write_text(exported, encoding="utf-8")
        current = _load_qasm_circuit(path)
        assert {parameter.name for parameter in current.parameters} == remaining
        assert all(len(item.operation.params) == 4 for item in current.data)
        replay = reassemble_distributed_program(current, local, remotes, arch)
        for axis, gain in ((-0.25, 0.5), (1e-16, 1e16), (0.125, 1e44)):
            values = {"axis": axis, "gain": gain, "spare": 0.125}
            if "phi" in remaining:
                values["phi"] = -0.125
            assert_allclose(
                Operator(replay.assign_parameters(values)).data,
                Operator(original.assign_parameters(values)).data,
                rtol=0,
                atol=1e-15,
            )

    # Dropping the annotation evaluates the same OpenQASM literal too early.
    # A manifest which proved the staged call must refuse that replacement.
    folded, bindings = _read_qasm_staged_inputs(exported)
    for name, value in bindings.items():
        folded = folded.replace(f"input float[64] {name};\n", "")
        folded = re.sub(rf"\b{re.escape(name)}\b", f"({value!r})", folded)
    path.write_text(folded, encoding="utf-8")
    with pytest.raises(ValueError, match="different gate definition"):
        reassemble_distributed_program(_load_qasm_circuit(path), local, remotes, arch)

    changed = (
        "\n".join(
            (
                f"{line.split(' = ', 1)[0]} = 0.25; {_QASM_STAGED_INPUT_COMMENT}"
                if line.endswith(_QASM_STAGED_INPUT_COMMENT)
                else line
            )
            for line in exported.splitlines()
        )
        + "\n"
    )
    assert changed != exported
    path.write_text(changed, encoding="utf-8")
    with pytest.raises(ValueError, match="different gate definition"):
        reassemble_distributed_program(_load_qasm_circuit(path), local, remotes, arch)


@pytest.mark.parametrize(
    ("arguments", "angle", "theta", "axis", "gain"),
    [
        ("theta+axis,theta+gain,axis/8", "a-(b+c)", 1e16, -1e16, -1.0),
        (
            "(theta+axis)*gain,theta/8+gain,gain*gain+0.25",
            "(a-b)-c",
            5e-324,
            -1e44,
            -1e44,
        ),
    ],
)
@pytest.mark.parametrize("scoped", [False, True])
def test_saved_local_gate_preserves_its_numeric_stage_after_reassembly(
    tmp_path: Path,
    arguments: str,
    angle: str,
    theta: float,
    axis: float,
    gain: float,
    scoped: bool,
) -> None:
    import json

    from numpy.testing import assert_allclose
    from qiskit.circuit.library import RZGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        RemoteOp,
        _verified_qasm_staged_gate,
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    mapped_path = tmp_path / "mapped.qasm"
    local_call = f"pair({arguments}) q[0],q[1];"
    if scoped:
        local_call = f"bit flag; if (flag) {{ {local_call} }} else {{ h q[0]; }}"
    mapped_path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; '
        "input float[64] theta; input float[64] axis; input float[64] gain; "
        f"gate pair(a,b,c) l,r {{ rz({angle}) l; cx l,r; rx({angle}) r; }} "
        f"qubit[4] q; {local_call} cx q[1],q[2];",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(mapped_path).assign_parameters({"theta": theta})
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    program = split_into_qpus(original, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    records = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    for record in records:
        record["operands"] = [
            (item["qpu"], item["phys"]) for item in record["operands"]
        ]
        record["markers"] = [
            (item["qpu"], item["marker"]) for item in record["markers"]
        ]
    remotes = [RemoteOp(**record) for record in records]
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    mapped_path.write_text(qasm3_text(original), encoding="utf-8")
    mapped = _load_qasm_circuit(mapped_path)
    assert set(local[0].parameters).isdisjoint(mapped.parameters)

    merged = reassemble_distributed_program(mapped, local, remotes, arch)
    assert set(merged.parameters) == set(mapped.parameters)
    exported = qasm3_text(merged)
    assert exported.count("// quport: staged gate binding") == 1
    merged_path = tmp_path / "merged.qasm"
    merged_path.write_text(exported, encoding="utf-8")
    reloaded = _load_qasm_circuit(merged_path)

    def active_scope(circuit: QuantumCircuit) -> QuantumCircuit:
        return circuit.data[0].operation.blocks[0] if scoped else circuit

    assert len(active_scope(reloaded).data[0].operation.params) == 3
    values = {"axis": axis, "gain": gain}
    for circuit in (local[0], merged, reloaded):
        assert _verified_qasm_staged_gate(active_scope(circuit).data[0].operation)
    expected = Operator(active_scope(original.assign_parameters(values))).data
    for circuit in (mapped, merged, reloaded):
        if scoped:
            control, remote = circuit.data
            assert [circuit.find_bit(qubit).index for qubit in control.qubits] == [0, 1]
            assert [circuit.find_bit(qubit).index for qubit in remote.qubits] == [1, 2]
            otherwise = control.operation.blocks[1]
            reference = QuantumCircuit(2)
            reference.h(0)
            assert Operator(otherwise).equiv(Operator(reference))
        actual = Operator(active_scope(circuit.assign_parameters(values))).data
        assert_allclose(actual, expected, rtol=0, atol=1e-15)

    if scoped:
        return

    edited = merged.copy()
    first = edited.data[0]
    operation = first.operation.copy()
    definition = operation.definition.copy()
    definition.data[0] = definition.data[0].replace(operation=RZGate(0.125))
    operation.definition = definition
    edited.data[0] = first.replace(operation=operation)
    assert _verified_qasm_staged_gate(edited.data[0].operation) is None
    assert "// quport: staged gate binding" not in qasm3_text(edited)


def test_remote_staged_gate_digest_uses_verified_original_input_order(
    tmp_path: Path,
) -> None:
    import json
    from dataclasses import replace

    from numpy.testing import assert_allclose
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        RemoteOp,
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    path = tmp_path / "mapped.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; '
        "input float[64] theta; input float[64] gain; input float[64] échelle; "
        "gate pair(a,b,c) l,r { rz(a-(b+c)) l; cx l,r; rx(a-(b+c)) r; } "
        "qubit[4] q; h q[0]; pair(theta+échelle,theta+gain,échelle/8) q[0],q[2];",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path).assign_parameters({"theta": 1e16})
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    program = split_into_qpus(original, arch)
    (remote,) = program.remote_ops
    aliases = {"échelle": "__chelle", "gain": "gain"}
    names = {parameter: aliases[parameter.name] for parameter in original.parameters}
    if program.qasm_input_names != names:
        # Exercise the newer writer's valid Unicode escape on older readers.
        program = replace(
            program,
            qasm_input_names=names,
            remote_ops=[replace(remote, qasm_input_aliases=aliases)],
        )
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert record["qasm_input_aliases"] == aliases
    assert remote.definition_sha256 is not None
    assert record["definition_sha256"] == remote.definition_sha256
    record["operands"] = [(item["qpu"], item["phys"]) for item in record["operands"]]
    record["markers"] = [(item["qpu"], item["marker"]) for item in record["markers"]]
    saved = RemoteOp(**record)
    local = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}

    exported = qasm3_text(original, _input_names=names)
    path.write_text(exported, encoding="utf-8")
    mapped = _load_qasm_circuit(path)
    assert [parameter.name for parameter in original.parameters] == ["gain", "échelle"]
    assert [parameter.name for parameter in mapped.parameters] == ["__chelle", "gain"]
    replay = reassemble_distributed_program(mapped, local, [saved], arch)
    values = {"gain": -1.0, "__chelle": -1e16}
    expected = Operator(
        original.assign_parameters({"gain": -1.0, "échelle": -1e16})
    ).data
    assert_allclose(
        Operator(replay.assign_parameters(values)).data, expected, rtol=0, atol=1e-15
    )
    changed = replace(saved, params=tuple(reversed(saved.params)))
    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(mapped, local, [changed], arch)

    path.write_text(exported.replace("rz(", "ry(", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="different gate definition"):
        reassemble_distributed_program(_load_qasm_circuit(path), local, [saved], arch)


def test_staged_gate_export_avoids_a_lexical_loop_index_name(tmp_path: Path) -> None:
    from numpy.testing import assert_allclose
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import _read_qasm_staged_inputs, qasm3_text

    path = tmp_path / "staged_loop.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; '
        "input float[64] theta; input float[64] axis; input float[64] gain; "
        "gate pair(a,b) l,r { rz(a+b) l; cx l,r; rx(a-b) r; } "
        "qubit[2] q; pair((theta+axis)*gain,theta/8+gain) q[0],q[1];",
        encoding="utf-8",
    )
    body = _load_qasm_circuit(path).assign_parameters({"theta": 0.1875})
    index = Parameter("quport_bound_gate_00000000")
    body.rz(index, 0)
    circuit = QuantumCircuit(2)
    circuit.for_loop(range(2), index, body, circuit.qubits, [])

    exported = qasm3_text(circuit)
    _, staged = _read_qasm_staged_inputs(exported)
    assert list(staged.values()) == [0.1875]
    assert index.name not in staged
    path.write_text(exported, encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    indexset, loaded_index, loaded_body = loaded.data[0].operation.params
    assert {
        parameter.name for parameter in loaded.parameters if parameter != loaded_index
    } == {"axis", "gain"}
    assert tuple(indexset) == (0, 1)
    values = {"axis": 1e-16, "gain": 1e16}
    for iteration in indexset:
        expected = body.assign_parameters({**values, index: iteration})
        actual = loaded_body.assign_parameters({**values, loaded_index: iteration})
        assert_allclose(
            Operator(actual).data, Operator(expected).data, rtol=0, atol=1e-15
        )


@pytest.mark.parametrize("name", ["phantom", "angle"])
def test_qasm3_text_rejects_an_unbound_gate_body_capture(name: str) -> None:
    from qiskit.circuit import Gate, Parameter
    from qiskit.qasm3.exceptions import QASM3ExporterError

    from quport.distributed import qasm3_text

    argument = Parameter("angle")
    capture = Parameter(name)
    gate = Gate("shaped", 1, [argument])
    body = QuantumCircuit(1)
    body.rx(capture, 0)
    gate.definition = body
    circuit = QuantumCircuit(1)
    circuit.append(gate, [0])

    with pytest.raises(QASM3ExporterError, match="outside its call"):
        qasm3_text(circuit)


def test_qasm3_text_round_trips_a_compound_argument_to_a_wired_phase_gate(
    tmp_path: Path,
) -> None:
    import numpy as np
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    path = tmp_path / "wired_phase.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; '
        "input float[64] a; input float[64] b; "
        "gate g(a, b) target { ctrl @ gphase(a-b) target; } "
        "qubit q; g(b+0.25, a) q;",
        encoding="utf-8",
    )
    source = _load_qasm_circuit(path)
    path.write_text(qasm3_text(source), encoding="utf-8")
    restored = _load_qasm_circuit(path)

    for bindings in ({"a": 0.125, "b": 0.375}, {"a": 0.75, "b": 0.125}):
        angle = bindings["b"] + 0.25 - bindings["a"]
        expected = np.diag([1.0, np.exp(1j * angle)])
        for circuit in (source, restored):
            np.testing.assert_allclose(
                Operator(circuit.assign_parameters(bindings)).data,
                expected,
                rtol=0,
                atol=1e-15,
            )


@pytest.mark.parametrize("bind_before_export", [False, True])
def test_qasm3_text_keeps_phases_in_nested_controlled_definitions(
    bind_before_export: bool,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    import numpy as np
    from qiskit import qasm3
    from qiskit.circuit import ControlledGate, Parameter
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    angle = Parameter("theta")
    base = QuantumCircuit(1, name="phase_h", global_phase=angle)
    base.h(0)
    nested = QuantumCircuit(2, name="nested_phase", global_phase=angle / 2)
    nested.ch(0, 1)
    nested.p(angle, 0)
    definition = QuantumCircuit(2, global_phase=-angle / 2)
    definition.append(nested.to_gate(), [0, 1])
    controlled = ControlledGate(
        "controlled_phase_h",
        2,
        [angle],
        num_ctrl_qubits=1,
        ctrl_state=0,
        base_gate=base.to_gate(),
        definition=definition,
    )
    circuit = QuantumCircuit(2)
    circuit.append(controlled, [0, 1])
    values = {"theta": 0.3817269451286057}
    bound = circuit.assign_parameters(values)

    source = qasm3_text(bound if bind_before_export else circuit)
    assert source.count("gphase(") == 2
    loaded = qasm3.loads(source)
    if not bind_before_export:
        loaded = loaded.assign_parameters(values)
    np.testing.assert_allclose(Operator(loaded).data, Operator(bound).data, atol=1e-15)
    assert list(circuit.parameters) == [angle]
    assert controlled.ctrl_state == 0
    assert definition.global_phase == -angle / 2
    assert nested.global_phase == angle / 2


def test_bundle_round_trip_preserves_a_phase_only_qpu(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Parameter

    from quport.distributed import (
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    phase = Parameter("theta")
    mapped = QuantumCircuit(arch.n_phys, global_phase=phase)
    mapped.x(arch.block_of_qpu(1).compute[0])
    program = split_into_qpus(mapped, arch)
    assert not program.local_circuits[0].data

    files = write_distributed_program(program, tmp_path, include_empty_circuits=False)
    local = {
        qpu: qasm3.loads(files[f"qpu_{qpu}"].read_text(encoding="utf-8"))
        for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(mapped, local, program.remote_ops, arch)

    assert list(merged.parameters) == [phase]
    assert merged.global_phase == phase
    assert len(merged.data) == 1


@pytest.mark.parametrize("symbolic", [False, True])
@pytest.mark.parametrize("reload_programs", [False, True])
def test_reassembly_keeps_tiny_phase_across_routed_local_phases(
    tmp_path: Path, symbolic: bool, reload_programs: bool
) -> None:
    from math import pi

    import numpy as np
    from qiskit import qasm3, transpile
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.distributed import (
        reassemble_distributed_program,
        remap_remote_ops_to_routed,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=3, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    )
    theta = Parameter("theta")
    mapped = QuantumCircuit(arch.n_phys, global_phase=1e-17)
    mapped.p(theta if symbolic else pi, 1)
    if not symbolic:
        mapped.p(-pi, 2)
    mapped.cx(1, 2)
    program = split_into_qpus(mapped, arch)
    routed = {
        qpu: transpile(local, basis_gates=["rz", "cx"], optimization_level=0)
        for qpu, local in program.local_circuits.items()
    }
    assert not routed[0].data
    assert routed[1].global_phase == (theta / 2 if symbolic else pi / 2)
    remote = remap_remote_ops_to_routed(program.remote_ops, routed)
    if reload_programs:
        pytest.importorskip("qiskit_qasm3_import")
        files = write_distributed_program(
            DistributedProgram(routed, remote), tmp_path, include_empty_circuits=False
        )
        routed = {
            qpu: qasm3.loads(files[f"qpu_{qpu}"].read_text(encoding="utf-8"))
            for qpu in routed
        }

    merged = reassemble_distributed_program(mapped, routed, remote, arch)
    if symbolic:
        assert list(merged.parameters) == [theta]
        mapped = mapped.assign_parameters({theta: 0.0})
        merged = merged.assign_parameters({theta: 0.0})
    actual = Operator(merged).data
    expected = Operator(mapped).data
    # The near-zero cosine of the RZ half-turn keeps multiplication roundoff
    # well below the tiny phase, independent of the matrix library used.
    assert actual[0, 0].imag == pytest.approx(expected[0, 0].imag, abs=1e-29, rel=0)
    assert expected[0, 0].imag == 1e-17
    np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=0)


def test_bundle_reloads_remote_indices_after_root_phases_fold(tmp_path: Path) -> None:
    import json
    from dataclasses import replace

    import numpy as np

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.distributed import (
        RemoteOp,
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    other = arch.block_of_qpu(1).compute[0]
    mapped.h(0)
    mapped.append(GlobalPhaseGate(0.125), [])
    mapped.cx(0, other)
    mapped.z(other)
    scalar = QuantumCircuit(global_phase=0.375).to_gate()
    mapped.append(scalar, [])
    mapped.cx(0, other)
    mapped.cx(other, 0)

    program = split_into_qpus(mapped, arch)
    assert [op.index for op in program.remote_ops] == [2, 5, 6]
    assert [op.index_without_phases for op in program.remote_ops] == [1, 3, 4]
    written = write_distributed_program(program, tmp_path)
    records = json.loads(written["remote_ops"].read_text(encoding="utf-8"))
    assert [record["index"] for record in records] == [2, 5, 6]
    assert [record["index_without_phases"] for record in records] == [1, 3, 4]
    for record in records:
        record["operands"] = [
            (item["qpu"], item["phys"]) for item in record["operands"]
        ]
        record["markers"] = [
            (item["qpu"], item["marker"]) for item in record["markers"]
        ]
    remote_ops = [RemoteOp(**record) for record in records]
    reloaded = qasm3.loads(qasm3_text(mapped))
    assert len(reloaded.data) == 5
    assert reloaded.global_phase == 0.5
    local = {
        qpu: qasm3.loads(written[f"qpu_{qpu}"].read_text(encoding="utf-8"))
        for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(reloaded, local, remote_ops, arch)
    np.testing.assert_allclose(Operator(merged).data, Operator(mapped).data, atol=1e-15)

    legacy = [replace(op, index_without_phases=None) for op in remote_ops]
    assert "index_without_phases" not in legacy[0].to_dict()
    live = reassemble_distributed_program(mapped, program.local_circuits, legacy, arch)
    np.testing.assert_allclose(Operator(live).data, Operator(mapped).data, atol=1e-15)
    with pytest.raises(ValueError, match="names a local instruction 2"):
        reassemble_distributed_program(reloaded, local, legacy, arch)

    changed = replace(remote_ops[0], index_without_phases=0)
    with pytest.raises(ValueError, match="names a local instruction 0"):
        reassemble_distributed_program(
            reloaded, local, [changed, *remote_ops[1:]], arch
        )

    missing = replace(remote_ops[0], index=10, index_without_phases=9)
    with pytest.raises(ValueError, match="gives index_without_phases 9"):
        reassemble_distributed_program(
            reloaded, local, [missing, *remote_ops[1:]], arch
        )

    duplicate = replace(remote_ops[1], index_without_phases=1)
    duplicated = [remote_ops[0], duplicate, remote_ops[2]]
    with pytest.raises(ValueError, match="names instruction 1, as an earlier entry"):
        reassemble_distributed_program(reloaded, local, duplicated, arch)
    bundle = DistributedProgram(program.local_circuits, duplicated)
    manifest_text = written["remote_ops"].read_bytes()
    with pytest.raises(
        ValueError, match="multiple remote operations give index_without_phases 1"
    ):
        write_distributed_program(bundle, tmp_path)
    assert written["remote_ops"].read_bytes() == manifest_text


def test_reassembly_combines_explicit_and_header_phases_before_rounding() -> None:
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys, global_phase=1.0)
    mapped.append(GlobalPhaseGate(-1.0), [])
    mapped.append(GlobalPhaseGate(1e-17), [])
    mapped.cx(0, arch.block_of_qpu(1).compute[0])

    program = split_into_qpus(mapped, arch)
    merged = reassemble_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch
    )

    assert merged.global_phase == 0
    assert [item.operation.name for item in merged.data] == ["cx", "global_phase"]
    assert merged.data[-1].operation.params == [1e-17]
    assert Operator(merged).data[0, 0] == pytest.approx(1 + 1e-17j, rel=0, abs=1e-30)


@pytest.mark.parametrize(
    ("header", "scalars", "tolerance"),
    [
        (0.0, (1e16,), 1e-15),
        (0.25, (-1e18,), 1e-15),
        (0.0, (1e308, 1e308), 1e-15),
        (0.0, (-0.1,), 1e-30),
        (pi, (pi,), 1e-30),
        (0.0, (2**53 + 1,), 1e-30),
    ],
)
@pytest.mark.parametrize("reload_programs", [False, True])
def test_reassembly_keeps_raw_angles_without_wrapping(
    tmp_path: Path,
    header: float,
    scalars: tuple[float, ...],
    tolerance: float,
    reload_programs: bool,
) -> None:
    import numpy as np
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys, global_phase=header)
    for angle in scalars:
        mapped.append(GlobalPhaseGate(angle), [])
    mapped.cx(0, arch.block_of_qpu(1).compute[0])
    program = split_into_qpus(mapped, arch)
    source = mapped
    local = program.local_circuits
    if reload_programs:
        pytest.importorskip("qiskit_qasm3_import")
        path = tmp_path / "mapped.qasm"
        path.write_text(qasm3_text(mapped), encoding="utf-8")
        source = _load_qasm_circuit(str(path))
        files = write_distributed_program(program, tmp_path / "bundle")
        local = {qpu: _load_qasm_circuit(str(files[f"qpu_{qpu}"])) for qpu in local}
        np.testing.assert_allclose(
            Operator(source).data, Operator(mapped).data, atol=tolerance, rtol=0
        )

    merged = reassemble_distributed_program(source, local, program.remote_ops, arch)
    np.testing.assert_allclose(
        Operator(merged).data, Operator(mapped).data, atol=tolerance, rtol=0
    )


def test_reassembly_leaves_a_scalar_outside_binary64_range_intact() -> None:
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    phase = 10**309
    mapped.append(GlobalPhaseGate(phase), [])
    program = split_into_qpus(mapped, arch)

    merged = reassemble_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch
    )

    assert merged.data == mapped.data


@pytest.mark.parametrize("symbolic", [False, True])
@pytest.mark.parametrize("reload_programs", [False, True])
def test_reassembly_keeps_small_raw_angle_after_large_terms_cancel(
    tmp_path: Path, symbolic: bool, reload_programs: bool
) -> None:
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    theta = Parameter("theta")
    mapped = QuantumCircuit(arch.n_phys, global_phase=theta if symbolic else 0.0)
    for angle in (1e308, 1e-17, 1e308, -1e308, -1e308):
        mapped.append(GlobalPhaseGate(angle), [])
    program = split_into_qpus(mapped, arch)
    local = program.local_circuits
    if reload_programs:
        pytest.importorskip("qiskit_qasm3_import")
        files = write_distributed_program(program, tmp_path)
        local = {qpu: _load_qasm_circuit(str(files[f"qpu_{qpu}"])) for qpu in local}

    merged = reassemble_distributed_program(mapped, local, program.remote_ops, arch)
    if symbolic:
        assert list(merged.parameters) == [theta]
        merged = merged.assign_parameters({theta: 0.0})

    assert Operator(merged).data[0, 0] == pytest.approx(1 + 1e-17j, rel=0, abs=1e-30)


@pytest.mark.parametrize("explicit", [False, True])
def test_bundle_source_index_survives_a_scalar_at_program_entry(
    tmp_path: Path, explicit: bool
) -> None:
    import numpy as np

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(
        arch.n_phys, global_phase=0.0 if explicit else Parameter("theta")
    )
    mapped.cx(0, arch.block_of_qpu(1).compute[0])
    if explicit:
        # The importer keeps this offset as an instruction at scope entry.
        mapped.append(GlobalPhaseGate(-1e-17), [])
    program = split_into_qpus(mapped, arch)
    (remote,) = program.remote_ops
    assert remote.index == remote.index_without_phases == 0

    source_file = tmp_path / "mapped.qasm"
    source_file.write_text(qasm3_text(mapped), encoding="utf-8")
    reloaded = _load_qasm_circuit(str(source_file))
    assert reloaded.data[0].operation.name == ("global_phase" if explicit else "cx")
    files = write_distributed_program(program, tmp_path / "bundle")
    local = {
        qpu: _load_qasm_circuit(str(files[f"qpu_{qpu}"]))
        for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(reloaded, local, [remote], arch)
    if not explicit:
        mapped = mapped.assign_parameters({"theta": 0.3})
        merged = merged.assign_parameters({"theta": 0.3})
    np.testing.assert_allclose(
        Operator(merged).data, Operator(mapped).data, atol=1e-18, rtol=0
    )


@pytest.mark.parametrize("offset", [True, -1, 3])
def test_remote_op_refuses_an_invalid_index_without_phases(offset: int) -> None:
    from quport.distributed import RemoteOp

    remote = RemoteOp("cx", 0, 1, 0, 1, (), (), 2, index_without_phases=offset)
    with pytest.raises(ValueError, match="index_without_phases"):
        remote.to_dict()


def test_qasm3_phase_export_preserves_physical_wire_spelling() -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3, transpile
    from qiskit.transpiler import CouplingMap

    from quport.distributed import qasm3_text

    circuit = QuantumCircuit(3, global_phase=0.375)
    circuit.cx(0, 2)
    routed = transpile(
        circuit,
        coupling_map=CouplingMap.from_line(3),
        initial_layout=[0, 1, 2],
        optimization_level=0,
        seed_transpiler=0,
    )
    layout = routed.layout
    before = qasm3.dumps(routed).splitlines()
    exported = qasm3_text(routed)
    retained = [
        line for line in exported.splitlines() if not line.startswith("gphase(")
    ]

    assert retained == before
    assert qasm3.loads(exported).global_phase == pytest.approx(0.375)
    assert routed.layout is layout
    assert qasm3.dumps(routed).splitlines() == before


@pytest.mark.parametrize("used_index", [False, True])
@pytest.mark.parametrize(
    ("angle", "expected"), [("1e-15", 1e-15), ("2*pi + 1e-15", 8.881784197001252e-16)]
)
def test_qasm_loop_keeps_numeric_phase_before_conditional_exit(
    tmp_path: Path, used_index: bool, angle: str, expected: float
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter, ParameterExpression
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    gate = "rx(i) q;" if used_index else "x q;"
    path = tmp_path / "loop.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; bit flag; '
        f"for int i in [0:1] {{gphase({angle}); if (flag) {{break;}} {gate}}}",
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(str(path))
    path.write_text(qasm3_text(circuit), encoding="utf-8")
    for loaded in (circuit, _load_qasm_circuit(str(path))):
        values, binder, body = loaded.data[0].operation.params
        assert values == range(2)
        assert isinstance(binder, Parameter)
        if used_index:
            assert body.data[-1].operation.params == [binder]
        phase = body.global_phase
        if isinstance(phase, ParameterExpression):
            phase = phase.bind({parameter: 0.0 for parameter in phase.parameters})
        offsets = []
        for instruction in body.data:
            if instruction.operation.name == "if_else":
                break
            if isinstance(instruction.operation, GlobalPhaseGate):
                offsets.append(instruction.operation.params[0])
        assert float(phase) + sum(offsets) == pytest.approx(expected, rel=0, abs=1e-18)


@pytest.mark.parametrize("scope", ["program", "gate"])
def test_qasm_unused_formal_keeps_numeric_phase(tmp_path: Path, scope: str) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from math import cos

    from qiskit.quantum_info import Operator

    from quport.cli import _load_qasm_circuit

    path = tmp_path / "formal.qasm"
    content = (
        "qubit q; gphase(1e-15); input float spare;"
        if scope == "program"
        else "gate phased(drive, spare) q {gphase(1e-15); rx(drive) q;} "
        "qubit q; phased(0.5, 0.3) q;"
    )
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; ' + content, encoding="utf-8"
    )
    circuit = _load_qasm_circuit(str(path))
    if scope == "program":
        assert [parameter.name for parameter in circuit.parameters] == ["spare"]
        circuit = circuit.assign_parameters({"spare": 3.0})
        expected = 1e-15
    else:
        assert circuit.data[0].operation.params == [0.5, 0.3]
        expected = cos(0.25) * 1e-15
    assert Operator(circuit).data[0, 0].imag == pytest.approx(
        expected, rel=0, abs=1e-18
    )


def test_qasm3_text_preserves_nested_integer_loop_headers() -> None:
    from qiskit.circuit import Parameter

    from quport.distributed import qasm3_text

    circuit = QuantumCircuit(1, 1)
    index = Parameter("i")
    with circuit.for_loop(range(2)):
        with circuit.for_loop(range(4, 0, -1), index):
            circuit.rx(index, 0)
            with circuit.if_test((circuit.clbits[0], 1)):
                circuit.continue_loop()
            circuit.break_loop()
    with circuit.for_loop(()):
        circuit.x(0)

    source = qasm3_text(circuit)
    assert "\nfor int _ in [0:1] {\n" in source
    assert "\n  for int i in [4:-1:1] {\n" in source
    assert "\nfor int _ in [0:-1] {\n" in source
    assert "rx(i) q[0];" in source
    assert "continue;" in source
    assert "break;" in source


def test_qasm3_text_keeps_colliding_nested_indices_and_free_angles_distinct() -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Parameter

    from quport.distributed import qasm3_text

    angle = Parameter("a b")
    outer = Parameter("a-b")
    inner = Parameter("a+b")
    circuit = QuantumCircuit(1)
    with circuit.for_loop(range(2), outer):
        with circuit.for_loop(range(3), inner):
            circuit.rx(angle - outer + 2 * inner, 0)
    original = circuit.copy()

    loaded = qasm3.loads(qasm3_text(circuit))
    _, restored_outer, outer_body = loaded.data[0].operation.params
    _, restored_inner, inner_body = outer_body.data[0].operation.params
    (rotation,) = inner_body.data[0].operation.params
    (restored_angle,) = rotation.parameters - {restored_outer, restored_inner}
    assert restored_outer != restored_inner
    assert (
        float(
            rotation.bind({restored_angle: 0.25, restored_outer: 1, restored_inner: 2})
        )
        == 3.25
    )
    assert circuit == original


def test_qasm3_text_keeps_the_free_use_of_a_loop_parameter() -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Parameter

    from quport.distributed import qasm3_text

    angle = Parameter("theta")
    circuit = QuantumCircuit(1)
    with circuit.for_loop(range(2), angle):
        circuit.rx(angle, 0)
    circuit.rz(angle, 0)

    loaded = qasm3.loads(qasm3_text(circuit))
    _, local_index, body = loaded.data[0].operation.params
    (external_angle,) = loaded.data[1].operation.params
    assert local_index != external_angle
    assert body.data[0].operation.params == [local_index]
    assert external_angle.name == "theta"


@pytest.mark.parametrize("phase_form", ["native", "deferred", "scalar"])
def test_qasm3_text_preserves_each_nested_phase_operand_after_binding(
    tmp_path: Path, phase_form: str
) -> None:
    from cmath import exp

    from qiskit.circuit import Parameter
    from qiskit.circuit.library import CPhaseGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport._phase import (
        _DeferredControlledPhaseGate,
        _DeferredPhaseProduct,
        _DeferredScalarPhaseGate,
    )
    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    theta = Parameter("theta")
    source = QuantumCircuit(2, 1)
    product = _DeferredPhaseProduct(3.0)
    with source.if_test((source.clbits[0], True)):
        if phase_form == "native":
            source.append(CPhaseGate(3 * theta, ctrl_state=0), [0, 1])
        elif phase_form == "deferred":
            source.append(
                _DeferredControlledPhaseGate(theta, (1,), 2, 2, multiplication=product),
                [0, 1],
            )
        else:
            source.append(
                _DeferredScalarPhaseGate(theta, (1,), multiplication=product), []
            )

    pristine = qasm3_text(source)
    first = source.assign_parameters({theta: 0.125})
    first_text = qasm3_text(first)
    second = source.assign_parameters({theta: 0.375})
    first_item = first.data[0].operation.blocks[0].data[0]
    exposed = list(first_item.operation.params)
    assert qasm3_text(source) == pristine
    assert qasm3_text(first) == first_text
    assert first_item.operation.params == exposed

    path = tmp_path / "phase.qasm"
    for circuit, angle in ((source, 0.25), (first, 0.125), (second, 0.375)):
        path.write_text(qasm3_text(circuit), encoding="utf-8")
        restored = _load_qasm_circuit(path)
        if restored.parameters:
            restored = restored.assign_parameters({restored.parameters[0]: angle})
        body = restored.data[0].operation.blocks[0]
        active = 0 if phase_form == "scalar" else 2
        assert Operator(body).data[active, active] == pytest.approx(
            exp(3j * angle), rel=0, abs=1e-15
        )


@pytest.mark.parametrize(
    ("kind", "remote"),
    [
        ("cp", False),
        ("cp", True),
        ("crx", True),
        ("cry", True),
        ("crz", True),
        ("mcphase", True),
        ("deferred", False),
        ("deferred", True),
        ("scalar", False),
    ],
)
def test_live_split_and_reassembly_preserve_each_nested_binding(
    kind: str, remote: bool
) -> None:
    import numpy as np
    from qiskit.circuit import Gate, Parameter
    from qiskit.circuit.library import (
        CPhaseGate,
        CRXGate,
        CRYGate,
        CRZGate,
        MCPhaseGate,
    )
    from qiskit.quantum_info import Operator

    from quport._phase import (
        _DeferredControlledPhaseGate,
        _DeferredPhaseProduct,
        _DeferredScalarPhaseGate,
    )
    from quport.distributed import reassemble_distributed_program

    rotation = {"cp": CPhaseGate, "crx": CRXGate, "cry": CRYGate, "crz": CRZGate}
    product = _DeferredPhaseProduct(3.0)

    def gate(angle: float | Parameter) -> Gate:
        if kind == "deferred":
            return _DeferredControlledPhaseGate(
                angle, (1,), 2, 2, multiplication=product
            )
        if kind == "scalar":
            return _DeferredScalarPhaseGate(angle, (1,), multiplication=product)
        if kind == "mcphase":
            return MCPhaseGate(3 * angle, 2, ctrl_state=1, label="phase")
        return rotation[kind](3 * angle, ctrl_state=0, label="rotation")

    arch = _wide_gate_arch(2, 2)
    theta = Parameter("theta")
    source = QuantumCircuit(arch.n_phys, 1)
    operation = gate(theta)
    operands = list(range(operation.num_qubits))
    if remote:
        operands[-1] = arch.block_of_qpu(1).compute[0]
    with source.if_test((source.clbits[0], True)):
        source.append(operation, operands)

    original_program = split_into_qpus(source, arch)
    first = source.assign_parameters({theta: 0.125})
    first_program = split_into_qpus(first, arch)
    original_manifest = [entry.to_dict() for entry in original_program.remote_ops]
    first_manifest = [entry.to_dict() for entry in first_program.remote_ops]
    # Qiskit can share this materialized definition across subsequent binds.
    assert first.data[0].operation.blocks[0].data[0].operation.definition is not None
    second = source.assign_parameters({theta: 0.375})
    second_program = split_into_qpus(second, arch)

    for circuit, saved, scalar in (
        (source, original_program, 0.25),
        (first, first_program, 0.125),
        (second, second_program, 0.375),
    ):
        rebuilt = split_into_qpus(circuit, arch)
        if remote:
            assert [entry.to_dict() for entry in rebuilt.remote_ops] == [
                entry.to_dict() for entry in saved.remote_ops
            ]
        replayed = reassemble_distributed_program(
            circuit, saved.local_circuits, saved.remote_ops, arch
        )
        if circuit is source:
            assert list(replayed.parameters) == [theta]
            replayed = replayed.assign_parameters({theta: scalar})
        leaf = replayed.data[0].operation.blocks[0]
        assert leaf.data[0].operation.label == operation.label
        np.testing.assert_allclose(
            Operator(leaf).data, Operator(gate(scalar)).data, rtol=0, atol=1e-15
        )
    assert [
        entry.to_dict() for entry in original_program.remote_ops
    ] == original_manifest
    assert [entry.to_dict() for entry in first_program.remote_ops] == first_manifest
    if remote:
        with pytest.raises(
            ValueError, match="gives parameters|different classical control"
        ):
            reassemble_distributed_program(
                first, second_program.local_circuits, second_program.remote_ops, arch
            )


@pytest.mark.parametrize("native_override", [False, True])
def test_circuit_consumers_detect_unrecoverable_nested_operands(
    native_override: bool,
) -> None:
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import CPhaseGate
    from qiskit.qasm3.exceptions import QASM3ExporterError

    from quport.distributed import qasm3_text, reassemble_distributed_program

    theta = Parameter("theta")
    custom = QuantumCircuit(2, name="authored")
    custom.cp(3 * theta, 0, 1)
    operation = custom.to_gate()
    if native_override:
        operation = CPhaseGate(theta, ctrl_state=0)
        operation.definition = custom
    arch = _wide_gate_arch(2, 1)
    source = QuantumCircuit(arch.n_phys, 1)
    with source.if_test((source.clbits[0], True)):
        source.append(operation, [0, arch.block_of_qpu(1).compute[0]])
    pristine = qasm3_text(source)
    program = split_into_qpus(source, arch)
    bound = source.assign_parameters({theta: 0.125})

    item = source.data[0].operation.blocks[0].data[0]
    assert item.params == [theta]
    if item.params != item.operation.params:
        match = "inconsistent stored and exposed Qiskit operands"
        with pytest.raises(QASM3ExporterError, match=match):
            qasm3_text(source)
        with pytest.raises(ValueError, match=match):
            split_into_qpus(source, arch)
        with pytest.raises(ValueError, match=match):
            reassemble_distributed_program(
                source, program.local_circuits, program.remote_ops, arch
            )
    else:
        assert qasm3_text(source) == pristine
    assert qasm3_text(bound) != pristine


def test_nested_opaque_instruction_with_classical_operand_detects_a_stale_binding() -> (
    None
):
    from qiskit.circuit import Instruction, Parameter
    from qiskit.qasm3.exceptions import QASM3ExporterError

    from quport.distributed import qasm3_text, reassemble_distributed_program

    theta = Parameter("theta")
    definition = QuantumCircuit(1, 1, name="authored_instruction")
    definition.rx(theta, 0)
    definition.measure(0, 0)
    instruction = definition.to_instruction()
    arch = _wide_gate_arch(1, 1)
    source = QuantumCircuit(arch.n_phys, 2)
    with source.if_test((source.clbits[0], True)):
        source.append(instruction, [0], [1])
    program = split_into_qpus(source, arch)
    bound = source.assign_parameters({theta: 0.125})

    item = source.data[0].operation.blocks[0].data[0]
    assert type(item.operation) is Instruction
    assert item.params == [theta]
    assert bound.data[0].operation.blocks[0].data[0].params == [0.125]
    if item.operation.params == item.params:
        reassemble_distributed_program(
            source, program.local_circuits, program.remote_ops, arch
        )
    else:
        message = (
            "authored_instruction.*inconsistent stored and exposed Qiskit operands"
        )
        with pytest.raises(QASM3ExporterError, match=message):
            qasm3_text(source)
        with pytest.raises(ValueError, match=message):
            split_into_qpus(source, arch)
        with pytest.raises(ValueError, match=message):
            reassemble_distributed_program(
                source, program.local_circuits, program.remote_ops, arch
            )
        with pytest.raises(ValueError, match=message):
            reassemble_distributed_program(
                program.local_circuits[0], {0: source}, program.remote_ops, arch
            )


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("boxed", [False, True])
def test_split_snapshots_symbolic_control_bodies(remote: bool, boxed: bool) -> None:
    from cmath import exp

    from qiskit.circuit import BoxOp, Gate, Parameter
    from qiskit.circuit.library import CPhaseGate
    from qiskit.quantum_info import Operator

    from quport.distributed import reassemble_distributed_program

    theta = Parameter("theta")
    definition = QuantumCircuit(2, name="authored_rotation")
    if boxed:
        box_body = QuantumCircuit(2)
        box_body.append(CPhaseGate(3 * theta, ctrl_state=0), [0, 1])
        definition.append(BoxOp(box_body), [0, 1])
        rotation = Gate(definition.name, 2, [theta])
        rotation.definition = definition
    else:
        definition.cp(3 * theta, 0, 1)
        rotation = definition.to_gate()
    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys, 1)
    other = arch.block_of_qpu(1).compute[0] if remote else 1
    with source.for_loop(range(2)):
        with source.if_test((source.clbits[0], True)):
            source.append(rotation, [0, other])
    program = split_into_qpus(source, arch)

    def nested_gate(loop: QuantumCircuit) -> Gate:
        return loop.data[0].operation.blocks[0].data[0].operation

    def check_bound(circuit: QuantumCircuit) -> None:
        loop = circuit.data[0].operation.blocks[0]
        gate = nested_gate(loop)
        body = gate.definition.data[0].operation.blocks[0] if boxed else gate.definition
        active = 2 if boxed else 3
        assert Operator(body).data[active, active] == exp(0.375j)

    def check_symbolic(loop: QuantumCircuit) -> None:
        gate = nested_gate(loop)
        assert gate.params == [theta]
        assert list(gate.definition.parameters) == [theta]
        if boxed:
            retained_body = gate.definition.data[0].operation.blocks[0]
            assert retained_body.data[0].operation.params == [3 * theta]

    if remote:
        (entry,) = program.remote_ops
        _, _, loop = entry.params
        pristine = entry.to_dict()
        replay = reassemble_distributed_program(
            source, program.local_circuits, program.remote_ops, arch
        )
        check_bound(replay.assign_parameters({theta: 0.125}))
        check_symbolic(source.data[0].operation.blocks[0])
        _ = source.assign_parameters({theta: 0.125})
        assert entry.to_dict() == pristine
        snapshot = loop
    else:
        bound = program.local_circuits[0].assign_parameters({theta: 0.125})
        check_bound(
            reassemble_distributed_program(
                source, {**program.local_circuits, 0: bound}, program.remote_ops, arch
            )
        )
        snapshot = source.data[0].operation.blocks[0]

    check_symbolic(snapshot)


@pytest.mark.parametrize("conditioned", [False, True])
def test_saved_boxed_gate_verifies_duration_angles_and_wire_order(
    tmp_path: Path, conditioned: bool
) -> None:
    import json
    import re
    from dataclasses import replace

    import numpy as np
    from qiskit.circuit import BoxOp, Gate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    body = QuantumCircuit(2)
    # The exporter can encounter the second wire first and reorder the
    # reloaded box's formal operands.
    body.h(1)
    body.cp(0.25, 0, 1)
    body.cx(1, 0)
    nested = QuantumCircuit(2)
    nested.append(BoxOp(body, duration=12, unit="dt"), [0, 1])
    definition = QuantumCircuit(2)
    definition.append(BoxOp(nested, duration=40, unit="dt"), [1, 0])
    gate = Gate("framed_rotation", 2, [])
    gate.definition = definition

    arch = _wide_gate_arch(2, 1)
    source = QuantumCircuit(arch.n_phys, int(conditioned))
    other = arch.block_of_qpu(1).compute[0]
    if conditioned:
        with source.if_test((source.clbits[0], True)):
            source.append(gate, [0, other])
    else:
        source.append(gate, [0, other])
    program = split_into_qpus(source, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    (saved,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0],
        params=tuple(saved["params"]),
        control=saved.get("control"),
        definition_sha256=saved.get("definition_sha256"),
    )
    if conditioned:
        (proof,) = saved["control"]["body_gates"]
        legacy = replace(manifest, control={**saved["control"], "body_gates": []})
    else:
        proof = saved
        legacy = replace(manifest, definition_sha256=None)
    assert len(proof["definition_sha256"]) == 64

    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)
    path.write_text(original, encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    expected = QuantumCircuit(2)
    expected.compose(body, qubits=[1, 0], inplace=True)

    for claim in (manifest, legacy):
        merged = reassemble_distributed_program(loaded, local, [claim], arch)
        operation = merged.data[0].operation
        if conditioned:
            operation = operation.blocks[0].data[0].operation
        flattened = QuantumCircuit(2)

        def inline_boxes(scope: QuantumCircuit, wires: list[int]) -> None:
            for item in scope.data:
                positions = [wires[scope.find_bit(bit).index] for bit in item.qubits]
                if isinstance(item.operation, BoxOp):
                    inline_boxes(item.operation.blocks[0], positions)
                else:
                    flattened.append(item.operation, positions)

        inline_boxes(operation.definition, [0, 1])
        np.testing.assert_allclose(
            Operator(flattened).data, Operator(expected).data, rtol=0, atol=1e-15
        )

    message = (
        "different classical control" if conditioned else "different gate definition"
    )
    for changed in (
        original.replace("cp(0.25)", "cp(-0.25)", 1),
        original.replace("40dt", "41dt", 1),
        original.replace("12dt", "13dt", 1),
        re.sub(r"(?m)\bcx (\w+), (\w+);", r"cx \2, \1;", original, count=1),
    ):
        assert changed != original
        path.write_text(changed, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            reassemble_distributed_program(
                _load_qasm_circuit(path), local, [manifest], arch
            )


@pytest.mark.parametrize("boxed", [False, True])
def test_saved_phased_gate_verifies_exact_phase_and_body(
    tmp_path: Path, boxed: bool
) -> None:
    import json
    from cmath import exp
    from dataclasses import replace

    from qiskit.circuit import BoxOp, Gate
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    body = QuantumCircuit(2, global_phase=0.125)
    for angle in (1e16, 0.0625, -1e16):
        body.append(GlobalPhaseGate(angle), [])
    body.cp(0.25, 0, 1)
    if boxed:
        definition = QuantumCircuit(2)
        definition.append(BoxOp(body, duration=40, unit="dt"), [0, 1])
    else:
        definition = body
    gate = Gate("phased_rotation", 2, [])
    gate.definition = definition

    arch = _wide_gate_arch(2, 1)
    source = QuantumCircuit(arch.n_phys, int(boxed))
    other = arch.block_of_qpu(1).compute[0]
    if boxed:
        with source.if_test((source.clbits[0], True)):
            source.append(gate, [0, other])
    else:
        source.append(gate, [0, other])
    program = split_into_qpus(source, arch)
    paths = write_distributed_program(program, tmp_path / "bundle")
    (saved,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0],
        params=tuple(saved["params"]),
        control=saved.get("control"),
        definition_sha256=saved.get("definition_sha256"),
    )
    if boxed:
        (proof,) = saved["control"]["body_gates"]
        legacy = replace(manifest, control={**saved["control"], "body_gates": []})
    else:
        proof = saved
        legacy = replace(manifest, definition_sha256=None)
    assert len(proof["definition_sha256"]) == 64

    local = {
        qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path = tmp_path / "mapped.qasm"
    original = qasm3_text(source)
    path.write_text(original, encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    for claim in (manifest, legacy):
        merged = reassemble_distributed_program(loaded, local, [claim], arch)
        operation = merged.data[0].operation
        if boxed:
            operation = operation.blocks[0].data[0].operation
            checked = operation.definition.data[0].operation.blocks[0]
        else:
            checked = operation.definition
        assert Operator(checked).data[3, 3] == pytest.approx(
            exp(0.4375j), rel=0, abs=1e-15
        )

    message = "different classical control" if boxed else "different gate definition"
    for changed in (
        original.replace("gphase(0.0625)", "gphase(0.06250000000000001)", 1),
        original.replace("cp(0.25)", "cp(-0.25)", 1),
    ):
        assert changed != original
        path.write_text(changed, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            reassemble_distributed_program(
                _load_qasm_circuit(path), local, [manifest], arch
            )


def test_portable_phase_digest_preserves_legacy_and_exact_cancellation() -> None:
    from qiskit.circuit.library import DiagonalGate, GlobalPhaseGate

    from quport.distributed import _portable_gate_definition_digest

    plain = QuantumCircuit(2)
    plain.cp(0.25, 0, 1)
    plain.x(1)
    legacy = "d6da4195c774fbfe63cedfe02d0ac8263445e0a4883ed6b2ac336b7bff39d8d9"
    assert _portable_gate_definition_digest(plain.to_gate()) == legacy

    phased = plain.copy()
    phased.global_phase = 0.125
    for phase in (1e16, -0.125, -1e16):
        phased.append(GlobalPhaseGate(phase), [])
    assert _portable_gate_definition_digest(phased.to_gate()) == legacy

    diagonal = DiagonalGate([1, -1, 1, 1])
    assert _portable_gate_definition_digest(diagonal) == (
        "fad309b7e3b9da8241d8c1737e3567ce534f0a554afd0ed770982435a49fc5d3"
    )


@pytest.mark.parametrize("idle_wire", [False, True])
def test_boxed_gate_with_nonportable_scope_has_no_digest(idle_wire: bool) -> None:
    from qiskit.circuit import BoxOp, Gate

    body = QuantumCircuit(2)
    if idle_wire:
        body.x(0)
    else:
        body.cx(0, 1)
    definition = QuantumCircuit(2)
    definition.append(
        BoxOp(body, duration=None if idle_wire else float("nan"), unit="ns"), [0, 1]
    )
    gate = Gate("partial_box", 2, [])
    gate.definition = definition

    arch = _wide_gate_arch(2, 1)
    source = QuantumCircuit(arch.n_phys)
    source.append(gate, [0, arch.block_of_qpu(1).compute[0]])
    (operation,) = split_into_qpus(source, arch).remote_ops
    assert operation.definition_sha256 is None


@pytest.mark.parametrize("boxed", [False, True])
def test_packed_operand_view_visits_unchanged_shared_scopes_once(boxed: bool) -> None:
    from qiskit.circuit import BoxOp, Gate, Parameter
    from qiskit.circuit.library import RZGate

    from quport.distributed import _packed_operand_view

    class CountedDefinition(QuantumCircuit):
        visits = 0

        @property
        def data(self) -> Any:
            self.visits += 1
            return super().data

    theta = Parameter("theta")
    child = RZGate(theta)
    definitions = []
    for depth in range(6):
        definition = CountedDefinition(1)
        for _ in range(2):
            definition.append(child, [0], copy=False)
        if boxed:
            child = BoxOp(definition)
        else:
            child = Gate(f"shared_{depth}", 1, [theta])
            child.definition = definition
        definitions.append(definition)
    circuit = QuantumCircuit(1)
    circuit.append(child, [0], copy=False)
    for definition in definitions:
        definition.visits = 0

    assert _packed_operand_view(circuit) is circuit
    assert [definition.visits for definition in definitions] == [1] * len(definitions)


@pytest.mark.parametrize("as_gate", [False, True])
@pytest.mark.parametrize("remote", [False, True])
def test_wrapped_control_body_preserves_each_binding(
    tmp_path: Path, as_gate: bool, remote: bool
) -> None:
    from cmath import exp

    from qiskit.circuit import BoxOp, Gate, Parameter
    from qiskit.circuit.library import CPhaseGate
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text, reassemble_distributed_program

    if as_gate:
        pytest.importorskip("qiskit_qasm3_import")
        from quport.cli import _load_qasm_circuit

    theta = Parameter("theta")
    box_body = QuantumCircuit(2)
    box_body.append(CPhaseGate(3 * theta, ctrl_state=0), [0, 1])
    boxed = Gate("boxed_rotation", 2, [theta])
    definition = QuantumCircuit(2)
    definition.append(BoxOp(box_body), [0, 1])
    boxed.definition = definition

    wrapper_body = QuantumCircuit(2, name="wrapped_box")
    wrapper_body.append(boxed, [0, 1])
    if as_gate:
        wrapper = Gate(wrapper_body.name, 2, [theta])
        wrapper.definition = wrapper_body
    else:
        wrapper = wrapper_body.to_instruction()

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys)
    other = arch.block_of_qpu(1).compute[0] if remote else 1
    source.append(wrapper, [0, other])
    original_program = split_into_qpus(source, arch)
    pristine = qasm3_text(source) if as_gate else None

    def inner_gate(circuit: QuantumCircuit) -> Gate:
        wrapper_definition = circuit.data[0].operation.definition
        box_definition = wrapper_definition.data[0].operation.definition
        return box_definition.data[0].operation.blocks[0].data[0].operation

    # A bound replay must also retain its own copy of the boxed body.
    replayed = reassemble_distributed_program(
        source, original_program.local_circuits, original_program.remote_ops, arch
    )
    assert Operator(inner_gate(replayed.assign_parameters({theta: 0.125}))).data[
        2, 2
    ] == exp(0.375j)
    assert inner_gate(source).params == [3 * theta]

    first = source.assign_parameters({theta: 0.125})
    first_text = qasm3_text(first) if as_gate else None
    second = source.assign_parameters({theta: 0.375})
    assert source.data[0].operation.params == [theta]
    assert first.data[0].operation.params == [0.125]
    if not remote:
        assert inner_gate(original_program.local_circuits[0]).params == [3 * theta]
    exposed = list(inner_gate(source).params)

    path = tmp_path / "wrapped.qasm"
    for circuit, program, value, known_text in (
        (source, original_program, 0.25, pristine),
        (first, split_into_qpus(first, arch), 0.125, first_text),
        (second, split_into_qpus(second, arch), 0.375, None),
    ):
        replayed = reassemble_distributed_program(
            circuit, program.local_circuits, program.remote_ops, arch
        )
        if replayed.parameters:
            replayed = replayed.assign_parameters({theta: value})
        assert Operator(inner_gate(replayed)).data[2, 2] == exp(3j * value)

        if as_gate:
            text = qasm3_text(circuit)
            if known_text is not None:
                assert text == known_text
            path.write_text(text, encoding="utf-8")
            loaded = _load_qasm_circuit(path)
            if loaded.parameters:
                loaded = loaded.assign_parameters({"theta": value})
            assert Operator(inner_gate(loaded)).data[2, 2] == pytest.approx(
                exp(3j * value), rel=0, abs=1e-15
            )
    assert inner_gate(source).params == exposed


@pytest.mark.parametrize("base_name", ["rx", "ry", "rz", "p", "global_phase", "cp"])
def test_live_local_replay_recovers_annotated_gate_operands(base_name: str) -> None:
    import numpy as np
    from qiskit.circuit import AnnotatedOperation, ControlModifier, Parameter
    from qiskit.circuit.library import (
        CPhaseGate,
        GlobalPhaseGate,
        PhaseGate,
        RXGate,
        RYGate,
        RZGate,
    )
    from qiskit.quantum_info import Operator

    from quport.distributed import reassemble_distributed_program

    theta = Parameter("theta")
    gate = {
        "rx": RXGate,
        "ry": RYGate,
        "rz": RZGate,
        "p": PhaseGate,
        "global_phase": GlobalPhaseGate,
        "cp": CPhaseGate,
    }[base_name]
    modifier = ControlModifier(1, 0)
    control = AnnotatedOperation(gate(theta), modifier)
    arch = _wide_gate_arch(1, control.num_qubits)
    source = QuantumCircuit(arch.n_phys, 1)
    with source.if_test((source.clbits[0], True)):
        source.append(control, list(arch.block_of_qpu(0).compute))

    before = source.assign_parameters({theta: 0.25})
    first = split_into_qpus(before, arch)
    after = source.assign_parameters({theta: 0.75})
    second = split_into_qpus(after, arch)
    for circuit, program, value in ((before, first, 0.25), (after, second, 0.75)):
        replayed = reassemble_distributed_program(
            circuit, program.local_circuits, program.remote_ops, arch
        )
        body = replayed.data[0].operation.blocks[0]
        np.testing.assert_allclose(
            Operator(body).data,
            Operator(AnnotatedOperation(gate(value), modifier)).data,
            rtol=0,
            atol=1e-15,
        )


def test_qasm3_text_detaches_nested_loop_operands_before_renaming() -> None:
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import CPhaseGate

    from quport.distributed import qasm3_text

    theta = Parameter("theta")
    source = QuantumCircuit(2, 1)
    source.rx(theta, 0)
    with source.for_loop(range(2), theta):
        with source.if_test((source.clbits[0], True)):
            source.append(CPhaseGate(theta, ctrl_state=0), [0, 1])

    first = qasm3_text(source)
    assert "input float[64] theta;" in first
    assert "for int quport_loop_index0 " in first
    assert "cp_o0(quport_loop_index0)" in first
    loop_body = source.data[1].operation.blocks[0]
    item = loop_body.data[0].operation.blocks[0].data[0]
    assert item.params == item.operation.params == [theta]
    assert qasm3_text(source) == first


@pytest.mark.parametrize("implicit", [False, True])
def test_qasm3_text_keeps_loop_variables_from_shadowing_quantum_registers(
    implicit: bool,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import QuantumRegister, qasm3
    from qiskit.circuit import Parameter

    from quport.distributed import qasm3_text

    register = QuantumRegister(1, "_" if implicit else "index")
    index = None if implicit else Parameter(register.name)
    circuit = QuantumCircuit(register)
    with circuit.for_loop(range(2), index):
        circuit.rx(0.25 if index is None else index, 0)

    loaded = qasm3.loads(qasm3_text(circuit))
    _, restored_index, body = loaded.data[0].operation.params
    assert body.data[0].qubits == (body.qubits[0],)
    assert body.data[0].operation.params == [0.25 if implicit else restored_index]


def test_qasm3_text_keeps_a_classical_input_visible_inside_a_loop() -> None:
    from qiskit.circuit import Parameter
    from qiskit.circuit.classical import expr, types

    from quport.distributed import qasm3_text

    flag = expr.Var.new("flag", types.Bool())
    index = Parameter("flag")
    circuit = QuantumCircuit(1, inputs=[flag])
    with circuit.for_loop(range(2), index):
        with circuit.if_test(flag):
            circuit.rx(index, 0)

    source = qasm3_text(circuit)
    assert "input bool flag;" in source
    assert "if (flag) {" in source
    assert "for int flag in" not in source


def _uint_loop_index(name: str) -> Any:
    from qiskit.circuit import CircuitError, ForLoopOp
    from qiskit.circuit.classical import expr, types

    index = expr.Var.new(name, types.Uint(8))
    try:
        ForLoopOp(range(2), index, QuantumCircuit(inputs=[index]))
    except CircuitError as error:
        if "expects a loop_parameter parameter" not in str(error):
            raise
        pytest.skip("this Qiskit version supports only legacy loop indices")
    return index


def test_qasm3_text_keeps_a_typed_index_and_its_uses_in_scope() -> None:
    from qiskit import QuantumRegister
    from qiskit.circuit import ForLoopOp
    from qiskit.circuit.classical import expr

    from quport.distributed import _qasm_export_view, qasm3_text

    index = _uint_loop_index("i")
    body = QuantumCircuit(1, inputs=[index])
    with body.if_test(expr.equal(index, 1)):
        body.x(0)
    loop = ForLoopOp(range(2), index, body)

    circuit = QuantumCircuit(QuantumRegister(1, "i"))
    circuit.append(loop, [0])
    exported = _qasm_export_view(circuit)
    _, restored_index, restored_body = exported.data[0].operation.params
    assert restored_index != index
    assert restored_index.type == index.type
    assert restored_body.data[0].operation.condition == expr.equal(restored_index, 1)
    source = qasm3_text(circuit)
    assert "for uint[8] i in" not in source
    assert "x i[0];" in source


@pytest.mark.parametrize(
    ("indexset", "index_name"),
    [
        (range(1, 5, 2), "loop index"),
        (range(4, -2, -2), "loop index"),
        (range(-4, -1, -1), "loop index"),
        ((), "loop index"),
        ((3, -1, 0, 3), "loop index"),
        (range(2), "index𝟎"),
    ],
)
def test_qasm3_export_round_trips_integer_loop_values(
    indexset: range | tuple[int, ...],
    index_name: str,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Parameter

    from quport.distributed import qasm3_text

    circuit = QuantumCircuit(1, 1)
    index = Parameter(index_name)
    with circuit.for_loop(indexset, index):
        circuit.rx(index, 0)
        with circuit.if_test((circuit.clbits[0], 1)):
            circuit.continue_loop()
        circuit.break_loop()

    loaded = qasm3.loads(qasm3_text(circuit)).data[0].operation
    values, loaded_index, body = loaded.params
    assert tuple(values) == tuple(indexset)
    assert body.data[0].operation.params == [loaded_index]
    assert body.data[1].operation.blocks[0].data[0].operation.name == "continue_loop"
    assert body.data[2].operation.name == "break_loop"


@pytest.mark.parametrize(
    ("angle_name", "first_index_name"), [("angle", "i0"), ("a-b", "a b")]
)
def test_qasm_bundle_restores_loop_scopes_and_remote_markers(
    tmp_path: Path, angle_name: str, first_index_name: str
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Parameter

    from quport.distributed import (
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    source = QuantumCircuit(arch.n_phys, 1)
    angle = Parameter(angle_name)
    for index_name, values in ((first_index_name, range(6, -1, -2)), ("i1", ())):
        index = Parameter(index_name)
        with source.for_loop(values, index):
            source.rx(index + angle, 0)
            source.barrier(0)
    source.cx(0, 3)
    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path)
    local = {
        qpu: qasm3.loads(files[f"qpu_{qpu}"].read_text(encoding="utf-8"))
        for qpu in program.local_circuits
    }
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0],
        qpu0_marker=record["qpu0_marker"],
        qpu1_marker=record["qpu1_marker"],
        markers=tuple((entry["qpu"], entry["marker"]) for entry in record["markers"]),
    )
    assert manifest.qpu0_marker == 2

    restored = reassemble_distributed_program(source, local, [manifest], arch)
    assert [entry.operation.name for entry in restored.data] == [
        "for_loop",
        "for_loop",
        "cx",
    ]
    for entry, wanted in zip(restored.data[:2], ((6, 4, 2, 0), ()), strict=True):
        values, index, body = entry.operation.params
        assert tuple(values) == wanted
        expression = body.data[0].operation.params[0]
        assert expression.parameters == {angle, index}
        assert float(expression.bind({angle: 0.25, index: 2})) == 2.25


@pytest.mark.parametrize("legacy_writer", [False, True])
def test_reassembly_accepts_legacy_loop_parameter_declaration_suffixes(
    legacy_writer: bool,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Parameter

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys)
    angle, index = Parameter("a-b"), Parameter("a b")
    with mapped.for_loop(range(2), index):
        mapped.rx(index, 0)
    mapped.ry(angle, 0)
    mapped.cx(0, arch.block_of_qpu(1).compute[0])

    program = split_into_qpus(mapped, arch)
    # In legacy QASM the index can shadow a global name safely if no
    # expression in the loop references the global input. Qiskit 2.0 also
    # reserves the index's global name before removing its declaration.
    local = {}
    for qpu, circuit in program.local_circuits.items():
        text = qasm3.dumps(circuit).replace("for _a_b in", "for int _a_b in")
        if legacy_writer:
            text = text.replace("input float[64] _a_b;", "input float[64] _a_b_0;")
            text = text.replace("ry(_a_b)", "ry(_a_b_0)")
        local[qpu] = qasm3.loads(text)
    merged = reassemble_distributed_program(mapped, local, program.remote_ops, arch)

    _, restored_index, body = merged.data[0].operation.params
    assert body.data[0].operation.params == [restored_index]
    assert merged.data[1].operation.params == [angle]


@pytest.mark.parametrize("input_name", ["23", "2theta", "angle𝟎", "π", "angle·"])
def test_bundle_uses_portable_names_for_legacy_openqasm_inputs(
    tmp_path: Path, input_name: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Parameter

    from quport.distributed import (
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    source = QuantumCircuit(arch.n_phys)
    angle = Parameter(input_name)
    # A portable alias must also be distinct from a name already used by
    # another input. The loop uses the same object with a separate scope.
    other = Parameter(f"quport_input_{input_name.encode().hex()}")
    with source.for_loop(range(2), angle):
        source.rx(angle, 0)
    source.rz(2 * angle + other, 0)
    source.cx(0, arch.block_of_qpu(1).compute[0])

    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path)
    local = {
        qpu: qasm3.loads(files[f"qpu_{qpu}"].read_text(encoding="utf-8"))
        for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(source, local, program.remote_ops, arch)

    assert source.data[0].operation.params[1] == angle
    _, loaded_index, body = merged.data[0].operation.params
    assert loaded_index != angle
    assert body.data[0].operation.params == [loaded_index]
    expression = merged.data[1].operation.params[0]
    assert expression.parameters == {angle, other}
    assert float(expression.bind({angle: 0.25, other: 1.25})) == 1.75


@pytest.mark.parametrize(
    ("qubit_name", "bit_name", "gate_name"),
    [("2qubits", "count𝟎", "gate²"), ("ℇ", "τ", "pi"), ("data·", ";", "gate·")],
)
def test_qasm3_text_uses_portable_register_and_gate_names(
    tmp_path: Path, qubit_name: str, bit_name: str, gate_name: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.quantum_info import Operator

    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    qubits = QuantumRegister(arch.n_phys, qubit_name)
    bits = ClassicalRegister(2, bit_name)
    same_alias = ClassicalRegister(1, f"quport_symbol_{bit_name.encode().hex()}")
    source = QuantumCircuit(qubits, bits, same_alias)
    definition = QuantumCircuit(1)
    definition.rx(0.61, 0)
    gate = definition.to_gate()
    gate.name = gate_name
    source.measure(0, bits[0])
    source.measure(1, same_alias[0])
    with source.if_test((bits, 1)):
        source.append(gate, [0])
    source.cx(0, arch.block_of_qpu(1).compute[0])

    reloaded = qasm3.loads(qasm3_text(source))
    assert reloaded.num_qubits == source.num_qubits
    assert reloaded.qregs[0].name != qubit_name
    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path)
    locals_from_qasm = {
        qpu: qasm3.loads(files[f"qpu_{qpu}"].read_text(encoding="utf-8"))
        for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(
        source, locals_from_qasm, program.remote_ops, arch
    )

    assert merged.cregs == [bits, same_alias]
    tests = [item.operation for item in merged.data if item.operation.name == "if_else"]
    (condition,) = tests
    assert condition.condition == (bits, 1)
    (body,) = condition.blocks
    assert Operator(body) == Operator(definition)
    assert source.qregs == [qubits]
    assert source.cregs == [bits, same_alias]


def test_qasm3_text_reserves_a_portable_classical_alias_against_loop_shadowing() -> (
    None
):
    openqasm3 = pytest.importorskip("openqasm3.parser")
    from openqasm3 import ast
    from qiskit.circuit import Parameter
    from qiskit.circuit.classical import types

    from quport.distributed import qasm3_text

    source = QuantumCircuit(1)
    flag = source.add_input("π", types.Bool())
    index = Parameter(f"quport_symbol_{flag.name.encode().hex()}")
    with source.for_loop(range(2), index):
        with source.if_test(flag):
            source.rx(index, 0)

    program = openqasm3.parse(qasm3_text(source))
    declaration = next(
        item for item in program.statements if isinstance(item, ast.IODeclaration)
    )
    loop = next(item for item in program.statements if isinstance(item, ast.ForInLoop))
    assert declaration.identifier.name == index.name
    assert loop.identifier.name != index.name
    assert loop.block[0].condition.name == declaration.identifier.name


@pytest.mark.parametrize("kind", ["parameter", "unitary", "if_body"])
def test_a_manifest_naming_other_live_parameters_is_refused(kind: str) -> None:
    """Comparing every value without a JSON form by its type alone let a manifest
    for another angle, another matrix or another branch body pass, even when it
    was never written to a file."""
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import random_unitary

    from quport.distributed import reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )

    def circuit(variant: int) -> QuantumCircuit:
        qc = QuantumCircuit(arch.n_phys, 1)
        if kind == "parameter":
            qc.rzz(Parameter("theta" if variant else "phi"), 0, 3)
        elif kind == "unitary":
            qc.append(UnitaryGate(random_unitary(4, seed=variant)), [0, 3])
        else:
            qc.measure(0, 0)
            with qc.if_test((qc.clbits[0], 1)):
                qc.cx(1, 4)
                if variant:
                    qc.h(1)
        return qc

    honest, other = circuit(1), circuit(0)
    program = split_into_qpus(honest, arch)
    reassemble_distributed_program(
        honest, program.local_circuits, program.remote_ops, arch
    )
    foreign = split_into_qpus(other, arch).remote_ops

    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(honest, program.local_circuits, foreign, arch)


def test_the_library_writer_removes_another_bundles_summaries(
    tmp_path: Path,
) -> None:
    """A compile-dist run's layout and schedule summaries describe its own
    manifest, and the library writer replaced that manifest but left them."""
    from quport.distributed import write_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    for name in ("layout.json", "schedule.json", "schedule_trace.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    (tmp_path / "entanglement_plan.json").write_text("{}", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("mine", encoding="utf-8")
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 3)

    write_distributed_program(split_into_qpus(mapped, arch), tmp_path)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "notes.txt",
        "qpu_0.qasm",
        "qpu_1.qasm",
        "remote_ops.json",
    ]


def test_bundle_updates_replace_links_and_remove_stale_names(tmp_path: Path) -> None:
    import os

    from quport.distributed import write_distributed_program

    source = tmp_path / "source.txt"
    source.write_text("source", encoding="utf-8")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    current = bundle / "qpu_0.qasm"
    manifest = bundle / "remote_ops.json"
    try:
        current.symlink_to(source)
        (bundle / "qpu_1.qasm").symlink_to(current)
        (bundle / "qpu_2.qasm").symlink_to(bundle / "missing")
        os.link(source, manifest)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support links: {exc}")

    write_distributed_program(DistributedProgram({0: QuantumCircuit(1)}, []), bundle)

    assert source.read_text(encoding="utf-8") == "source"
    assert not current.is_symlink()
    assert not manifest.samefile(source)
    assert sorted(path.name for path in bundle.iterdir()) == [
        "qpu_0.qasm",
        "remote_ops.json",
    ]


def test_bundle_checks_every_destination_before_replacing_artifacts(
    tmp_path: Path,
) -> None:
    from quport.distributed import write_distributed_program

    target = tmp_path / "qpu_0.qasm"
    target.write_text("previous program", encoding="utf-8")
    (tmp_path / "remote_ops.json").mkdir()

    with pytest.raises(ValueError, match="bundle artifact path"):
        write_distributed_program(
            DistributedProgram({0: QuantumCircuit(1)}, []), tmp_path
        )
    assert target.read_text(encoding="utf-8") == "previous program"


@pytest.mark.parametrize("name", ["qpu_0.qasm", "qpu_7_routed.qasm"])
def test_bundle_checks_read_only_attributes_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    import os
    import stat
    from types import SimpleNamespace

    from quport.distributed import _preflight_bundle_output, write_distributed_program

    previous = QuantumCircuit(1)
    previous.x(0)
    write_distributed_program(DistributedProgram({0: previous}, []), tmp_path)
    artifact = tmp_path / name
    if not artifact.exists():
        artifact.write_text("stale program", encoding="utf-8")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    original_lstat = Path.lstat

    def windows_lstat(path: Path) -> os.stat_result:
        entry = original_lstat(path)
        if path == artifact:
            return cast(
                os.stat_result,
                SimpleNamespace(
                    st_mode=entry.st_mode,
                    st_file_attributes=stat.FILE_ATTRIBUTE_READONLY,
                ),
            )
        return entry

    monkeypatch.setattr(Path, "lstat", windows_lstat)

    with pytest.raises(PermissionError, match="read-only bundle artifact"):
        _preflight_bundle_output(tmp_path)
    with pytest.raises(PermissionError, match="read-only bundle artifact"):
        write_distributed_program(
            DistributedProgram({0: QuantumCircuit(1)}, []), tmp_path
        )

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_bundle_read_only_windows_file_can_be_retried(tmp_path: Path) -> None:
    import os
    import stat

    from quport.distributed import write_distributed_program

    if os.name != "nt":
        pytest.skip("uses the Windows read-only file attribute")

    previous = QuantumCircuit(1)
    previous.x(0)
    write_distributed_program(DistributedProgram({0: previous}, []), tmp_path)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    artifact = tmp_path / "qpu_0.qasm"
    replacement = DistributedProgram({0: QuantumCircuit(1)}, [])
    artifact.chmod(stat.S_IREAD)
    try:
        with pytest.raises(PermissionError, match="read-only bundle artifact"):
            write_distributed_program(replacement, tmp_path)
        assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
    finally:
        artifact.chmod(stat.S_IREAD | stat.S_IWRITE)

    write_distributed_program(replacement, tmp_path)
    assert artifact.read_bytes() != before[artifact.name]


@pytest.mark.parametrize(
    "damage",
    [
        "missing-qpu",
        "missing-marker",
        "ambiguous-label",
        "missing-label",
        "wrong-wire",
        "duplicate-index",
    ],
)
def test_bundle_refuses_manifest_that_disagrees_with_its_programs(
    tmp_path: Path, damage: str
) -> None:
    from dataclasses import replace

    from quport.distributed import remote_barrier_label, write_distributed_program

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 3)
    mapped.cz(1, 4)
    program = split_into_qpus(mapped, arch)
    write_distributed_program(program, tmp_path)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    if damage == "missing-qpu":
        del program.local_circuits[1]
        message = "bundle has no program"
    elif damage == "missing-marker":
        op = program.remote_ops[0]
        program.remote_ops[0] = replace(op, qpu0_marker=2, markers=((0, 2), (1, 0)))
        message = "references missing marker"
    elif damage in ("ambiguous-label", "missing-label"):
        op = program.remote_ops[0]
        program.remote_ops[0] = replace(op, qpu0_marker=None, markers=())
        circuit = program.local_circuits[0]
        if damage == "ambiguous-label":
            circuit.barrier(0, label=remote_barrier_label(0))
        else:
            del circuit.data[0]
        message = "no marker position or uniquely labeled marker"
    elif damage == "duplicate-index":
        first, second = program.remote_ops
        program.remote_ops[1] = replace(second, index=first.index)
        message = "multiple remote operations name source instruction"
    else:
        program.local_circuits[0].data.clear()
        program.local_circuits[0].barrier(1, label=remote_barrier_label(0))
        message = "does not mark the operands"

    with pytest.raises(ValueError, match=message):
        write_distributed_program(program, tmp_path)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("kept", [0, 1])
def test_bundle_refuses_leftover_remote_markers(tmp_path: Path, kept: int) -> None:
    from dataclasses import replace

    from quport.distributed import remote_barrier_label, write_distributed_program

    arch = _wide_gate_arch(2, 2)
    mapped = QuantumCircuit(arch.n_phys)
    # Splitting treats ordinary source barriers independently of their label.
    mapped.barrier(0, label=remote_barrier_label(100))
    mapped.cx(0, 3)
    mapped.cx(3, 0)
    program = split_into_qpus(mapped, arch)
    assert len(program.remote_ops) == 2
    program.local_circuits[0].barrier(0, label="quport_remote_note")
    write_distributed_program(program, tmp_path)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    with pytest.raises(
        ValueError, match="has an unexpected marker for remote operation"
    ):
        write_distributed_program(
            replace(program, remote_ops=program.remote_ops[:kept]), tmp_path
        )

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("label", ["routing stage", "quport_remote_note"])
def test_bundle_replays_explicit_markers_with_ordinary_labels(
    tmp_path: Path, label: str
) -> None:
    import json
    from dataclasses import replace

    from qiskit.circuit import Barrier
    from qiskit.quantum_info import Operator

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        reassemble_distributed_program,
        remote_barrier_label,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    other = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.barrier(0, label="local checkpoint")
    mapped.x(0)
    mapped.x(other)
    mapped.cx(0, other)
    program = split_into_qpus(mapped, arch)
    local = program.local_circuits
    for circuit in local.values():
        for index, item in enumerate(circuit.data):
            if isinstance(
                item.operation, Barrier
            ) and item.operation.label == remote_barrier_label(0):
                circuit.data[index] = item.replace(
                    operation=Barrier(len(item.qubits), label=label)
                )

    paths = write_distributed_program(program, tmp_path / "bundle")
    (live,) = program.remote_ops
    (record,) = json.loads(paths["remote_ops"].read_text(encoding="utf-8"))
    assert record["markers"] == [{"qpu": 0, "marker": 1}, {"qpu": 1, "marker": 0}]
    loaded = {qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in local}
    saved = replace(live, params=tuple(record["params"]))
    merged = reassemble_distributed_program(mapped, local, [live], arch)
    for circuit in (
        merged,
        reassemble_distributed_program(mapped, loaded, [saved], arch),
    ):
        np.testing.assert_array_equal(Operator(circuit).data, Operator(mapped).data)


@pytest.mark.parametrize("endpoint", [0, 1])
@pytest.mark.parametrize("duplicate_label", [False, True])
def test_bundle_checks_explicit_offsets_against_remote_marker_labels(
    tmp_path: Path, endpoint: int, duplicate_label: bool
) -> None:
    import json
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.quantum_info import Operator

    from quport.distributed import (
        reassemble_distributed_program,
        remote_barrier_label,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.barrier(0, 2)
    mapped.x(0)
    mapped.ry(0.71, 2)
    mapped.cx(0, 2)
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    (remote,) = program.remote_ops
    assert remote.markers == ((0, 1), (1, 1))

    if duplicate_label:
        local = program.local_circuits[endpoint]
        local.barrier(2 * endpoint, label=remote_barrier_label(0))
    else:
        # The earlier barrier has the same wires as the real marker. Using
        # it would move the CX ahead of that QPU's single-qubit gate.
        offsets = [1, 1]
        offsets[endpoint] = 0
        program.remote_ops[0] = replace(
            remote,
            qpu0_marker=offsets[0],
            qpu1_marker=offsets[1],
            markers=tuple(enumerate(offsets)),
        )

    with pytest.raises(ValueError, match="disagrees with the labeled barriers"):
        write_distributed_program(program, tmp_path)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before

    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    reloaded = {
        qpu: qasm3.loads(files[f"qpu_{qpu}"].read_text(encoding="utf-8"))
        for qpu in (0, 1)
    }
    reloaded_remote = replace(
        remote,
        qpu0_marker=record["qpu0_marker"],
        qpu1_marker=record["qpu1_marker"],
        markers=tuple((m["qpu"], m["marker"]) for m in record["markers"]),
    )
    restored = reassemble_distributed_program(mapped, reloaded, [reloaded_remote], arch)
    assert Operator(restored).equiv(Operator(mapped))
    rewrite = write_distributed_program(
        DistributedProgram(reloaded, [reloaded_remote]), tmp_path
    )
    assert json.loads(rewrite["remote_ops"].read_text(encoding="utf-8")) == [record]


def _edit_bundle_artifact_preserving_mtime(path: Path) -> bytes:
    before = path.stat()
    original = path.read_bytes()
    edited = original.replace(b" q;", b" r;").replace(b" q[", b" r[")
    assert edited != original
    path.write_bytes(edited)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    return edited


def test_bundle_can_replace_hard_linked_originals(tmp_path: Path) -> None:
    from quport.distributed import write_distributed_program

    previous = QuantumCircuit(1)
    previous.x(0)
    write_distributed_program(DistributedProgram({0: previous}, []), tmp_path)
    first = tmp_path / "qpu_0.qasm"
    second = tmp_path / "qpu_1.qasm"
    external = tmp_path / "saved-program.qasm"
    before = first.read_bytes()
    try:
        second.hardlink_to(first)
        external.hardlink_to(first)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support hard links: {exc}")

    replacement = DistributedProgram({0: QuantumCircuit(1), 1: QuantumCircuit(1)}, [])
    write_distributed_program(replacement, tmp_path)

    assert not first.samefile(second)
    assert first.read_bytes() == second.read_bytes() != before
    assert external.read_bytes() == before
    assert not (tmp_path / ".quport-write").exists()


@pytest.mark.parametrize(
    "when",
    [
        "edit-during-staging",
        pytest.param(
            "edit-preserving-mtime",
            marks=pytest.mark.skipif(os.name != "posix", reason="POSIX change times"),
        ),
        "create-during-staging",
        "recreate-after-backup",
    ],
)
def test_bundle_publication_preserves_an_independent_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    from quport.distributed import write_distributed_program

    previous = QuantumCircuit(1)
    previous.x(0)
    targets = {1: previous}
    if when != "create-during-staging":
        targets[0] = previous
    write_distributed_program(DistributedProgram(targets, []), tmp_path)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    target = tmp_path / "qpu_0.qasm"
    saved = b"// independent file save\nOPENQASM 3.0;\nqubit q;\n"

    if when == "recreate-after-backup":
        replace = Path.replace

        def save_after_backup(source: Path, destination: Path) -> Path:
            result = replace(source, destination)
            if source == target and destination.parent.name == "previous":
                target.write_bytes(saved)
            return result

        monkeypatch.setattr(Path, "replace", save_after_backup)
    else:
        write = Path.write_text

        def save_during_staging(path: Path, data: str, *args, **kwargs) -> int:
            nonlocal saved
            result = write(path, data, *args, **kwargs)
            if path.name == "remote_ops.json" and path.parent.name == "new":
                if when == "edit-preserving-mtime":
                    saved = _edit_bundle_artifact_preserving_mtime(target)
                else:
                    target.write_bytes(saved)
            return result

        monkeypatch.setattr(Path, "write_text", save_during_staging)

    replacement = DistributedProgram({0: QuantumCircuit(1), 1: QuantumCircuit(1)}, [])
    with pytest.raises(OSError, match="bundle artifact changed"):
        write_distributed_program(replacement, tmp_path)

    assert target.read_bytes() == saved
    for name in ("qpu_1.qasm", "remote_ops.json"):
        assert (tmp_path / name).read_bytes() == before[name]
    staging = tmp_path / ".quport-write"
    if when == "recreate-after-backup":
        backup = staging / "previous" / target.name
        assert backup.read_bytes() == before[target.name]
    else:
        assert not staging.exists()


@pytest.mark.parametrize("had_prior_file", [False, True], ids=["new", "existing"])
@pytest.mark.parametrize(
    "change",
    [
        "edit-in-place",
        pytest.param(
            "edit-preserving-mtime",
            marks=pytest.mark.skipif(os.name != "posix", reason="POSIX change times"),
        ),
    ],
)
def test_bundle_reports_a_save_before_publication_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, had_prior_file: bool, change: str
) -> None:
    from quport.distributed import write_distributed_program

    previous = QuantumCircuit(1)
    previous.x(0)
    originals = {0: previous, 1: previous} if had_prior_file else {1: previous}
    write_distributed_program(DistributedProgram(originals, []), tmp_path)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    target = tmp_path / "qpu_0.qasm"
    saved = b'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nh q[0];\n'
    replace = Path.replace

    def save_as_manifest_installs(source: Path, destination: Path) -> Path:
        nonlocal saved
        result = replace(source, destination)
        if source.parent.name == "new" and destination.name == "remote_ops.json":
            if change == "edit-preserving-mtime":
                saved = _edit_bundle_artifact_preserving_mtime(target)
            else:
                target.write_bytes(saved)
        return result

    monkeypatch.setattr(Path, "replace", save_as_manifest_installs)
    replacement = DistributedProgram({0: QuantumCircuit(1), 1: QuantumCircuit(1)}, [])
    with pytest.raises(OSError, match="bundle artifact changed"):
        write_distributed_program(replacement, tmp_path)

    assert target.read_bytes() == saved
    for name in ("qpu_1.qasm", "remote_ops.json"):
        assert (tmp_path / name).read_bytes() == before[name]
    backup = tmp_path / ".quport-write" / "previous" / target.name
    if had_prior_file:
        assert backup.read_bytes() == before[target.name]
    else:
        assert not backup.exists()


def test_bundle_restores_replaced_and_stale_files_after_publish_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quport.distributed import write_distributed_program

    previous = QuantumCircuit(1)
    previous.x(0)
    write_distributed_program(DistributedProgram({0: previous}, []), tmp_path)
    (tmp_path / "qpu_7_routed.qasm").write_text("stale program", encoding="utf-8")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    original_replace = Path.replace

    def fail_manifest(source: Path, target: Path) -> Path:
        if source.parent.name == "new" and target.name == "remote_ops.json":
            raise PermissionError("manifest is busy")
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_manifest)

    with pytest.raises(PermissionError, match="manifest is busy"):
        write_distributed_program(
            DistributedProgram({0: QuantumCircuit(1)}, []), tmp_path
        )

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("had_stale_program", [False, True], ids=["new", "existing"])
def test_bundle_reports_an_independent_save_of_an_unexpected_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, had_stale_program: bool
) -> None:
    from quport.distributed import write_distributed_program

    previous = QuantumCircuit(1)
    previous.x(0)
    write_distributed_program(DistributedProgram({0: previous}, []), tmp_path)
    stale = tmp_path / "qpu_7_routed.qasm"
    if had_stale_program:
        stale.write_bytes(b"// previous routed program\n")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    saved = b"// independently saved routed program\nOPENQASM 3.0;\nqubit q;\n"
    replace = Path.replace

    def save_program_after_manifest(source: Path, target: Path) -> Path:
        result = replace(source, target)
        if source.parent.name == "new" and target.name == "remote_ops.json":
            stale.write_bytes(saved)
        return result

    monkeypatch.setattr(Path, "replace", save_program_after_manifest)
    replacement = DistributedProgram({0: QuantumCircuit(1), 1: QuantumCircuit(1)}, [])
    with pytest.raises(OSError, match="bundle artifact changed"):
        write_distributed_program(replacement, tmp_path)

    assert stale.read_bytes() == saved
    assert not (tmp_path / "qpu_1.qasm").exists()
    for name in ("qpu_0.qasm", "remote_ops.json"):
        assert (tmp_path / name).read_bytes() == before[name]
    staging = tmp_path / ".quport-write"
    if had_stale_program:
        assert (staging / "previous" / stale.name).read_bytes() == before[stale.name]
    else:
        assert not staging.exists()


@pytest.mark.parametrize("had_prior_file", [False, True], ids=["new", "existing"])
@pytest.mark.parametrize(
    "change",
    [
        "edit-in-place",
        "replace-with-same-bytes",
        pytest.param(
            "edit-preserving-mtime",
            marks=pytest.mark.skipif(os.name != "posix", reason="POSIX change times"),
        ),
    ],
)
def test_bundle_rollback_preserves_an_independent_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, had_prior_file: bool, change: str
) -> None:
    from quport.distributed import write_distributed_program

    previous = QuantumCircuit(1)
    previous.x(0)
    original = {0: previous, 1: previous} if had_prior_file else {1: previous}
    write_distributed_program(DistributedProgram(original, []), tmp_path)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    target = tmp_path / "qpu_0.qasm"
    replacement = DistributedProgram({qpu: QuantumCircuit(1) for qpu in range(3)}, [])
    replace = Path.replace
    edited = b""

    def edit_program_and_fail_manifest(source: Path, destination: Path) -> Path:
        nonlocal edited
        if source.parent.name == "new" and destination.name == "remote_ops.json":
            if change == "edit-in-place":
                edited = b"// independently edited program\nOPENQASM 3.0;\nqubit q;\n"
                target.write_bytes(edited)
            elif change == "edit-preserving-mtime":
                edited = _edit_bundle_artifact_preserving_mtime(target)
            else:
                edited = target.read_bytes()
                incoming = tmp_path / "edited.qasm"
                incoming.write_bytes(edited)
                replace(incoming, target)
            raise PermissionError("manifest is busy")
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", edit_program_and_fail_manifest)
    with pytest.raises(OSError, match="bundle artifact changed before rollback"):
        write_distributed_program(replacement, tmp_path)

    assert target.read_bytes() == edited
    for name in ("qpu_1.qasm", "remote_ops.json"):
        assert (tmp_path / name).read_bytes() == before[name]
    assert not (tmp_path / "qpu_2.qasm").exists()
    backup = tmp_path / ".quport-write" / "previous" / target.name
    if had_prior_file:
        assert backup.read_bytes() == before[target.name]
    else:
        assert not backup.exists()


@pytest.mark.parametrize("manifest_fails", [False, True], ids=["verified", "failed"])
def test_bundle_rollback_preserves_an_independent_removal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manifest_fails: bool
) -> None:
    from quport.distributed import write_distributed_program

    previous = QuantumCircuit(1)
    previous.x(0)
    write_distributed_program(
        DistributedProgram({0: previous, 1: previous}, []), tmp_path
    )
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    removed = tmp_path / "qpu_0.qasm"
    replace = Path.replace

    def remove_installed_program(source: Path, target: Path) -> Path:
        if source.parent.name == "new" and target.name == "remote_ops.json":
            removed.unlink()
            if manifest_fails:
                raise PermissionError("manifest is busy")
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", remove_installed_program)
    replacement = DistributedProgram({qpu: QuantumCircuit(1) for qpu in range(3)}, [])
    with pytest.raises(OSError) as failure:
        write_distributed_program(replacement, tmp_path)

    assert not removed.exists()
    assert not (tmp_path / "qpu_2.qasm").exists()
    for name in ("qpu_1.qasm", "remote_ops.json"):
        assert (tmp_path / name).read_bytes() == before[name]
    backup = tmp_path / ".quport-write" / "previous" / removed.name
    assert backup.read_bytes() == before[removed.name]
    assert "bundle artifact changed before rollback" in str(failure.value)


def test_bundle_preserves_originals_when_restoration_is_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quport.distributed import write_distributed_program

    program = DistributedProgram({0: QuantumCircuit(1)}, [])
    write_distributed_program(program, tmp_path)
    previous_qasm = (tmp_path / "qpu_0.qasm").read_bytes()
    original_replace = Path.replace

    def block_publish_and_restore(source: Path, target: Path) -> Path:
        if source.parent.name == "new" and target.name == "remote_ops.json":
            raise PermissionError("manifest is busy")
        if source.parent.name == "previous" and target.name == "qpu_0.qasm":
            raise PermissionError("program is busy")
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", block_publish_and_restore)

    with pytest.raises(OSError, match="could not restore the previous bundle"):
        write_distributed_program(program, tmp_path)

    backup = tmp_path / ".quport-write" / "previous" / "qpu_0.qasm"
    assert backup.read_bytes() == previous_qasm


def test_bundle_restores_other_entries_when_one_backup_is_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quport.distributed import write_distributed_program

    first, second = QuantumCircuit(1), QuantumCircuit(1)
    first.x(0)
    second.h(0)
    write_distributed_program(DistributedProgram({0: first, 1: second}, []), tmp_path)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    original_replace = Path.replace

    def block_one_backup(source: Path, target: Path) -> Path:
        if source.parent.name == "new" and target.name == "remote_ops.json":
            raise PermissionError("manifest is busy")
        if source.parent.name == "previous" and target.name == "qpu_1.qasm":
            raise PermissionError("this stale program is busy")
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", block_one_backup)
    with pytest.raises(OSError, match="could not restore the previous bundle"):
        write_distributed_program(
            DistributedProgram({0: QuantumCircuit(1), 2: QuantumCircuit(1)}, []),
            tmp_path,
        )

    for name in ("qpu_0.qasm", "remote_ops.json"):
        assert (tmp_path / name).read_bytes() == before[name]
    assert not (tmp_path / "qpu_2.qasm").exists()
    backup = tmp_path / ".quport-write" / "previous" / "qpu_1.qasm"
    assert backup.read_bytes() == before["qpu_1.qasm"]


@pytest.mark.parametrize("phase", ["backup", "publish"])
def test_bundle_restores_previous_files_after_interrupt_during_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    from quport.distributed import write_distributed_program

    previous = QuantumCircuit(1)
    previous.x(0)
    write_distributed_program(DistributedProgram({0: previous}, []), tmp_path)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    replacement = DistributedProgram({0: QuantumCircuit(1), 1: QuantumCircuit(1)}, [])
    original_replace = Path.replace

    def interrupt_after_rename(source: Path, target: Path) -> Path:
        result = original_replace(source, target)
        if phase == "backup" and source == tmp_path / "qpu_0.qasm":
            raise KeyboardInterrupt
        if (
            phase == "publish"
            and source.parent.name == "new"
            and target.name == "qpu_1.qasm"
        ):
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(Path, "replace", interrupt_after_rename)

    with pytest.raises(KeyboardInterrupt):
        write_distributed_program(replacement, tmp_path)

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("moved_entry", ["destination", "staging"])
def test_bundle_does_not_clean_up_another_writers_staging_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moved_entry: str
) -> None:
    from quport.distributed import write_distributed_program

    directory = tmp_path / "bundle"
    moved = tmp_path / "moved"
    staging = directory / ".quport-write"
    previous = QuantumCircuit(1)
    previous.x(0)
    write_distributed_program(DistributedProgram({0: previous}, []), directory)
    original = (directory / "qpu_0.qasm").read_bytes()
    replace = Path.replace

    def move_directory_after_install(source: Path, target: Path) -> Path:
        result = replace(source, target)
        if source.parent.name == "new" and target.name == "qpu_0.qasm":
            if moved_entry == "destination":
                directory.rename(moved)
                directory.mkdir()
            else:
                staging.rename(moved)
            staging.mkdir()
            (staging / "pending.txt").write_text("other writer", encoding="utf-8")
        return result

    monkeypatch.setattr(Path, "replace", move_directory_after_install)
    with pytest.raises(OSError, match="could not restore the previous bundle"):
        write_distributed_program(
            DistributedProgram({0: QuantumCircuit(1)}, []), directory
        )

    assert (staging / "pending.txt").read_text(encoding="utf-8") == "other writer"
    original_staging = moved / staging.name if moved_entry == "destination" else moved
    assert (original_staging / "previous" / "qpu_0.qasm").read_bytes() == original


def test_bundle_refuses_an_overlapping_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from quport.distributed import write_distributed_program

    ready = Event()
    resume = Event()
    original_replace = Path.replace

    def pause_writer(source: Path, target: Path) -> Path:
        if source.parent.name == "new" and target.name == "qpu_0.qasm":
            ready.set()
            assert resume.wait(timeout=10)
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", pause_writer)
    program = DistributedProgram({0: QuantumCircuit(1)}, [])
    with ThreadPoolExecutor(max_workers=1) as pool:
        initial = pool.submit(write_distributed_program, program, tmp_path)
        try:
            assert ready.wait(timeout=10)
            with pytest.raises(OSError, match="bundle write already in progress"):
                write_distributed_program(program, tmp_path)
        finally:
            resume.set()
        assert initial.result(timeout=10)["qpu_0"].is_file()

    write_distributed_program(program, tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "qpu_0.qasm",
        "remote_ops.json",
    ]


def test_genuine_array_parameters_survive_the_manifest_check() -> None:
    """A one-element array is written to JSON as its number, an array with a
    NaN is not equal to itself element by element, and an array nested in a
    dict was still compared by its printed text: all three genuine manifests
    were refused."""
    import dataclasses
    import json

    import numpy as np
    from qiskit.circuit import Instruction

    from quport.distributed import reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )

    class Tagged(Instruction):
        def validate_parameter(self, parameter: Any) -> Any:
            return parameter

    for param, from_json in [
        (np.array([0.5]), True),
        (np.array(0.5), True),
        (np.array([np.nan, 1.0]), False),
        ({"m": np.arange(4.0).reshape(2, 2)}, True),
    ]:
        definition = QuantumCircuit(2)
        definition.cx(0, 1)
        tagged = Tagged("tagged", 2, 0, [param])
        tagged.definition = definition
        mapped = QuantumCircuit(arch.n_phys)
        mapped.append(tagged, [0, 3])
        program = split_into_qpus(mapped, arch)
        ops = program.remote_ops
        if from_json:
            with np.printoptions(precision=2):
                ops = [
                    dataclasses.replace(
                        op, params=json.loads(json.dumps(op.to_dict()["params"]))
                    )
                    for op in ops
                ]
        reassemble_distributed_program(mapped, program.local_circuits, ops, arch)


class _Tagged(Instruction):
    """An instruction that takes any parameter as it is given."""

    def validate_parameter(self, parameter: Any) -> Any:
        return parameter


def _mapped_with_tagged(arch: MultiQPUArchitecture, param: Any) -> QuantumCircuit:
    definition = QuantumCircuit(2)
    definition.cx(0, 1)
    tagged = _Tagged("tagged", 2, 0, [param])
    tagged.definition = definition
    mapped = QuantumCircuit(arch.n_phys)
    mapped.append(tagged, [0, 3])
    return mapped


def _manifest_array_dtype(dtype: str) -> np.dtype:
    try:
        return np.dtype(dtype)
    except TypeError:
        if dtype == "timedelta64[0D]":
            pytest.skip("this NumPy version rejects zero-multiplier timedelta dtypes")
        raise


@pytest.mark.parametrize(
    ("first_dtype", "first_value", "other_dtype", "other"),
    [
        ("int64", 2**53 + 1, "float64", float(2**53)),
        ("int64", 2**53 + 1, "complex128", complex(2**53)),
        ("uint64", 2**64 - 1, "float64", float(2**64)),
        ("int64", 2**63 - 1, "uint64", 2**63),
        ("int64", 5, "complex128", 5 + 1j),
        ("int64", 5, "float64", 5.5),
        ("int64", 5, "float64", float("inf")),
        ("timedelta64[D]", 1, "int64", 1),
        ("timedelta64[D]", 2**63 - 1, "timedelta64[s]", -86400),
        ("datetime64[D]", 2**63 - 1, "datetime64[s]", -86400),
        ("timedelta64[Y]", 2**62, "timedelta64[M]", 0),
        ("timedelta64[M]", 2**63 - 1, "timedelta64[ns]", 2**63 - 1),
        ("timedelta64[M]", 0, "timedelta64[D]", 0),
        ("timedelta64[0D]", 1, "timedelta64[D]", 1),
        ("datetime64[M]", 362, "datetime64[D]", 11016),
    ],
)
def test_a_live_manifest_naming_different_mixed_dtype_array_values_is_refused(
    first_dtype: str, first_value: int, other_dtype: str, other: int | float | complex
) -> None:
    from dataclasses import replace

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    first = np.array([first_value], dtype=_manifest_array_dtype(first_dtype))
    second = np.array([other], dtype=_manifest_array_dtype(other_dtype))
    for actual, named in ((first, second), (second, first)):
        mapped = _mapped_with_tagged(arch, actual)
        program = split_into_qpus(mapped, arch)
        foreign = replace(program.remote_ops[0], params=(named,))
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(
                mapped, program.local_circuits, [foreign], arch
            )


@pytest.mark.parametrize(
    "other_dtype", ["uint64", "float64", "complex128", "longdouble", "clongdouble"]
)
def test_a_live_manifest_accepts_equivalent_mixed_dtype_arrays(
    other_dtype: str,
) -> None:
    from dataclasses import replace

    import numpy as np

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    other = np.zeros(1, dtype=other_dtype)
    other.real[0] = 2**53 + 1
    integer = np.array([int(other[0].real)], dtype=np.int64)
    for actual, named in ((integer, other), (other, integer)):
        mapped = _mapped_with_tagged(arch, actual)
        program = split_into_qpus(mapped, arch)
        same = replace(program.remote_ops[0], params=(named,))
        reassemble_distributed_program(mapped, program.local_circuits, [same], arch)


@pytest.mark.parametrize(
    ("left_dtype", "left_count", "right_dtype", "right_count"),
    [
        ("datetime64[D]", 1, "datetime64[h]", 24),
        ("timedelta64[D]", 1, "timedelta64[h]", 24),
        ("timedelta64[2s]", 3 * 2**61, "timedelta64[3s]", 2 * 2**61),
        ("datetime64[2Y]", 3 * 2**61, "datetime64[3Y]", 2 * 2**61),
        ("timedelta64[2Y]", 3 * 2**61, "timedelta64[3Y]", 2 * 2**61),
        ("timedelta64[W]", 0, "timedelta64[as]", 0),
        ("datetime64[Y]", 0, "datetime64[as]", 0),
        ("datetime64[M]", -4801, "datetime64[D]", -146128),
        ("datetime64[M]", 362, "datetime64[D]", 11017),
        ("datetime64[Y]", 400 * 10**10, "datetime64[D]", 146097 * 10**10),
        ("timedelta64[M]", -(2**63), "timedelta64[ns]", -(2**63)),
        ("timedelta64", 1, "timedelta64[2D]", 1),
        ("timedelta64[0D]", 1, "timedelta64[0D]", 2),
        (">M8[2D]", 4, "<M8[D]", 8),
    ],
)
def test_a_live_manifest_accepts_equivalent_temporal_array_units(
    left_dtype: str, left_count: int, right_dtype: str, right_count: int
) -> None:
    from dataclasses import replace

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    arrays = []
    for name, count in ((left_dtype, left_count), (right_dtype, right_count)):
        dtype = _manifest_array_dtype(name)
        raw_dtype = np.dtype("int64").newbyteorder(dtype.byteorder)
        arrays.append(np.array([count, -(2**63)], dtype=raw_dtype).view(dtype))
    first, other = arrays
    mapped = _mapped_with_tagged(arch, first)
    program = split_into_qpus(mapped, arch)
    same = replace(program.remote_ops[0], params=(other,))
    reassemble_distributed_program(mapped, program.local_circuits, [same], arch)


def test_temporal_array_parameters_survive_manifest_json() -> None:
    import json
    from dataclasses import replace

    import numpy as np

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    mapped = _mapped_with_tagged(arch, np.array([1], dtype="datetime64[M]"))
    program = split_into_qpus(mapped, arch)
    (op,) = program.remote_ops
    params = tuple(json.loads(json.dumps(op.to_dict()["params"])))
    assert params == ({"type": "date", "repr": "1970-02-01"},)
    persisted = replace(op, params=params)
    reassemble_distributed_program(mapped, program.local_circuits, [persisted], arch)


@pytest.mark.parametrize("dtype", ["longdouble", "clongdouble"])
def test_live_object_array_parameters_preserve_extended_precision(dtype: str) -> None:
    import json
    from dataclasses import replace

    import numpy as np

    from quport.distributed import reassemble_distributed_program

    arch = _wide_gate_arch(2, 2)
    scalar = np.zeros(1, dtype=dtype)
    scalar.real[0] = np.nextafter(np.longdouble(0.5), np.longdouble(1))
    if dtype == "clongdouble":
        scalar.imag[0] = 0.25
    wide = scalar[0]
    narrow = float(wide) if dtype == "longdouble" else complex(wide)
    mapped = _mapped_with_tagged(arch, np.array([{"value": wide}], dtype=object))
    program = split_into_qpus(mapped, arch)
    (op,) = program.remote_ops
    params = tuple(json.loads(json.dumps(op.to_dict()["params"])))
    persisted = replace(op, params=params)
    reassemble_distributed_program(mapped, program.local_circuits, [persisted], arch)

    other = replace(op, params=(np.array([{"value": narrow}], dtype=object),))
    if wide.real.as_integer_ratio() == narrow.real.as_integer_ratio():
        reassemble_distributed_program(mapped, program.local_circuits, [other], arch)
    else:
        with pytest.raises(ValueError, match="gives parameters"):
            reassemble_distributed_program(
                mapped, program.local_circuits, [other], arch
            )


@pytest.mark.parametrize("kind", ["values", "shape", "body"])
def test_a_live_manifest_naming_other_nested_values_is_refused(kind: str) -> None:
    """An array or a circuit inside a dict parameter was compared by its type
    alone even in a live manifest, so one naming other values passed."""
    import dataclasses

    import numpy as np

    from quport.distributed import reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    first, second = QuantumCircuit(2), QuantumCircuit(2)
    first.cx(0, 1)
    second.cz(0, 1)
    named, actual = {
        "values": ({"m": np.array([1.0, 2.0])}, {"m": np.array([3.0, 4.0])}),
        "shape": ({"m": np.zeros(2)}, {"m": np.zeros((3, 3))}),
        "body": ({"b": first}, {"b": second}),
    }[kind]
    mapped = _mapped_with_tagged(arch, actual)
    program = split_into_qpus(mapped, arch)
    reassemble_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch
    )
    foreign = [dataclasses.replace(op, params=(named,)) for op in program.remote_ops]

    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(mapped, program.local_circuits, foreign, arch)


@pytest.mark.filterwarnings(
    "ignore:the matrix subclass is not the recommended way:PendingDeprecationWarning"
)
def test_subclassed_and_object_array_parameters_survive_the_manifest_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only an exact ``ndarray`` or ``QuantumCircuit`` read back from JSON was
    compared by its type, so a matrix or a circuit subclass written at another
    print precision or terminal width was refused; and an object array with a
    NaN never matched its own copy."""
    import copy
    import dataclasses
    import json

    import numpy as np

    from quport.distributed import reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )

    class Body(QuantumCircuit):
        pass

    wide = Body(2)
    for _ in range(40):
        wide.h(0)
    wide.cx(0, 1)
    for param in (np.matrix([[0.123456789, 2.0]]), wide):
        mapped = _mapped_with_tagged(arch, param)
        program = split_into_qpus(mapped, arch)
        monkeypatch.setenv("COLUMNS", "40")
        with np.printoptions(precision=2):
            text = json.dumps(program.remote_ops[0].to_dict()["params"])
        monkeypatch.setenv("COLUMNS", "200")
        ops = [dataclasses.replace(program.remote_ops[0], params=json.loads(text))]
        reassemble_distributed_program(mapped, program.local_circuits, ops, arch)

    mapped = _mapped_with_tagged(arch, np.array([np.nan, "a"], dtype=object))
    program = split_into_qpus(mapped, arch)
    reassemble_distributed_program(
        mapped, program.local_circuits, copy.deepcopy(program.remote_ops), arch
    )


@pytest.mark.parametrize("kind", ["int-key-array", "int-key-circuit", "one-element"])
def test_a_json_manifest_is_read_by_the_form_it_was_written_in(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Only a circuit or an array the check reached by walking the Python
    value had its text reduced to its type, so one the writer put in another
    form -- under a dict with other than string keys, or as the element of a
    one-element array -- was compared by text, and refused when written at
    another print precision or terminal width."""
    import dataclasses
    import json

    import numpy as np

    from quport.distributed import reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    body = QuantumCircuit(2)
    for _ in range(40):
        body.h(0)
    body.cx(0, 1)
    if kind == "int-key-array":
        param: Any = {0: np.array([0.123456789, 2.0])}
    elif kind == "int-key-circuit":
        param = {0: body}
    else:
        param = np.empty(1, dtype=object)
        param[0] = {"m": np.array([0.123456789, 2.0]), "b": body}
    mapped = _mapped_with_tagged(arch, param)
    program = split_into_qpus(mapped, arch)
    monkeypatch.setenv("COLUMNS", "40")
    with np.printoptions(precision=2):
        text = json.dumps(program.remote_ops[0].to_dict()["params"])
    monkeypatch.setenv("COLUMNS", "200")
    ops = [dataclasses.replace(program.remote_ops[0], params=json.loads(text))]

    reassemble_distributed_program(mapped, program.local_circuits, ops, arch)


@pytest.mark.filterwarnings(
    "ignore:the matrix subclass is not the recommended way:PendingDeprecationWarning"
)
@pytest.mark.parametrize("dtype", ["text", "object"])
def test_a_text_or_object_matrix_parameter_matches_its_copy(dtype: str) -> None:
    """A raveled matrix is still a matrix, so comparing its elements one by
    one compared the matrix with itself again, without end."""
    import copy

    import numpy as np

    from quport.distributed import reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    param = (
        np.matrix([["a", "b"]])
        if dtype == "text"
        else np.matrix([[1, None]], dtype=object)
    )
    mapped = _mapped_with_tagged(arch, param)
    program = split_into_qpus(mapped, arch)

    reassemble_distributed_program(
        mapped, program.local_circuits, copy.deepcopy(program.remote_ops), arch
    )


@pytest.mark.parametrize(
    "kind", ["deque-arrays", "deque-circuits", "subarray-field", "nan-keyed"]
)
def test_a_live_manifest_naming_other_values_in_any_container_is_refused(
    kind: str,
) -> None:
    """A circuit or an array the check reached only through the written form
    -- in a deque, a structured array's field, or a dict whose NaN key is
    another object -- was compared by its type alone, as if read back from
    JSON, so a live manifest naming other values passed."""
    import collections
    import dataclasses

    import numpy as np

    from quport.distributed import reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    first, second = np.array([1.0, 2.0]), np.array([3.0, 4.0])
    cx, cz = QuantumCircuit(2), QuantumCircuit(2)
    cx.cx(0, 1)
    cz.cz(0, 1)
    field = [("a", "f8", (2,))]
    actual, named = {
        "deque-arrays": (collections.deque([first]), collections.deque([second])),
        "deque-circuits": (collections.deque([cx]), collections.deque([cz])),
        "subarray-field": (
            np.array([([1.0, 2.0],), ([5.0, 6.0],)], dtype=field),
            np.array([([3.0, 4.0],), ([5.0, 6.0],)], dtype=field),
        ),
        "nan-keyed": ({float("nan"): first}, {float("nan"): second}),
    }[kind]
    mapped = _mapped_with_tagged(arch, actual)
    program = split_into_qpus(mapped, arch)
    foreign = [dataclasses.replace(op, params=(named,)) for op in program.remote_ops]

    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(mapped, program.local_circuits, foreign, arch)


def test_a_set_is_written_in_one_order_whatever_the_print_options() -> None:
    """Items were sorted by their repr, which for a NumPy scalar follows the
    print options, so a genuine manifest written under legacy printing listed
    them in another order and was refused."""
    import json

    import numpy as np

    from quport.distributed import _json_safe_value, _params_match

    param = frozenset({np.float64(0.25), 1.0, "x"})
    with np.printoptions(legacy="1.25"):
        legacy = json.loads(json.dumps(_json_safe_value(param)))

    assert legacy == _json_safe_value(param)
    assert _params_match([legacy], [param])


def test_extended_precision_parameters_are_written_as_numbers() -> None:
    """Their item() gives back the same type, so writing one recursed until
    Python gave up, and so did checking a manifest naming one."""
    import copy

    import numpy as np

    from quport.distributed import _json_safe_value, reassemble_distributed_program

    assert _json_safe_value(np.longdouble(0.5)) == 0.5
    assert _json_safe_value(np.clongdouble(1 + 2j)) == {
        "type": "complex",
        "real": 1.0,
        "imag": 2.0,
    }
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    mapped = _mapped_with_tagged(arch, np.longdouble(0.5))
    program = split_into_qpus(mapped, arch)
    reassemble_distributed_program(
        mapped, program.local_circuits, copy.deepcopy(program.remote_ops), arch
    )


@pytest.mark.parametrize("held", ["bare", "in-a-deque"])
def test_a_manifest_naming_a_circuit_for_an_array_is_refused(held: str) -> None:
    """A circuit against an array fell through to the written forms, which
    compared the same pair again, until Python gave up."""
    import collections
    import dataclasses

    import numpy as np

    from quport.distributed import reassemble_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    body = QuantumCircuit(2)
    body.cx(0, 1)
    actual: Any = np.array([1.0, 2.0])
    named: Any = body
    if held == "in-a-deque":
        actual, named = collections.deque([actual]), collections.deque([named])
    mapped = _mapped_with_tagged(arch, actual)
    program = split_into_qpus(mapped, arch)
    foreign = [dataclasses.replace(op, params=(named,)) for op in program.remote_ops]

    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(mapped, program.local_circuits, foreign, arch)


def test_an_array_holding_one_array_is_written_as_its_element() -> None:
    """Its item() is an array, the same type as itself, so it was written as
    its text and checked by its type alone, and a manifest naming another
    value passed."""
    import dataclasses
    import json

    import numpy as np

    from quport.distributed import _json_safe_value, reassemble_distributed_program

    param = np.empty(1, dtype=object)
    param[0] = np.array([0.5])
    assert _json_safe_value(param) == 0.5
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    mapped = _mapped_with_tagged(arch, param)
    program = split_into_qpus(mapped, arch)
    other = json.loads('{"type": "ndarray", "repr": "[array([0.7])]"}')
    foreign = [dataclasses.replace(op, params=(other,)) for op in program.remote_ops]

    with pytest.raises(ValueError, match="gives parameters"):
        reassemble_distributed_program(mapped, program.local_circuits, foreign, arch)


def test_set_items_match_in_any_order() -> None:
    """Items were matched in the order each side sorted them, and the two
    sides sorted a circuit differently, so a genuine set holding a hashable
    circuit was refused, read back or copied; a manifest whose set an older
    version wrote in another order was refused too."""
    import copy
    import json

    from quport.distributed import RemoteOp, _params_match

    class HashableCircuit(QuantumCircuit):
        def __hash__(self) -> int:
            return id(self)

    first, second = HashableCircuit(1), HashableCircuit(1)
    first.h(0)
    second.x(0)
    for param in (frozenset({first, "zzz"}), frozenset({first, second})):
        written = RemoteOp("g", 0, 3, 0, 1, (param,), (), 0).to_dict()["params"]
        assert _params_match(json.loads(json.dumps(written)), [param])
        assert _params_match([copy.deepcopy(param)], [param])

    param = {1, "a", None, (1, 2), 2.5}
    (written,) = RemoteOp("g", 0, 3, 0, 1, (param,), (), 0).to_dict()["params"]
    reordered = {"type": "set", "items": list(reversed(written["items"]))}
    assert _params_match([reordered], [param])
    assert not _params_match(
        [{"type": "set", "items": [1, "a", None, [1, 2]]}], [param]
    )


def test_a_live_extended_precision_parameter_is_compared_unrounded() -> None:
    import json
    from collections import deque

    import numpy as np

    from quport.distributed import _json_safe_value, _params_match

    tenth = np.longdouble(1) / np.longdouble(10)
    assert _params_match([tenth.copy()], [tenth])
    assert not _params_match([np.nextafter(tenth, np.longdouble(1))], [tenth])
    assert _params_match([np.longdouble("nan")], [np.longdouble("nan")])
    for container in (deque, frozenset):
        value = container([tenth])
        other = container([np.nextafter(tenth, np.longdouble(1))])
        written = json.loads(json.dumps(_json_safe_value(value)))
        assert _params_match([written], [value])
        assert not _params_match([other], [value])


def test_nested_live_arrays_keep_their_shape_and_complex_components() -> None:
    from collections import deque

    import numpy as np

    from quport.distributed import _params_match

    assert not _params_match([deque([np.array(3)])], [deque([np.array([3])])])
    first = np.array([complex(float("nan"), 4), 1])
    second = np.array([complex(float("nan"), 5), 1])
    assert _params_match([first], [first.copy()])
    assert not _params_match([first], [second])


def test_a_large_set_of_alike_items_is_matched() -> None:
    """Every item of a set of NaNs matches every other, and pairing them up
    recursed once per item, past Python's limit, from a thousand items on."""
    import copy
    import json

    from quport.distributed import RemoteOp, _params_match

    param = frozenset(float("nan") for _ in range(1500))
    written = RemoteOp("g", 0, 3, 0, 1, (param,), (), 0).to_dict()["params"]

    assert _params_match(json.loads(json.dumps(written)), [param])
    assert _params_match([copy.deepcopy(param)], [param])


def test_extended_precision_complex_numbers_compare_part_by_part() -> None:
    """A NaN in either part made the whole numbers NaN, which were taken as
    equal, so the other part went unchecked."""
    import numpy as np

    from quport.distributed import _params_match

    assert not _params_match([np.clongdouble("nan+1j")], [np.clongdouble("nan+2j")])
    assert not _params_match([np.clongdouble("1+nanj")], [np.clongdouble("5+nanj")])
    assert not _params_match([np.longdouble("nan")], [np.clongdouble("3+nanj")])
    assert _params_match([np.clongdouble("nan+2j")], [np.clongdouble("nan+2j")])


def test_a_set_item_without_a_hash_is_still_compared() -> None:
    """Counting items by key raised TypeError for a value whose type defines
    equality and so has no hash; such items are paired one by one."""
    from quport.distributed import _params_match

    class Loose(float):
        def __eq__(self, other: object) -> bool:
            return float(self) == other

    named = [{"type": "frozenset", "items": [Loose(1.5), 2]}]

    assert _params_match(named, [frozenset({1.5, 2})])
    assert not _params_match(named, [frozenset({2.5, 2})])


def test_a_set_item_keys_as_the_base_value_it_is_written_as() -> None:
    """Counting keyed an item by its own hash, so a ``str`` subclass hashed
    apart from its value refused its genuine manifest, read back or copied."""
    import copy
    import json

    from quport.distributed import RemoteOp, _params_match

    class Tag(str):
        def __hash__(self) -> int:
            return hash(("tag", str.__str__(self)))

        def __eq__(self, other: object) -> bool:
            return str.__eq__(self, other)

    class IdStr(str):
        def __hash__(self) -> int:
            return id(self)

        def __eq__(self, other: object) -> bool:
            return str.__eq__(self, other)

    for param in (frozenset({Tag("x"), "y"}), frozenset({IdStr("x"), 2})):
        written = RemoteOp("g", 0, 3, 0, 1, (param,), (), 0).to_dict()["params"]
        assert _params_match(json.loads(json.dumps(written)), [param])
        assert _params_match([copy.deepcopy(param)], [param])


def test_a_string_compares_as_its_written_value_by_every_route() -> None:
    """A str subclass with its own equality was compared by it in a tuple,
    or in a set holding a nested set, but by its written value in a plain
    set; and a str-subclass key hashed apart from its value refused its own
    mapping, read back from JSON."""
    import json
    from collections.abc import Iterator, Mapping

    from quport.distributed import RemoteOp, _params_match

    class Caseless(str):
        def __eq__(self, other: object) -> bool:
            return isinstance(other, str) and self.lower() == other.lower()

        def __hash__(self) -> int:
            return hash(self.lower())

    class Tag(str):
        def __hash__(self) -> int:
            return hash(("tag", str.__str__(self)))

        def __eq__(self, other: object) -> bool:
            return str.__eq__(self, other)

    class FrozenMap(Mapping[Any, Any]):
        def __init__(self, items: dict[Any, Any]) -> None:
            self._items = items

        def __getitem__(self, key: Any) -> Any:
            return self._items[key]

        def __iter__(self) -> Iterator[Any]:
            return iter(self._items)

        def __len__(self) -> int:
            return len(self._items)

        def __hash__(self) -> int:
            return 0

    def read_back(param: Any) -> Any:
        written = RemoteOp("g", 0, 3, 0, 1, (param,), (), 0).to_dict()["params"]
        return json.loads(json.dumps(written))

    for param in (
        (Caseless("x"), "y"),
        frozenset({Caseless("x"), "y"}),
        frozenset({Caseless("x"), frozenset({1})}),
    ):
        foreign = json.loads(json.dumps(read_back(param)).replace('"x"', '"X"'))
        assert _params_match(read_back(param), [param])
        assert not _params_match(foreign, [param])
    for param in (FrozenMap({Tag("a"): 1}), frozenset({FrozenMap({Tag("a"): 1})})):
        assert _params_match(read_back(param), [param])


def test_a_mapping_whose_keys_collide_as_written_still_matches() -> None:
    """Two keys one string as written -- kept apart by a subclass's own hash
    -- made the counting key sort their values, which raised TypeError, and
    made the pairwise route refuse what the counting route accepted."""
    import copy
    import json
    from collections.abc import Iterator, Mapping

    from quport.distributed import _json_safe_value, _params_match

    class Tag(str):
        def __hash__(self) -> int:
            return hash(("tag", str.__str__(self)))

        def __eq__(self, other: object) -> bool:
            return type(other) is type(self) and str.__eq__(self, other)

    class FrozenMap(Mapping[Any, Any]):
        def __init__(self, items: dict[Any, Any]) -> None:
            self._items = items

        def __getitem__(self, key: Any) -> Any:
            return self._items[key]

        def __iter__(self) -> Iterator[Any]:
            return iter(self._items)

        def __len__(self) -> int:
            return len(self._items)

        def __hash__(self) -> int:
            return 0

    mapping = FrozenMap({"a": 1, Tag("a"): "x"})
    for param in (
        mapping,
        (mapping, 7),
        frozenset({mapping, 7}),
        frozenset({mapping, frozenset({1})}),
    ):
        assert _params_match([copy.deepcopy(param)], [param])
        written = json.loads(json.dumps(_json_safe_value(param)))
        assert _params_match([written], [param])
    for other in (0.5, "a", frozenset({7})):
        assert not _params_match([mapping], [other])
    assert _json_safe_value(mapping) == {
        "type": "mapping",
        "entries": [["a", 1], ["a", "x"]],
    }


def test_a_refused_write_creates_no_directory(tmp_path: Path) -> None:
    from qiskit.circuit import Clbit

    from quport.distributed import write_distributed_program

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    bits = [Clbit() for _ in range(2)]
    mapped = QuantumCircuit(
        QuantumRegister(arch.n_phys, "q"),
        ClassicalRegister(bits=bits, name="c"),
        ClassicalRegister(bits=bits[:1], name="first"),
        ClassicalRegister(0, "empty"),
    )
    mapped.measure(0, bits[0])
    target = tmp_path / "bundle"

    with pytest.raises(ValueError, match="empty classical alias"):
        write_distributed_program(split_into_qpus(mapped, arch), target)
    assert not target.exists()


@pytest.mark.parametrize("saved", [False, True])
def test_standalone_store_has_one_owner_and_keeps_across_qpu_order(
    tmp_path: Path, saved: bool
) -> None:
    from qiskit.circuit import Store
    from qiskit.circuit.classical import expr

    from quport.cli import _load_qasm_circuit
    from quport.distributed import (
        reassemble_distributed_program,
        write_distributed_program,
    )

    arch = _wide_gate_arch(2, 2)
    first, second = arch.block_of_qpu(1).compute
    mapped = QuantumCircuit(arch.n_phys, 2)
    measured, flag = mapped.clbits
    mapped.measure(first, measured)
    mapped.store(flag, measured)
    with mapped.if_test((flag, True)):
        mapped.x(second)
    mapped.store(flag, expr.logic_not(flag))
    with mapped.if_test((flag, True)):
        mapped.x(0)
    mapped.measure(second, measured)

    program = split_into_qpus(mapped, arch)
    assert [
        sum(isinstance(item.operation, Store) for item in circuit.data)
        for circuit in program.local_circuits.values()
    ] == [2, 0]
    locals_by_qpu = program.local_circuits
    if saved:
        pytest.importorskip("qiskit_qasm3_import")
        paths = write_distributed_program(program, tmp_path)
        locals_by_qpu = {
            qpu: _load_qasm_circuit(paths[f"qpu_{qpu}"]) for qpu in locals_by_qpu
        }

    assert (
        reassemble_distributed_program(mapped, locals_by_qpu, program.remote_ops, arch)
        == mapped
    )

    qpu0 = locals_by_qpu[0]
    corrupt = qpu0.copy_empty_like()
    for item in qpu0.data:
        operation = item.operation
        if isinstance(operation, Store):
            item = item.replace(
                operation=Store(operation.lvalue, expr.logic_not(operation.rvalue))
            )
        corrupt.append(item)
    with pytest.raises(ValueError, match="classical store|classical effects"):
        reassemble_distributed_program(
            mapped, {**locals_by_qpu, 0: corrupt}, program.remote_ops, arch
        )
