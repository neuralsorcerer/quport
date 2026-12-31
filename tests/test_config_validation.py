# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from quport.config import MultiQPUConfig


@pytest.mark.parametrize(
    ("field", "value", "msg"),
    [
        ("async_overlap", -0.1, "async_overlap must be non-negative"),
        ("async_overlap", 1.1, r"async_overlap must be in \[0, 1\]"),
        ("optimization_level", 4, "optimization_level must be between 0 and 3"),
        ("layout_method", "   ", "layout_method must be a non-empty string"),
        ("routing_method", "", "routing_method must be a non-empty string"),
    ],
)
def test_rejects_invalid_fields(field: str, value: object, msg: str) -> None:
    kwargs: dict[str, Any] = {field: value}
    with pytest.raises(ValueError, match=msg):
        MultiQPUConfig(**kwargs)


@pytest.mark.parametrize(
    "value",
    [
        np.complex128(0.25 + 0.5j),
        np.array(0.25 + 0j),
        np.array(np.complex128(0.25 + 0.5j), dtype=object),
        np.array(True),
        np.array(np.False_, dtype=object),
        np.array([0.25]),
    ],
)
def test_async_overlap_rejects_values_that_are_not_real_numeric_scalars(
    value: object,
) -> None:
    with pytest.raises(ValueError, match="async_overlap must be numeric"):
        MultiQPUConfig(async_overlap=cast(Any, value))


def test_async_overlap_accepts_a_numeric_scalar_in_a_numpy_object_array() -> None:
    value = np.empty((), dtype=object)
    value[()] = np.array(0.25)

    assert MultiQPUConfig(async_overlap=cast(Any, value)).async_overlap == 0.25


@pytest.mark.parametrize(
    "value",
    [
        Decimal("1.00000000000000000001"),
        Fraction(2**60 + 1, 2**60),
        b"1.00000000000000000001",
        np.array(Decimal("1.00000000000000000001"), dtype=object),
    ],
)
def test_probabilities_reject_values_that_round_down_to_one(value: object) -> None:
    from quport.config import LatencyModel

    with pytest.raises(ValueError, match=r"async_overlap must be in \[0, 1\]"):
        MultiQPUConfig(async_overlap=cast(Any, value))
    with pytest.raises(ValueError, match=r"epr_success_prob must be within \(0, 1\]"):
        LatencyModel(epr_success_prob=cast(Any, value)).expected_epr_time()


@pytest.mark.parametrize(
    "value",
    [
        Decimal("-1e-400"),
        "-1e-99999999999999999999999999999",
        b"-1e-99999999999999999999999999999",
    ],
)
def test_async_overlap_rejects_negative_values_that_round_to_zero(
    value: object,
) -> None:
    with pytest.raises(ValueError, match="async_overlap must be non-negative"):
        MultiQPUConfig(async_overlap=cast(Any, value))

    assert MultiQPUConfig(async_overlap=cast(Any, Decimal("-0"))).async_overlap == 0
    signed_zero = cast(Any, "-0e-99999999999999999999999999999")
    assert MultiQPUConfig(async_overlap=signed_zero).async_overlap == 0


@pytest.mark.parametrize("extension", ["json", "yaml"])
@pytest.mark.parametrize(
    ("spelling", "message"),
    [
        ("1.00000000000000000001", r"async_overlap must be in \[0, 1\]"),
        ("-1.0e-400", "async_overlap must be non-negative"),
        ("-1.0e-99999999999999999999999999999", "async_overlap must be non-negative"),
    ],
)
def test_config_file_validates_overlap_before_rounding(
    tmp_path: Path, extension: str, spelling: str, message: str
) -> None:
    from quport.config import load_config

    path = tmp_path / f"config.{extension}"
    if extension == "yaml":
        pytest.importorskip("yaml")
        source = f"<<: {{async_overlap: {spelling}}}\n"
    else:
        source = f'{{"async_overlap": {spelling}}}'
    path.write_text(source, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_config(path)

    path.write_text(
        source.replace(spelling, "0.99999999999999999999"), encoding="utf-8"
    )
    assert load_config(path).async_overlap == 1.0


def test_yaml_base_sixty_floats_keep_exact_config_boundaries(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    from quport.config import load_config

    path = tmp_path / "config.yaml"
    path.write_text("<<: {async_overlap: 0:01.0000000000000001}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"async_overlap must be in \[0, 1\]"):
        load_config(path)

    path.write_text(
        "async_overlap: 0:00.99999999999999999\n"
        "switch_reconfig_delay: 2501999792983:36:33.0\n",
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.async_overlap == 1.0
    assert config.switch_reconfig_delay == 2**53 + 1


@pytest.mark.parametrize("offset", [0, 2**970 - 1])
def test_yaml_base_sixty_loads_a_finite_delay_at_the_float_ceiling(
    tmp_path: Path, offset: int
) -> None:
    from sys import float_info

    from quport.config import load_config
    from quport.schedule import validate_network_limits

    pytest.importorskip("yaml")
    path = tmp_path / "config.yaml"
    expected = int(float_info.max) + offset
    minutes, seconds = divmod(expected, 60)
    path.write_text(
        f"switch_reconfig_delay: {minutes}:{seconds:02}.0\n", encoding="utf-8"
    )

    config = load_config(path)
    assert config.switch_reconfig_delay == expected
    validate_network_limits(config)


@pytest.mark.parametrize("dtype", [np.int64, object])
def test_latency_keeps_large_integer_coefficients_in_numpy_arrays(dtype: type) -> None:
    from quport.config import LatencyModel

    coefficient = 2**53 + 1
    array = cast(Any, np.array(coefficient, dtype=dtype))
    model = LatencyModel(oneq=array, twoq=1.0, epr_gen=array)

    assert model.estimate_latency(1, 1, 0, 0) == float(coefficient + 1)
    assert model.expected_epr_time(3) == float(3 * coefficient)


@pytest.mark.parametrize(
    "coefficient", [Decimal(2**53 + 1), Fraction(2**53 + 1), str(2**53 + 1)]
)
def test_latency_keeps_exact_integer_values_across_scalar_types(
    coefficient: Decimal | Fraction | str,
) -> None:
    from quport.config import LatencyModel

    integer = 2**53 + 1
    coefficient_arg = cast(Any, coefficient)
    model = LatencyModel(oneq=coefficient_arg, twoq=1.0, epr_gen=coefficient_arg)

    assert model.estimate_latency(1, 1, 0, 0) == float(integer + 1)
    assert model.expected_epr_time(3) == float(3 * integer)


@pytest.mark.parametrize("unit", ["ns", "s"])
def test_numpy_durations_do_not_become_hardware_counts(unit: str) -> None:
    for field in ("n_qpus", "comm_qubits_per_qpu", "grid_rows", "optimization_level"):
        with pytest.raises(ValueError, match=f"{field} must be an integer"):
            MultiQPUConfig(**{field: np.timedelta64(2, unit)})  # type: ignore[arg-type]


def test_rejects_non_boolean_async_classical() -> None:
    with pytest.raises(ValueError, match="async_classical must be a boolean"):
        MultiQPUConfig(async_classical=1)  # type: ignore[arg-type]


def test_accepts_and_normalizes_config_file_basis_gate_lists() -> None:
    cfg = MultiQPUConfig(basis_gates=[" rz ", "sx", "x", "cx"])

    assert cfg.basis_gates == ("rz", "sx", "x", "cx")


def test_rejects_string_basis_gates() -> None:
    with pytest.raises(ValueError, match="basis_gates must be a sequence"):
        MultiQPUConfig(basis_gates="cx")  # type: ignore[arg-type]


def test_rejects_empty_basis_gates() -> None:
    with pytest.raises(ValueError, match="basis_gates must contain at least one"):
        MultiQPUConfig(basis_gates=())


def test_rejects_empty_gate_name() -> None:
    with pytest.raises(
        ValueError, match="basis_gates entries must be a non-empty string"
    ):
        MultiQPUConfig(basis_gates=("cx", "   "))


def test_dumped_json_config_round_trips_basis_gates(tmp_path: Path) -> None:
    from quport.config import dump_config, load_config

    path = tmp_path / "quport_config.json"
    cfg = MultiQPUConfig(basis_gates=("rz", "sx", "x", "cx"))

    dump_config(cfg, str(path))
    loaded = load_config(str(path))

    assert loaded.basis_gates == cfg.basis_gates


def test_load_config_rejects_non_string_keys(tmp_path: Path) -> None:
    """YAML permits non-string mapping keys; JSON does not.

    Without this check the key reaches ``MultiQPUConfig(**data)`` and surfaces as
    a ``TypeError`` about keyword arguments instead of naming the offending key.
    """
    pytest.importorskip("yaml")
    from quport.config import load_config

    config = tmp_path / "cfg.yaml"
    config.write_text("1: 2\nn_qpus: 3\n", encoding="utf-8")

    with pytest.raises(ValueError, match="non-string key"):
        load_config(str(config))


def test_load_config_rejects_a_non_mapping_document(tmp_path: Path) -> None:
    from quport.config import load_config

    config = tmp_path / "cfg.json"
    config.write_text("[1, 2, 3]", encoding="utf-8")

    with pytest.raises(ValueError, match="must contain a mapping/object"):
        load_config(str(config))


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_load_json_rejects_nonfinite_numbers_even_in_unused_fields(
    tmp_path: Path, literal: str
) -> None:
    from quport.config import load_config

    config = tmp_path / "config.json"
    config.write_text(
        f'{{"inter_topology": "ring", "switch_reconfig_delay": {literal}}}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=f"non-finite JSON number: {literal}"):
        load_config(config)


@pytest.mark.parametrize(
    ("suffix", "contents"),
    [
        (".json", r'{"n_qpus": 2, "n_\u0071pus": 3}'),
        (".yaml", 'n_qpus: 2\n"n_qpus": 3\n'),
    ],
)
def test_load_config_rejects_explicit_duplicate_fields(
    tmp_path: Path, suffix: str, contents: str
) -> None:
    from quport.config import load_config

    if suffix == ".yaml":
        pytest.importorskip("yaml")
    path = tmp_path / f"config{suffix}"
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match="config.* repeats field 'n_qpus'"):
        load_config(path)


def test_load_yaml_allows_an_explicit_override_of_merged_defaults(
    tmp_path: Path,
) -> None:
    pytest.importorskip("yaml")
    from quport.config import load_config

    path = tmp_path / "config.yaml"
    path.write_text(
        "<<: {n_qpus: 2, inter_topology: ring}\nn_qpus: 3\n", encoding="utf-8"
    )

    assert load_config(path) == MultiQPUConfig(n_qpus=3, inter_topology="ring")


def test_load_yaml_requires_multiple_merge_sources_to_share_one_merge_key(
    tmp_path: Path,
) -> None:
    pytest.importorskip("yaml")
    from quport.config import load_config

    path = tmp_path / "config.yaml"
    path.write_text("<<: {n_qpus: 2}\n<<: {n_qpus: 3}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="repeats field '<<'"):
        load_config(path)

    path.write_text("<<: [{n_qpus: 2}, {n_qpus: 3}]\n", encoding="utf-8")
    assert load_config(path) == MultiQPUConfig(n_qpus=2)


def test_load_yaml_respects_priority_in_nested_alias_merges(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    from quport.config import load_config

    path = tmp_path / "config.yaml"
    path.write_text(
        "<<:\n"
        "  - &first\n"
        "    <<: {n_qpus: 2, inter_topology: ring}\n"
        "    n_qpus: 3\n"
        "  - {<<: *first, n_qpus: 4, comm_qubits_per_qpu: 2}\n",
        encoding="utf-8",
    )

    assert load_config(path) == MultiQPUConfig(
        n_qpus=3, inter_topology="ring", comm_qubits_per_qpu=2
    )


@pytest.mark.parametrize(
    "contents",
    [
        "<<: {n_qpus: 2, n_qpus: 3}\n",
        "<<: [{n_qpus: 1}, {n_qpus: 2, n_qpus: 3}]\nn_qpus: 4\n",
    ],
)
def test_load_yaml_rejects_duplicate_fields_inside_merge_defaults(
    tmp_path: Path, contents: str
) -> None:
    pytest.importorskip("yaml")
    from quport.config import load_config

    path = tmp_path / "config.yaml"
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match="repeats field 'n_qpus'"):
        load_config(path)


def test_yaml_config_round_trips_through_dump_and_load(tmp_path: Path) -> None:
    """The YAML branches of `dump_config`/`load_config` had no round-trip test.

    Only the JSON path was exercised, so a broken YAML writer would have shipped
    behind the optional extra.
    """
    pytest.importorskip("yaml")
    from quport.config import MultiQPUConfig, dump_config, load_config

    original = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=4,
        comm_qubits_per_qpu=2,
        intra_topology="grid2d",
        inter_topology="clos",
        optimization_level=2,
    )
    path = tmp_path / "cfg.yaml"

    dump_config(original, str(path))
    assert path.exists()

    # YAML is a superset of JSON, so round-tripping alone cannot tell a YAML
    # writer from a JSON one: assert the file is written in YAML block style.
    written = path.read_text(encoding="utf-8")
    assert "n_qpus: 3" in written
    assert not written.lstrip().startswith("{")

    assert load_config(str(path)) == original


@pytest.mark.parametrize(
    ("name", "text"),
    [("cfg.json", '{"n_qpus": 3}'), ("cfg.yaml", "n_qpus: 3\n")],
)
def test_load_config_reads_a_file_saved_with_a_byte_order_mark(
    tmp_path: Path, name: str, text: str
) -> None:
    """Editors on Windows prepend a BOM, and the JSON parser refuses one.

    PyYAML strips it already, so before this the same config was readable saved
    as YAML and unreadable saved as JSON. The CLI's ``--input-qasm`` has always
    tolerated a BOM; ``--config`` feeds every subcommand and now matches it.
    """
    from quport.config import load_config

    if name.endswith(".yaml"):
        pytest.importorskip("yaml")
    config = tmp_path / name
    config.write_text(text, encoding="utf-8-sig")
    assert config.read_bytes().startswith(b"\xef\xbb\xbf")

    assert load_config(str(config)).n_qpus == 3


@pytest.mark.parametrize("suffix", [".YAML", ".YML", ".Yaml"])
def test_yaml_is_parsed_as_yaml_whatever_the_suffix_case(
    tmp_path: Path, suffix: str
) -> None:
    """``config.YAML`` is an ordinary name on macOS and Windows.

    An uppercase YAML suffix used to fall through to the JSON parser, which
    reported a decode error against a file that was perfectly valid. A
    round-trip check cannot see this, because writing picked the same wrong
    format as reading; the file has to be written as YAML by hand.
    """
    pytest.importorskip("yaml")
    from quport.config import load_config

    path = tmp_path / f"cfg{suffix}"
    path.write_text("n_qpus: 5\n", encoding="utf-8")

    assert load_config(str(path)).n_qpus == 5


@pytest.mark.parametrize("suffix", [".YAML", ".YML", ".yaml", ".JSON", ".json"])
def test_config_round_trips_whatever_the_suffix_case(
    tmp_path: Path, suffix: str
) -> None:
    """Saving and loading must agree on the format for a given name."""
    if suffix.lower() in {".yaml", ".yml"}:
        pytest.importorskip("yaml")
    from quport.config import dump_config, load_config

    path = tmp_path / f"cfg{suffix}"
    cfg = MultiQPUConfig(n_qpus=5)

    dump_config(cfg, str(path))

    assert load_config(str(path)) == cfg


def test_dump_config_writes_numpy_and_int_subclass_values(tmp_path: Path) -> None:
    """A config the validators accept must save and load back in both formats."""
    from quport.config import dump_config, load_config

    class FancyInt(int):
        pass

    cfg = MultiQPUConfig(
        n_qpus=FancyInt(3),
        compute_qubits_per_qpu=2,
        optimization_level=np.arange(4)[2],
        async_overlap=np.float64(0.25),
    )
    expected = MultiQPUConfig(
        n_qpus=3, compute_qubits_per_qpu=2, optimization_level=2, async_overlap=0.25
    )
    suffixes = [".json"]
    try:
        import yaml  # noqa: F401

        suffixes.append(".yaml")
    except ImportError:  # pragma: no cover - yaml is a test extra
        pass
    for suffix in suffixes:
        path = tmp_path / f"cfg{suffix}"
        dump_config(cfg, str(path))
        assert load_config(str(path)) == expected


def test_a_failed_dump_leaves_the_existing_config_untouched(tmp_path: Path) -> None:
    from quport.config import dump_config, load_config

    path = tmp_path / "cfg.json"
    dump_config(MultiQPUConfig(), str(path))
    before = path.read_text(encoding="utf-8")

    unserializable = MultiQPUConfig(grid_rows=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        dump_config(unserializable, str(path))

    assert path.read_text(encoding="utf-8") == before
    assert load_config(str(path)) == MultiQPUConfig()


@pytest.mark.parametrize("suffix", [".json", ".yaml"])
def test_dump_config_preserves_string_enum_values(tmp_path: Path, suffix: str) -> None:
    from enum import Enum

    from quport.config import dump_config, load_config

    if suffix == ".yaml":
        pytest.importorskip("yaml")

    class Topology(str, Enum):
        RING = "ring"

    cfg = MultiQPUConfig(inter_topology=Topology.RING)  # type: ignore[arg-type]
    path = tmp_path / f"cfg{suffix}"
    dump_config(cfg, str(path))

    assert load_config(str(path)).inter_topology == "ring"


@pytest.mark.parametrize("suffix", [".json", ".YAML"])
def test_config_round_trips_path_objects_and_coercible_overlap(
    tmp_path: Path, suffix: str
) -> None:
    from quport.config import dump_config, load_config

    if suffix == ".YAML":
        pytest.importorskip("yaml")

    config = MultiQPUConfig(async_overlap=b"0.25")  # type: ignore[arg-type]
    path = tmp_path / f"config{suffix}"
    dump_config(config, path)
    assert load_config(path).async_overlap == config.async_overlap == 0.25


@pytest.mark.parametrize("artifact", ["config", "remote-ops"])
@pytest.mark.parametrize("suffix", ["separator", "dot"])
@pytest.mark.parametrize("pathlike", [False, True], ids=["string", "pathlike"])
def test_text_artifact_writers_refuse_directory_spelling(
    tmp_path: Path, artifact: str, suffix: str, pathlike: bool
) -> None:
    import os

    from quport.config import dump_config
    from quport.distributed import write_remote_ops_json

    target = tmp_path / "new" / "output.json"
    spelling = f"{target}{os.sep}{'.' if suffix == 'dot' else ''}"

    class LiteralPath:
        def __fspath__(self) -> str:
            return spelling

    def write(path: str | os.PathLike[str]) -> None:
        if artifact == "config":
            dump_config(MultiQPUConfig(), path)
        else:
            write_remote_ops_json([], path)

    path = LiteralPath() if pathlike else spelling
    with pytest.raises(IsADirectoryError):
        write(path)
    assert not target.parent.exists()

    write(target)
    assert target.is_file()
    target.write_bytes(b"previous output")
    with pytest.raises(IsADirectoryError):
        write(path)
    assert target.read_bytes() == b"previous output"


def test_config_keeps_previous_file_if_publication_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quport.config import dump_config, load_config

    path = tmp_path / "config.json"
    dump_config(MultiQPUConfig(n_qpus=2), path)

    def fail_replace(source: Path, target: Path) -> Path:
        assert source.parent.parent == tmp_path
        assert target == path
        raise PermissionError("config is busy")

    monkeypatch.setattr(Path, "replace", fail_replace)

    with pytest.raises(PermissionError, match="config is busy"):
        dump_config(MultiQPUConfig(n_qpus=3), path)

    assert load_config(path).n_qpus == 2
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "kind",
    [
        "new",
        "regular",
        "hardlink",
        "short-name",
        "short-name-interrupted",
        "short-name-new",
    ],
)
def test_dump_config_uses_a_short_stage_for_a_long_output_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    import os
    import shutil

    from quport.config import dump_config, load_config

    if not hasattr(os, "pathconf"):
        pytest.skip("filesystem path-length limits are unavailable")
    tmp_path = tmp_path.resolve()
    limit = os.pathconf(tmp_path, "PC_PATH_MAX")
    short_name = kind.startswith("short-name")
    name = "f.json" if short_name else "config-" + "x" * 180 + ".json"
    remaining = limit - 4 - len(os.fsencode(tmp_path)) - len(name) - 1
    if remaining < 2:
        pytest.skip("cannot construct a valid path near the filesystem limit")

    parent = tmp_path
    while remaining > 201:
        parent /= "p" * 200
        remaining -= 201
    if remaining > 1:
        parent /= "p" * (remaining - 1)
    parent.mkdir(parents=True)
    target = parent / name
    original = b"ordinary native write"
    target.write_bytes(original)
    observed = target.stat()
    peer = tmp_path / "peer.json"
    if kind in {"new", "short-name-new"}:
        target.unlink()
    elif kind == "hardlink":
        try:
            peer.hardlink_to(target)
        except OSError as exc:
            pytest.skip(f"this filesystem does not support hard links: {exc}")

    if kind == "short-name-interrupted":
        copy = shutil.copyfileobj
        failed = False

        def interrupt_output(source, output, length=0):
            nonlocal failed
            if not failed and os.path.samestat(observed, os.fstat(output.fileno())):
                failed = True
                output.write(source.read(5))
                raise OSError("write interrupted")
            copy(source, output, length)

        with monkeypatch.context() as patches:
            patches.setattr(shutil, "copyfileobj", interrupt_output)
            with pytest.raises(OSError, match="write interrupted"):
                dump_config(MultiQPUConfig(n_qpus=2), target)
        assert failed and target.read_bytes() == original

    dump_config(MultiQPUConfig(n_qpus=2), target)

    assert load_config(target).n_qpus == 2
    assert list(parent.iterdir()) == [target]
    if kind == "hardlink":
        assert target.samefile(peer)
    if short_name and kind != "short-name-new":
        assert os.path.samestat(observed, target.stat())
    assert not list(tmp_path.rglob(".quport-file-*"))


@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
def test_dump_config_updates_an_explicit_link_target(
    tmp_path: Path, link_kind: str
) -> None:
    import os

    from quport.config import dump_config, load_config

    config = tmp_path / "config.json"
    alias = tmp_path / "alias.json"
    dump_config(MultiQPUConfig(n_qpus=2), config)
    try:
        if link_kind == "symlink":
            alias.symlink_to(config)
        else:
            os.link(config, alias)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support {link_kind}: {exc}")

    dump_config(MultiQPUConfig(n_qpus=3), alias)

    assert alias.samefile(config)
    assert load_config(config).n_qpus == 3


@pytest.mark.parametrize("mode", ["rb", "wb"], ids=["backup-read", "write-access"])
def test_dump_config_closes_its_descriptor_if_stream_setup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    import errno
    import os

    from quport.config import dump_config, load_config

    target = tmp_path / "config.json"
    dump_config(MultiQPUConfig(n_qpus=2), target)
    original = target.read_bytes()
    if mode == "rb":
        output = tmp_path / "alias.json"
        try:
            output.hardlink_to(target)
        except OSError as exc:
            pytest.skip(f"this filesystem does not support hard links: {exc}")
    else:
        output = target
    observed = target.stat()
    fdopen = os.fdopen
    captured = []

    def fail_stream_setup(descriptor, requested_mode="r", *args, **kwargs):
        if requested_mode == mode and os.path.samestat(observed, os.fstat(descriptor)):
            captured.append(descriptor)
            raise OSError("stream setup failed")
        return fdopen(descriptor, requested_mode, *args, **kwargs)

    with monkeypatch.context() as patches:
        patches.setattr(os, "fdopen", fail_stream_setup)
        with pytest.raises(OSError, match="stream setup failed"):
            dump_config(MultiQPUConfig(n_qpus=3), output)

    (descriptor,) = captured
    try:
        still_open = os.fstat(descriptor)
    except OSError as exc:
        assert exc.errno == errno.EBADF
    else:
        if os.path.samestat(observed, still_open):
            os.close(descriptor)
        pytest.fail("stream setup left its file descriptor open")

    assert target.read_bytes() == original
    dump_config(MultiQPUConfig(n_qpus=3), output)
    assert load_config(target).n_qpus == 3


def test_dump_config_keeps_backup_when_linked_recovery_is_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import shutil

    from quport.config import dump_config, load_config

    target = tmp_path / "config.json"
    alias = tmp_path / "current.json"
    dump_config(MultiQPUConfig(n_qpus=2), target)
    try:
        alias.hardlink_to(target)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support hard links: {exc}")
    original = target.read_bytes()
    destination = target.stat()
    copy = shutil.copyfileobj
    writes = 0

    def interrupt_both_writes(source, output, length=0):
        nonlocal writes
        if not os.path.samestat(destination, os.fstat(output.fileno())):
            copy(source, output, length)
            return
        writes += 1
        output.write(source.read(5))
        if writes == 1:
            raise OSError("config write failed")
        raise KeyboardInterrupt("config recovery interrupted")

    with monkeypatch.context() as patches:
        patches.setattr(shutil, "copyfileobj", interrupt_both_writes)
        with pytest.raises(KeyboardInterrupt, match="config recovery interrupted"):
            dump_config(MultiQPUConfig(n_qpus=3), alias)

    assert writes == 2
    assert alias.samefile(target)
    assert target.read_bytes() == original[:5]
    (backup,) = tmp_path.glob(".quport-rollback-*/current.json")
    assert backup.read_bytes() == original

    dump_config(MultiQPUConfig(n_qpus=3), alias)
    assert alias.samefile(target)
    assert load_config(target).n_qpus == 3
    assert backup.read_bytes() == original


@pytest.mark.parametrize("interrupted", [False, True], ids=["published", "restored"])
@pytest.mark.parametrize("cleanup_denied", [False, True], ids=["absent", "denied"])
def test_dump_config_reports_publication_and_backup_cleanup_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interrupted: bool,
    cleanup_denied: bool,
) -> None:
    import errno
    import os
    import shutil

    from quport.config import dump_config, load_config

    target = tmp_path / "config.json"
    alias = tmp_path / "current.json"
    dump_config(MultiQPUConfig(n_qpus=2), target)
    try:
        alias.hardlink_to(target)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support hard links: {exc}")
    original = target.read_bytes()
    observed = target.stat()
    cleanup_directories = []
    cleanup_error = PermissionError(errno.EACCES, "backup cleanup denied")
    write_error = OSError(errno.EIO, "config write interrupted")
    remove_tree = shutil.rmtree
    copy = shutil.copyfileobj
    failed = False

    def change_backup_cleanup(path, *args, **kwargs):
        if Path(path).name.startswith(".quport-rollback-"):
            cleanup_directories.append(Path(path))
            if cleanup_denied:
                raise cleanup_error
            remove_tree(path)
        return remove_tree(path, *args, **kwargs)

    def fail_first_output_copy(source, output, length=0):
        nonlocal failed
        if not failed and os.path.samestat(observed, os.fstat(output.fileno())):
            failed = True
            output.write(source.read(5))
            raise write_error
        return copy(source, output, length)

    monkeypatch.setattr(shutil, "rmtree", change_backup_cleanup)
    if interrupted:
        monkeypatch.setattr(shutil, "copyfileobj", fail_first_output_copy)
    expected = write_error if interrupted else cleanup_error if cleanup_denied else None
    if expected is None:
        dump_config(MultiQPUConfig(n_qpus=3), alias)
    else:
        with pytest.raises(OSError) as caught:
            dump_config(MultiQPUConfig(n_qpus=3), alias)
        assert caught.value is expected

    if interrupted:
        assert failed and target.read_bytes() == original
    else:
        assert load_config(target).n_qpus == 3

    assert alias.samefile(target)
    (backup_directory,) = cleanup_directories
    if cleanup_denied:
        assert (backup_directory / alias.name).read_bytes() == original
        if interrupted:
            (note,) = write_error.__notes__
            assert str(backup_directory) in note and "backup cleanup denied" in note
    else:
        assert set(tmp_path.iterdir()) == {alias, target}


@pytest.mark.parametrize("copy_denied", [False, True], ids=["restored", "retained"])
def test_paired_output_recovers_a_backup_from_another_filesystem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, copy_denied: bool
) -> None:
    import errno
    import shutil
    import tempfile
    from contextlib import ExitStack

    from quport._artifacts import stage_output_with_rollback

    tmp_path = tmp_path.resolve()
    target = tmp_path / "config.json"
    original = b"previous output"
    target.write_bytes(original)
    backup_area = tmp_path / "system-temp"
    backup_area.mkdir()
    failure = OSError("companion publication failed")
    mkdtemp = tempfile.mkdtemp
    replace = Path.replace
    copy = shutil.copy2
    external_backups = []

    def allocate_backup(*args, **kwargs):
        if kwargs.get("prefix") == ".quport-rollback-":
            raise PermissionError("adjacent backup temporarily unavailable")
        if kwargs.get("prefix") == "quport-rollback-":
            kwargs["dir"] = backup_area
        return mkdtemp(*args, **kwargs)

    def rename_on_one_filesystem(source, destination):
        if source.parent.parent == backup_area and destination == target:
            external_backups.append(source)
            raise OSError(errno.EXDEV, "cannot rename across filesystems")
        return replace(source, destination)

    def copy_backup(source, destination, **kwargs):
        if copy_denied and source.parent.parent == backup_area:
            raise PermissionError("backup copy denied")
        return copy(source, destination, **kwargs)

    monkeypatch.setattr(tempfile, "mkdtemp", allocate_backup)
    monkeypatch.setattr(Path, "replace", rename_on_one_filesystem)
    monkeypatch.setattr(shutil, "copy2", copy_backup)
    with pytest.raises(OSError) as caught:
        with ExitStack() as recovery:
            with stage_output_with_rollback(target, recovery, lambda: False) as staged:
                staged.write_bytes(b"new output")
            assert target.read_bytes() == b"new output"
            raise failure

    (backup,) = external_backups
    if copy_denied:
        assert "backup copy denied" in str(caught.value)
        assert str(backup) in str(caught.value)
        assert backup.read_bytes() == original
        assert target.read_bytes() == b"new output"
    else:
        assert caught.value is failure
        assert target.read_bytes() == original
        assert not list(backup_area.iterdir())
    assert set(tmp_path.iterdir()) == {backup_area, target}


def test_dump_config_accepts_the_windows_null_device_path() -> None:
    import os

    from quport.config import dump_config

    if os.name != "nt":
        pytest.skip("requires Windows device paths")

    dump_config(MultiQPUConfig(), Path(r"\\.\NUL"))


@pytest.mark.parametrize("interrupted", [False, True])
def test_dump_config_can_publish_to_an_unnamed_file_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupted: bool
) -> None:
    import json
    import os
    import shutil
    from tempfile import TemporaryFile

    from quport.config import dump_config

    with TemporaryFile(dir=tmp_path) as stream:
        alias = Path("/dev/fd") / str(stream.fileno())
        if not alias.is_symlink() or not alias.is_file():
            pytest.skip("this system does not expose unnamed files via fd symlinks")
        stream.write(b"previous output")
        stream.flush()
        before = os.fstat(stream.fileno())
        copy = shutil.copyfileobj
        failed = False

        def interrupt_write(source, output, length=0):
            nonlocal failed
            if not failed and os.path.samestat(before, os.fstat(output.fileno())):
                failed = True
                output.write(source.read(5))
                raise OSError("descriptor write interrupted")
            copy(source, output, length)

        if interrupted:
            monkeypatch.setattr(shutil, "copyfileobj", interrupt_write)
            with pytest.raises(OSError, match="descriptor write interrupted"):
                dump_config(MultiQPUConfig(n_qpus=2), alias)
        else:
            dump_config(MultiQPUConfig(n_qpus=2), alias)

        stream.seek(0)
        if interrupted:
            assert failed
            assert stream.read() == b"previous output"
        else:
            assert json.load(stream)["n_qpus"] == 2
        assert os.path.samestat(before, alias.stat())
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("reuse", [False, True], ids=["closed", "reused"])
def test_text_output_checks_a_descriptor_alias_before_publishing(
    tmp_path: Path, reuse: bool
) -> None:
    import os
    from tempfile import TemporaryFile

    from quport._artifacts import open_text_output

    with TemporaryFile(dir=tmp_path) as original, TemporaryFile(dir=tmp_path) as other:
        for stream, content in ((original, b"original"), (other, b"unrelated")):
            stream.write(content)
            stream.flush()
        descriptor = os.dup(original.fileno())
        is_open = True
        try:
            alias = Path("/dev/fd") / str(descriptor)
            if not alias.is_symlink() or not alias.is_file():
                pytest.skip("this system does not expose unnamed files via fd symlinks")
            with pytest.raises(OSError, match="output file changed"):
                with open_text_output(alias) as output:
                    output.write("staged output")
                    if reuse:
                        os.dup2(other.fileno(), descriptor)
                    else:
                        os.close(descriptor)
                        is_open = False
        finally:
            if is_open:
                os.close(descriptor)

        original.seek(0)
        other.seek(0)
        assert original.read() == b"original"
        assert other.read() == b"unrelated"


@pytest.mark.parametrize(
    "call",
    [
        lambda np: MultiQPUConfig(async_overlap=np.True_),
        lambda np: __import__(
            "quport.config", fromlist=["validate_epr_success_prob"]
        ).validate_epr_success_prob(np.True_),
        lambda np: __import__(
            "quport.network", fromlist=["compute_traffic_matrix"]
        ).compute_traffic_matrix({(0, 1): np.True_}, [0, 1], 2),
        lambda np: __import__(
            "quport.network", fromlist=["congestion_metrics"]
        ).congestion_metrics({(0, 1): np.True_}),
        lambda np: __import__(
            "quport.partition", fromlist=["balanced_greedy_partition"]
        ).balanced_greedy_partition(2, {(0, 1): np.True_}, 2, 1),
    ],
    ids=["async_overlap", "epr_success_prob", "traffic", "link-loads", "weights"],
)
def test_numpy_booleans_are_rejected_like_python_booleans(call: Any) -> None:
    """``type(x) is bool`` misses ``numpy.bool_``, which ``float()`` accepts."""
    with pytest.raises(ValueError, match="boolean"):
        call(np)


@pytest.mark.parametrize("suffix", [".json", ".yaml"])
def test_dump_config_writes_decimal_values_as_numbers(tmp_path, suffix: str) -> None:
    """Validators read a Decimal through float(); the encoders refused it."""
    from decimal import Decimal

    from quport.config import dump_config, load_config

    if suffix == ".yaml":
        pytest.importorskip("yaml")
    cfg = MultiQPUConfig(
        async_overlap=Decimal("0.5"),  # type: ignore[arg-type]
        switch_reconfig_delay=Decimal("2.5"),  # type: ignore[arg-type]
    )
    path = tmp_path / f"cfg{suffix}"
    dump_config(cfg, str(path))

    loaded = load_config(str(path))
    assert loaded.async_overlap == 0.5
    assert loaded.switch_reconfig_delay == 2.5


@pytest.mark.parametrize("suffix", [".json", ".yaml"])
@pytest.mark.parametrize("delay", [b"2.5", memoryview(b"2.5")])
def test_dump_config_round_trips_a_coercible_switch_delay(
    tmp_path: Path, suffix: str, delay: bytes | memoryview
) -> None:
    from quport.config import dump_config, load_config
    from quport.schedule import validate_network_limits

    if suffix == ".yaml":
        pytest.importorskip("yaml")

    config = MultiQPUConfig(switch_reconfig_delay=delay)  # type: ignore[arg-type]
    path = tmp_path / f"config{suffix}"
    validate_network_limits(config)
    dump_config(config, path)
    reloaded = load_config(path)

    validate_network_limits(reloaded)
    assert reloaded.switch_reconfig_delay == 2.5


@pytest.mark.parametrize("suffix", [".json", ".yaml"])
@pytest.mark.parametrize("value", [np.array(2**53 + 1), Decimal(2**53 + 1)])
def test_dump_config_round_trips_a_large_integer_switch_delay(
    tmp_path: Path, suffix: str, value: object
) -> None:
    from quport.config import dump_config, load_config

    if suffix == ".yaml":
        pytest.importorskip("yaml")
    cfg = MultiQPUConfig(switch_reconfig_delay=cast(Any, value))
    path = tmp_path / f"config{suffix}"
    dump_config(cfg, path)

    assert load_config(path).switch_reconfig_delay == 2**53 + 1


@pytest.mark.parametrize("suffix", [".json", ".yaml"])
def test_dump_config_preserves_the_exact_value_of_a_wide_float_switch_delay(
    tmp_path: Path, suffix: str
) -> None:
    from math import inf, nextafter

    from qiskit import QuantumCircuit

    from quport.architecture import MultiQPUArchitecture
    from quport.config import LatencyModel, dump_config, load_config
    from quport.schedule import estimate_topology_schedule_plan

    if suffix == ".yaml":
        pytest.importorskip("yaml")
    delay = float(2**70)
    config = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        switch_reconfig_delay=delay,
    )
    path = tmp_path / f"config{suffix}"
    dump_config(config, path)
    reloaded = load_config(path)
    assert reloaded.switch_reconfig_delay == delay

    circuit = QuantumCircuit(4)
    circuit.cx(0, 2)
    # The generation time puts the total just above the rounding midpoint.
    model = LatencyModel(epr_gen=2**17 + 1, classical_rtt=0, remote_gate_overhead=0)
    for settings in (config, reloaded):
        plan = estimate_topology_schedule_plan(
            circuit, MultiQPUArchitecture(settings), model
        )
        assert plan.summary.makespan == nextafter(delay, inf)


@pytest.mark.parametrize("suffix", [".json", ".yaml"])
@pytest.mark.parametrize("literal", ["9007199254740993.0", "9.007199254740993e+15"])
def test_load_config_keeps_a_whole_number_switch_delay_in_decimal_notation(
    tmp_path: Path, suffix: str, literal: str
) -> None:
    from quport.config import load_config

    path = tmp_path / f"config{suffix}"
    if suffix == ".yaml":
        pytest.importorskip("yaml")
        source = (
            "<<: {switch_reconfig_delay: 9007199254740997.0}\n"
            f"switch_reconfig_delay: {literal}\n"
        )
    else:
        source = f'{{"switch_reconfig_delay": {literal}}}'
    path.write_text(source, encoding="utf-8")

    assert load_config(path).switch_reconfig_delay == 2**53 + 1


@pytest.mark.parametrize("suffix", [".json", ".yaml"])
@pytest.mark.parametrize(
    "literal", ["-1.0e-400", "-1.0e-99999999999999999999999999999"]
)
def test_negative_switch_delay_remains_invalid_after_rounding_and_saving(
    tmp_path: Path, suffix: str, literal: str
) -> None:
    from dataclasses import replace

    from quport.config import dump_config, load_config
    from quport.schedule import validate_network_limits

    path = tmp_path / f"config{suffix}"
    if suffix == ".yaml":
        pytest.importorskip("yaml")
        source = f"switch_reconfig_delay: {literal}\n"
    else:
        source = f'{{"switch_reconfig_delay": {literal}}}'
    path.write_text(source, encoding="utf-8")
    config = load_config(path)

    with pytest.raises(ValueError, match="switch_reconfig_delay must be non-negative"):
        validate_network_limits(config)

    ignored = replace(config, inter_topology="ring")
    validate_network_limits(ignored)
    dump_config(ignored, path)
    with pytest.raises(ValueError, match="switch_reconfig_delay must be non-negative"):
        validate_network_limits(replace(load_config(path), inter_topology="switch"))

    path.write_text(source.replace(literal, "-0.0"), encoding="utf-8")
    validate_network_limits(load_config(path))


@pytest.mark.parametrize("suffix", [".json", ".yaml"])
@pytest.mark.parametrize("delay", [Decimal("-1e-400"), Fraction(-1, 10**400)])
def test_saving_a_direct_config_keeps_its_unused_negative_switch_delay(
    tmp_path: Path, suffix: str, delay: Decimal | Fraction
) -> None:
    from dataclasses import replace

    from quport.config import dump_config, load_config
    from quport.schedule import validate_network_limits

    if suffix == ".yaml":
        pytest.importorskip("yaml")
    path = tmp_path / f"config{suffix}"
    config = MultiQPUConfig(
        inter_topology="ring", switch_reconfig_delay=cast(Any, delay)
    )
    validate_network_limits(config)
    dump_config(config, path)
    reloaded = load_config(path)
    validate_network_limits(reloaded)
    with pytest.raises(ValueError, match="switch_reconfig_delay must be non-negative"):
        validate_network_limits(replace(reloaded, inter_topology="switch"))


@pytest.mark.parametrize("suffix", [".json", ".yaml"])
@pytest.mark.parametrize("unit", ["ns", "s"])
def test_saving_an_unused_switch_delay_preserves_its_units(
    tmp_path: Path, suffix: str, unit: str
) -> None:
    from dataclasses import replace

    from quport.config import dump_config, load_config
    from quport.schedule import validate_network_limits

    if suffix == ".yaml":
        pytest.importorskip("yaml")
    path = tmp_path / f"config{suffix}"
    delay = np.timedelta64(3, unit)
    config = MultiQPUConfig(
        inter_topology="ring", switch_reconfig_delay=cast(Any, delay)
    )
    validate_network_limits(config)
    dump_config(config, path)

    reloaded = load_config(path)
    assert reloaded.switch_reconfig_delay == str(delay)
    validate_network_limits(reloaded)
    with pytest.raises(ValueError, match="switch_reconfig_delay must be numeric"):
        validate_network_limits(replace(reloaded, inter_topology="switch"))


def test_transpiler_method_names_are_stored_stripped() -> None:
    """Basis gate names were stripped but plugin names were not, so Qiskit later
    refused 'sabre ' -- after partitioning."""
    cfg = MultiQPUConfig(layout_method=" dense", routing_method="sabre ")

    assert (cfg.layout_method, cfg.routing_method) == ("dense", "sabre")


def test_dump_config_refuses_a_value_json_cannot_hold(tmp_path: Path) -> None:
    """A ring ignores switch_reconfig_delay, so an infinite one passes
    validation, and the dump wrote it as Infinity, which strict JSON parsers
    refuse. YAML has an infinity and writes it."""
    import math

    from quport.config import MultiQPUConfig, dump_config, load_config

    cfg = MultiQPUConfig(inter_topology="ring", switch_reconfig_delay=math.inf)
    target = tmp_path / "cfg.json"
    target.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="switch_reconfig_delay is inf"):
        dump_config(cfg, str(target))
    assert target.read_text(encoding="utf-8") == "{}"

    pytest.importorskip("yaml")
    dump_config(cfg, str(tmp_path / "cfg.yaml"))
    assert math.isinf(load_config(str(tmp_path / "cfg.yaml")).switch_reconfig_delay)
