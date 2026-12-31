# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, fields
from decimal import Decimal
from fractions import Fraction
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Literal

from quport._artifacts import open_text_output
from quport._validation import (
    _coerce_binary_weight,
    _coerce_unitless_float,
    _is_integral_index,
    _is_negative_number,
    _ordered_scalar,
    _precise_unit_endpoint,
    _sum_finite_floats,
    _unwrapped_numeric_scalar,
    _validate_nonnegative_number,
    validate_finite_result,
    validate_nonnegative_finite_float,
    validate_nonnegative_integral,
)


def optional_module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def _load_yaml_module() -> Any:
    if not optional_module_available("yaml"):
        raise RuntimeError(
            "PyYAML not installed. Install with: pip install quport[yaml]"
        )
    return importlib.import_module("yaml")


IntraTopology = Literal["clique", "line", "ring", "grid2d"]
InterTopology = Literal["switch", "mesh", "ring", "degree_d", "clos", "fat_tree"]


def _validate_nonempty_string(value: object, *, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    out = value.strip()
    if not out:
        raise ValueError(f"{label} must be a non-empty string")
    return out


def _validate_unit_interval(value: object, *, label: str, allow_zero: bool) -> float:
    """Keep rounding from moving an out-of-range input onto an endpoint."""
    number = validate_nonnegative_finite_float(value, label=label)
    exceeds_upper_bound = _precise_unit_endpoint(value, number) > 1

    if allow_zero:
        if exceeds_upper_bound:
            raise ValueError(f"{label} must be in [0, 1]")
    elif number == 0.0 or exceeds_upper_bound:
        raise ValueError(f"{label} must be within (0, 1]")
    return number


def validate_epr_success_prob(
    value: object, *, label: str = "epr_success_prob"
) -> float:
    """Return a heralded-entanglement success probability in ``(0, 1]``.

    Zero is rejected rather than clamped: a link that never succeeds needs an
    unbounded number of attempts, which is a modelling error rather than a
    schedule with an infinite makespan.
    """
    return _validate_unit_interval(value, label=label, allow_zero=False)


def _sum_latency_terms(*terms: float, label: str) -> float:
    """Add nonnegative costs without rounding away smaller terms."""
    try:
        total = _sum_finite_floats(terms)
    except OverflowError:
        raise ValueError(f"{label} must be finite") from None
    return validate_finite_result(total, label=label)


def _round_latency(value: Fraction, *, label: str) -> float:
    """Round a latency formula after its exact arithmetic is complete."""
    try:
        return float(value)
    except OverflowError:
        raise ValueError(f"{label} must be finite") from None


def _validate_latency_coefficient(value: object, *, label: str) -> int | float:
    """Keep integral latency coefficients exact after validating float range."""
    return _validate_nonnegative_number(
        value, label=label, coerce=_coerce_binary_weight
    )


def _normalize_basis_gates(value: object) -> tuple[str, ...]:
    """Validate and normalize transpiler basis gate names.

    Config files deserialize tuples as lists, so the public configuration accepts
    any non-string sequence but stores an immutable tuple internally.
    """
    if isinstance(value, str | bytes | bytearray) or not isinstance(value, Sequence):
        raise ValueError("basis_gates must be a sequence of gate names")
    normalized = tuple(
        _validate_nonempty_string(gate, label="basis_gates entries") for gate in value
    )
    if not normalized:
        raise ValueError("basis_gates must contain at least one gate name")
    return normalized


#: The configuration fields that hold an integer (or ``None`` for the grid).
_INTEGER_FIELDS = (
    "n_qpus",
    "compute_qubits_per_qpu",
    "comm_qubits_per_qpu",
    "inter_degree",
    "link_capacity",
    "switch_parallel_links",
    "grid_rows",
    "grid_cols",
    "optimization_level",
)


@dataclass(frozen=True)
class MultiQPUConfig:
    """Configuration for the multi-QPU architecture and mapping pipeline."""

    n_qpus: int = 10
    compute_qubits_per_qpu: int = 8
    comm_qubits_per_qpu: int = 1

    intra_topology: IntraTopology = "clique"
    inter_topology: InterTopology = "switch"

    # Used only when inter_topology == "degree_d"
    inter_degree: int = 2
    # Network resource limits (used by topology-aware schedulers)
    link_capacity: int = 1  # max simultaneous remote ops per inter-QPU *link* per round
    switch_parallel_links: int = (
        1_000_000  # for inter_topology="switch"/"mesh": max distinct pairs per round
    )
    switch_reconfig_delay: float = (
        0.0  # additional delay per communication round (models optical switch reconfig)
    )

    # Classical-latency hiding (asynchronous telegate/teledata models)
    async_classical: bool = True
    async_overlap: float = 0.5  # fraction of classical_rtt that can be hidden (0..1)

    # Grid dimensions when intra_topology == "grid2d"
    grid_rows: int | None = None
    grid_cols: int | None = None

    # Transpiler settings
    basis_gates: Sequence[str] = ("rz", "sx", "x", "cx")
    optimization_level: int = 3
    layout_method: str = "sabre"
    routing_method: str = "sabre"

    def __post_init__(self) -> None:
        # Integer fields are checked where they are read, by validators and
        # partitioners that require a plain ``int``. Store any other integral
        # value -- a NumPy integer, an ``int`` subclass -- as one, so a config
        # every validator accepts is accepted everywhere, as it is after a
        # round trip through a file. Booleans are left for those checks to
        # refuse.
        for name in _INTEGER_FIELDS:
            value = getattr(self, name)
            if (
                isinstance(value, Integral)
                and not isinstance(value, bool)
                and type(value) is not int
            ):
                if not _is_integral_index(value):
                    raise ValueError(f"{name} must be an integer")
                object.__setattr__(self, name, int(value))
        if not isinstance(self.async_classical, bool):
            raise ValueError("async_classical must be a boolean")
        async_overlap = _validate_unit_interval(
            self.async_overlap, label="async_overlap", allow_zero=True
        )
        object.__setattr__(self, "async_overlap", async_overlap)

        object.__setattr__(
            self, "basis_gates", _normalize_basis_gates(self.basis_gates)
        )

        optimization_level = validate_nonnegative_integral(
            self.optimization_level, label="optimization_level"
        )
        if optimization_level > 3:
            raise ValueError("optimization_level must be between 0 and 3")

        # Stored stripped, as basis gate names are: Qiskit looks plugins up by
        # exact name, so a stray space would only fail once transpile runs.
        object.__setattr__(
            self,
            "layout_method",
            _validate_nonempty_string(self.layout_method, label="layout_method"),
        )
        object.__setattr__(
            self,
            "routing_method",
            _validate_nonempty_string(self.routing_method, label="routing_method"),
        )

    def total_physical_qubits(self) -> int:
        return self.n_qpus * (self.compute_qubits_per_qpu + self.comm_qubits_per_qpu)

    def capacity_per_qpu(self) -> int:
        return self.compute_qubits_per_qpu + self.comm_qubits_per_qpu


@dataclass(frozen=True)
class LatencyModel:
    """A simple, extensible latency/cost model for multi-QPU execution.

    This is *not* a hardware-accurate model; it's a research knob to compare mappings.

    Parameters represent average times (arbitrary units). You can interpret them as:
    - nanoseconds for superconducting devices
    - microseconds for ion traps
    - normalized cost units

    Notes:
    - `remote_2q` is a proxy for distributed operations that require entanglement generation,
      teleportation, or remote-gate protocols.
    - `swap` is the transpiler-inserted SWAP count (local routing overhead).
    """

    oneq: float = 1.0
    twoq: float = 10.0
    swap: float = 30.0

    # Entanglement / networking overheads
    epr_gen: float = 200.0
    classical_rtt: float = 20.0
    remote_gate_overhead: float = 50.0

    # Heralded entanglement success probability per attempt, in (0, 1].
    #
    # Physical entanglement generation is probabilistic and heralded, so the
    # number of attempts needed for one usable EPR pair is geometric with mean
    # ``1 / epr_success_prob``. The entanglement-aware scheduler multiplies
    # ``epr_gen`` by that factor; the default of 1.0 models a deterministic link
    # and leaves every pre-existing estimator's numbers unchanged.
    epr_success_prob: float = 1.0

    def expected_epr_time(self, hops: int = 1) -> float:
        """Expected time to distribute one EPR pair across ``hops`` links.

        Entanglement swapping along a path needs every hop to succeed, so the
        elementary generation cost is charged per hop and scaled by the expected
        attempt count ``1 / epr_success_prob``.
        """
        count = validate_nonnegative_integral(hops, label="hops")
        epr_gen = _validate_latency_coefficient(self.epr_gen, label="epr_gen")
        success = validate_epr_success_prob(self.epr_success_prob)
        if success == 1.0 and count <= 2**53 and type(epr_gen) is float:
            return validate_finite_result(count * epr_gen, label="expected EPR time")
        # Keep the integer count and hop product exact until the final
        # expectation is rounded.
        return _round_latency(
            count * Fraction(epr_gen) / Fraction(success), label="expected EPR time"
        )

    def estimate_latency(
        self, n_1q: int, n_2q: int, swaps: int, remote_2q: int, depth: int | None = None
    ) -> float:
        total, _, _, _ = self._latency_breakdown(
            n_1q,
            n_2q,
            swaps,
            remote_2q,
            0 if depth is None else depth,
            total_label="estimated latency",
        )
        return total

    def _latency_breakdown(
        self,
        n_1q: int,
        n_2q: int,
        swaps: int,
        remote_2q: int,
        depth: int,
        *,
        total_label: str,
    ) -> tuple[float, float, float, float]:
        """Compute the total and its components before rounding each result."""
        n_1q, n_2q, swaps, remote_2q, depth = (
            validate_nonnegative_integral(value, label=label)
            for value, label in (
                (n_1q, "n_1q"),
                (n_2q, "n_2q"),
                (swaps, "swaps"),
                (remote_2q, "remote_2q"),
                (depth, "depth"),
            )
        )

        oneq = _validate_latency_coefficient(self.oneq, label="oneq")
        twoq = Fraction(_validate_latency_coefficient(self.twoq, label="twoq"))
        swap = _validate_latency_coefficient(self.swap, label="swap")
        epr_gen = _validate_latency_coefficient(self.epr_gen, label="epr_gen")
        classical_rtt = _validate_latency_coefficient(
            self.classical_rtt, label="classical_rtt"
        )
        remote_gate_overhead = _validate_latency_coefficient(
            self.remote_gate_overhead, label="remote_gate_overhead"
        )

        local = n_1q * Fraction(oneq) + n_2q * twoq + swaps * Fraction(swap)
        remote = remote_2q * (
            Fraction(epr_gen) + Fraction(classical_rtt) + Fraction(remote_gate_overhead)
        )
        depth_penalty = depth * twoq / 10
        rounded_local = _round_latency(local, label="local cost")
        rounded_remote = _round_latency(remote, label="remote cost")
        rounded_depth = _round_latency(depth_penalty, label="depth penalty")
        return (
            _round_latency(local + remote + depth_penalty, label=total_label),
            rounded_local,
            rounded_remote,
            rounded_depth,
        )


def _validate_config_data(data: Any, path: str) -> dict[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError(f"Config file {path!r} must contain a mapping/object")

    out: dict[str, Any] = {}
    for key, value in data.items():
        if not isinstance(key, str):
            raise ValueError(f"Config file {path!r} contains a non-string key: {key!r}")
        out[key] = value

    valid_fields = {field.name for field in fields(MultiQPUConfig)}
    unknown = sorted(set(out) - valid_fields)
    if unknown:
        unknown_list = ", ".join(unknown)
        raise ValueError(
            f"Config file {path!r} contains unknown field(s): {unknown_list}"
        )

    return out


def _is_yaml_path(path: str | os.PathLike[str]) -> bool:
    """Return whether ``path`` names a YAML file rather than a JSON one.

    The suffix is matched without regard to case: ``config.YAML`` is an ordinary
    filename on the case-insensitive filesystems of macOS and Windows, and
    sniffing it as JSON would report a decode error about a file that is valid.
    Loading and saving share this so a round trip cannot pick two formats.
    """
    return os.fspath(path).lower().endswith((".yaml", ".yml"))


def _reject_duplicate_fields(keys: Iterable[str], path: str) -> None:
    seen: set[str] = set()
    for key in keys:
        if key in seen:
            raise ValueError(f"Config file {path!r} repeats field {key!r}")
        seen.add(key)


def _resolve_yaml_config_fields(yaml: Any, root: Any, path: str) -> None:
    """Validate and resolve YAML merge precedence before constructing values."""
    if not isinstance(root, yaml.MappingNode):
        return
    string_tag = "tag:yaml.org,2002:str"
    merge_tag = "tag:yaml.org,2002:merge"
    pending = [root]
    checked: set[int] = set()
    fields_by_priority: list[tuple[Any, Any]] = []
    while pending:
        node = pending.pop()
        if not isinstance(node, yaml.MappingNode):
            raise ValueError(
                f"Config file {path!r} has a YAML merge source that is not a mapping"
            )
        if id(node) in checked:
            continue
        checked.add(id(node))
        _reject_duplicate_fields(
            (
                "<<" if key.tag == merge_tag else key.value
                for key, _ in node.value
                if key.tag in (string_tag, merge_tag)
            ),
            path,
        )
        for key, source in node.value:
            if key.tag == merge_tag:
                if isinstance(source, yaml.SequenceNode):
                    pending.extend(reversed(source.value))
                else:
                    pending.append(source)
            elif key.tag == string_tag:
                if key.value in (
                    "async_overlap",
                    "switch_reconfig_delay",
                ) and isinstance(source, yaml.ScalarNode):
                    decimal = _yaml_original_number(source.tag, source.value)
                    if decimal != source.value:
                        # Preserve the scalar backing any aliases on other fields.
                        source = copy(source)
                        source.value = decimal
                fields_by_priority.append((key, source))
            else:
                raise ValueError(
                    f"Config file {path!r} contains a non-string key: {key.value!r}"
                )
    # A mapping's explicit fields win over its defaults. Within a sequence
    # of defaults, earlier mappings win. PyYAML versions differ on the latter.
    root.value = list(reversed(fields_by_priority))


def _yaml_original_number(tag: str, value: str) -> str:
    """Spell a YAML base-60 float as an equivalent exact decimal."""
    if tag != "tag:yaml.org,2002:float" or ":" not in value:
        return value
    text = value.replace("_", "")
    sign = "-" if text.startswith("-") else ""
    *parts, final = text.lstrip("+-").split(":")
    seconds, point, fraction = final.partition(".")
    digits = (*parts, seconds)
    if any(not part.isdecimal() for part in digits) or (
        fraction and not fraction.isdecimal()
    ):
        return value
    try:
        total = 0
        for part in digits:
            total = 60 * total + int(part)
    except ValueError:
        return value
    return f"{sign}{total}{point}{fraction}"


def load_config(path: str | os.PathLike[str]) -> MultiQPUConfig:
    """Load MultiQPUConfig from JSON or YAML.

    Config fields must be unique within each mapping. A YAML merge may
    supply defaults that a higher priority mapping or an explicit field overrides.

    Files are decoded as ``utf-8-sig`` so a leading byte-order mark is dropped
    rather than parsed. Editors on Windows write one by default, and the JSON
    parser rejects it outright; PyYAML already strips it, so reading both this
    way keeps a config usable in whichever format it was saved.
    """
    filename = os.fspath(path)
    yaml = _load_yaml_module() if _is_yaml_path(filename) else None

    def json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        _reject_duplicate_fields((key for key, _ in pairs), filename)
        return dict(pairs)

    def json_float(token: str) -> float:
        number = float(token)
        if not math.isfinite(number):
            raise ValueError(
                f"Config file {filename!r} contains a non-finite JSON number: {token}"
            )
        return number

    with open(path, encoding="utf-8-sig") as handle:
        if yaml is not None:
            loader = yaml.SafeLoader(handle)
            try:
                node = loader.get_single_node()
                _resolve_yaml_config_fields(yaml, node, filename)
                data = None if node is None else loader.construct_document(node)
            finally:
                loader.dispose()
        else:
            source = handle.read()
            data = json.loads(
                source,
                object_pairs_hook=json_object,
                parse_float=json_float,
                parse_constant=json_float,
            )
    values = _validate_config_data(data, filename)
    overlap = values.get("async_overlap")
    delay = values.get("switch_reconfig_delay")
    restore_overlap = (
        overlap if isinstance(overlap, float) and overlap in (0.0, 1.0) else None
    )
    restore_delay = (
        delay
        if isinstance(delay, float)
        and math.isfinite(delay)
        and (abs(delay) >= 2**53 or (delay == 0.0 and math.copysign(1.0, delay) < 0))
        else None
    )
    if restore_overlap is not None or restore_delay is not None:
        # Read the original scalars where parser rounding could change a
        # range check or lose an integer tick. Reuse the same file snapshot.
        originals: dict[str, Any] = {}
        if yaml is None:
            originals = json.loads(source, parse_float=str)
        elif isinstance(node, yaml.MappingNode):
            originals = {
                key.value: value.value
                for key, value in node.value
                if isinstance(value, yaml.ScalarNode)
            }
        if restore_overlap is not None:
            original_overlap = originals.get("async_overlap", restore_overlap)
            values["async_overlap"] = (
                original_overlap
                if _is_negative_number(original_overlap, restore_overlap)
                else _precise_unit_endpoint(original_overlap, restore_overlap)
            )
        if restore_delay is not None:
            original_delay = originals.get("switch_reconfig_delay", restore_delay)
            original = _ordered_scalar(original_delay, restore_delay)
            # An unused delay may be saved again. Keep a negative value that
            # underflows as text, so the next reader can still validate it.
            values["switch_reconfig_delay"] = (
                str(original_delay)
                if restore_delay == 0.0
                and _is_negative_number(original_delay, restore_delay)
                else _coerce_binary_weight(original)
            )
    return MultiQPUConfig(**values)


def _plain_value(value: object) -> object:
    """Return ``value`` as the built-in type both encoders accept.

    A config may hold any number its validators accept -- a NumPy float, a
    ``Fraction``, a ``Decimal``, which they read through ``float()`` -- and the
    JSON encoder or PyYAML's safe dumper then refuses it; such values are
    written as the numbers they are. Sequences (the basis gates) become lists
    of the same.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        # NumPy classifies timedelta scalars as Integral, but dropping their
        # units would make an invalid delay valid when reloaded.
        return int(value) if _is_integral_index(value) else str(value)
    if isinstance(value, Real | Decimal):
        return float(value)
    if isinstance(value, str):
        # String enums and other subclasses can define a display name that
        # differs from the value used by the topology validators.
        return str.__str__(value)
    if isinstance(value, Sequence):
        return [_plain_value(item) for item in value]
    return value


def dump_config(cfg: MultiQPUConfig, path: str | os.PathLike[str]) -> None:
    """Save MultiQPUConfig to JSON or YAML.

    Output is plain UTF-8 with no byte-order mark, which both parsers read back.
    The directory the path names is created, as ``write_remote_ops_json`` does,
    so writing a config into a fresh results directory does not fail.
    """
    # Read the values directly so they can be normalized without first
    # deep-copying objects that support float() but cannot be copied.
    values = {field.name: getattr(cfg, field.name) for field in fields(cfg)}
    try:
        delay = _validate_latency_coefficient(
            values["switch_reconfig_delay"], label="switch_reconfig_delay"
        )
        # The loader reads wide integral delays exactly. A shortest decimal
        # spelling of a binary64 value can denote a different integer.
        values["switch_reconfig_delay"] = (
            int(delay) if type(delay) is float and delay >= 2**53 else delay
        )
    except ValueError:
        # Keep settings for topologies that ignore this field. A valid delay,
        # including a float-convertible value such as bytes, is saved as a number.
        delay = values["switch_reconfig_delay"]
        try:
            rounded = _coerce_unitless_float(delay)
        except (TypeError, ValueError, OverflowError):
            pass
        else:
            if rounded == 0.0 and _is_negative_number(delay, rounded):
                # JSON and YAML encoders would otherwise turn this into a
                # valid signed zero if the topology later uses the delay.
                scalar = _unwrapped_numeric_scalar(delay)
                if isinstance(scalar, Fraction):
                    scalar = format(scalar, ".17e")
                values["switch_reconfig_delay"] = str(scalar)
    data = {key: _plain_value(value) for key, value in values.items()}
    # Serialize before opening the target: a value the encoder rejects must
    # not leave the file that was there truncated or empty.
    if _is_yaml_path(path):
        yaml = _load_yaml_module()
        text = yaml.safe_dump(data, sort_keys=False)
    else:
        # JSON has no infinity or NaN; a field only some topologies read can
        # hold one, and writing it as Python's extension would make a file
        # strict parsers refuse.
        for key, value in data.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(
                    f"{key} is {value}, which JSON cannot represent; write the "
                    "config as YAML or give the field a finite value"
                )
        text = json.dumps(data, indent=2, allow_nan=False)
    with open_text_output(path) as output:
        output.write(text)
