# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import math
from typing import Any

import pytest

from quport.config import LatencyModel
from quport.cost import estimate_cost
from quport.metrics import CircuitMetrics

_VALID_LATENCY_KWARGS = {"n_1q": 1, "n_2q": 2, "swaps": 3, "remote_2q": 4}
_LATENCY_FIELDS = (
    "oneq",
    "twoq",
    "swap",
    "epr_gen",
    "classical_rtt",
    "remote_gate_overhead",
)
_COUNT_FIELDS = ("n_1q", "n_2q", "swaps", "remote_2q")
_METRIC_FIELDS = ("swaps", "depth", "size", "n_1q", "n_2q", "remote_2q")
_INVALID_COUNTS = (-1, True, 1.5, "1", None)
_INVALID_DEPTHS = (-1, True, 1.5, "1")
_INVALID_FLOATS = (-1.0, math.nan, math.inf, -math.inf, True, object())


def _metrics(**overrides: object) -> CircuitMetrics:
    values: dict[str, Any] = {
        "swaps": 3,
        "depth": 5,
        "size": 11,
        "n_1q": 7,
        "n_2q": 13,
        "remote_2q": 17,
    }
    values.update(overrides)
    return CircuitMetrics(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", _COUNT_FIELDS)
@pytest.mark.parametrize("bad_value", _INVALID_COUNTS)
def test_latency_model_rejects_invalid_operation_counts(
    field: str, bad_value: object
) -> None:
    kwargs: dict[str, Any] = dict(_VALID_LATENCY_KWARGS)
    kwargs[field] = bad_value

    with pytest.raises(ValueError):
        LatencyModel().estimate_latency(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_depth", _INVALID_DEPTHS)
def test_latency_model_rejects_invalid_depth(bad_depth: object) -> None:
    with pytest.raises(ValueError):
        LatencyModel().estimate_latency(**_VALID_LATENCY_KWARGS, depth=bad_depth)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", _LATENCY_FIELDS)
@pytest.mark.parametrize("bad_value", _INVALID_FLOATS)
def test_latency_model_rejects_invalid_coefficients(
    field: str, bad_value: object
) -> None:
    model = LatencyModel()
    object.__setattr__(model, field, bad_value)

    with pytest.raises(ValueError):
        model.estimate_latency(**_VALID_LATENCY_KWARGS)


def test_latency_model_rejects_non_finite_result() -> None:
    with pytest.raises(ValueError):
        LatencyModel(oneq=1e308).estimate_latency(10, 0, 0, 0)


def test_latency_model_computes_expected_latency() -> None:
    model = LatencyModel(
        oneq=1.0,
        twoq=10.0,
        swap=30.0,
        epr_gen=200.0,
        classical_rtt=20.0,
        remote_gate_overhead=50.0,
    )

    assert model.estimate_latency(1, 2, 3, 4, depth=5) == 1196.0


@pytest.mark.parametrize("field", _METRIC_FIELDS)
@pytest.mark.parametrize("bad_value", _INVALID_COUNTS)
def test_estimate_cost_rejects_invalid_metrics(field: str, bad_value: object) -> None:
    with pytest.raises(ValueError):
        estimate_cost(_metrics(**{field: bad_value}), LatencyModel())


@pytest.mark.parametrize("field", _LATENCY_FIELDS)
@pytest.mark.parametrize("bad_value", _INVALID_FLOATS)
def test_estimate_cost_rejects_invalid_coefficients(
    field: str, bad_value: object
) -> None:
    model = LatencyModel()
    object.__setattr__(model, field, bad_value)

    with pytest.raises(ValueError):
        estimate_cost(_metrics(), model)


def test_estimate_cost_rejects_non_finite_components() -> None:
    with pytest.raises(ValueError, match="local cost"):
        estimate_cost(_metrics(n_1q=10), LatencyModel(oneq=1e308))

    with pytest.raises(ValueError, match="remote cost"):
        estimate_cost(_metrics(remote_2q=10), LatencyModel(epr_gen=1e308))

    with pytest.raises(ValueError, match="depth penalty"):
        estimate_cost(_metrics(depth=20, n_2q=0), LatencyModel(twoq=1e308))


def test_estimate_cost_matches_latency_model_formula() -> None:
    metrics = _metrics()
    model = LatencyModel()

    cost = estimate_cost(metrics, model)

    assert cost.local == 227.0
    assert cost.remote == 4590.0
    assert cost.depth_penalty == 5.0
    assert cost.total == 4822.0
    assert cost.total == model.estimate_latency(
        metrics.n_1q,
        metrics.n_2q,
        metrics.swaps,
        metrics.remote_2q,
        depth=metrics.depth,
    )


@pytest.mark.parametrize("field", _LATENCY_FIELDS)
@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_estimate_cost_rejects_non_finite_latency_fields(
    field: str, value: float
) -> None:
    """Non-finite latencies must fail loudly rather than poison the totals.

    The message must name the offending field: a downstream "local cost must be
    finite" would mean the field validator let a non-finite value through.
    """
    model = LatencyModel()
    object.__setattr__(model, field, value)

    with pytest.raises(ValueError, match=field):
        estimate_cost(_metrics(), model)


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_nonnegative_finite_float_validator_rejects_non_finite_values(
    value: float,
) -> None:
    """The shared validator is the first line of defence for every cost path."""
    from quport._validation import validate_nonnegative_finite_float

    with pytest.raises(ValueError, match="latency"):
        validate_nonnegative_finite_float(value, label="latency")


def test_nonnegative_finite_float_validator_accepts_finite_values() -> None:
    from quport._validation import validate_nonnegative_finite_float

    assert validate_nonnegative_finite_float(0.0, label="x") == 0.0
    assert validate_nonnegative_finite_float(2, label="x") == 2.0


def test_swap_is_charged_as_an_increment_over_the_two_qubit_cost() -> None:
    """A SWAP costs `twoq + swap`, not `swap` -- the documented, deliberate reading.

    `compute_metrics` counts a SWAP in both `swaps` and `n_2q`, and `estimate_cost`
    multiplies each by its own latency, so `LatencyModel.swap` is an increment over
    the base two-qubit cost. docs/api-references.md states this; nothing tested it,
    so the two definitions could drift apart silently and move every published cost.
    """
    model = LatencyModel()
    swap_metrics = CircuitMetrics(swaps=1, depth=1, size=1, n_1q=0, n_2q=1, remote_2q=0)
    cx_metrics = CircuitMetrics(swaps=0, depth=1, size=1, n_1q=0, n_2q=1, remote_2q=0)

    swap_cost = estimate_cost(swap_metrics, model)
    cx_cost = estimate_cost(cx_metrics, model)

    assert swap_cost.local == pytest.approx(model.twoq + model.swap)
    assert cx_cost.local == pytest.approx(model.twoq)
    assert swap_cost.local - cx_cost.local == pytest.approx(model.swap)


def test_a_count_beyond_float_range_can_have_a_finite_cost() -> None:
    from fractions import Fraction

    huge = 10**400
    metrics = CircuitMetrics(swaps=0, depth=0, size=0, n_1q=huge, n_2q=0, remote_2q=0)
    delay = math.ulp(0.0)
    model = LatencyModel(oneq=delay, epr_gen=delay, epr_success_prob=0.5)
    expected = huge * Fraction(delay)

    assert estimate_cost(metrics, model).local == float(expected)
    assert model.estimate_latency(huge, 0, 0, 0) == float(expected)
    assert model.expected_epr_time(huge) == float(2 * expected)
    assert LatencyModel(oneq=0.0).estimate_latency(huge, 0, 0, 0) == 0.0

    with pytest.raises(ValueError, match="local cost must be finite"):
        estimate_cost(metrics, LatencyModel())
    with pytest.raises(ValueError, match="expected EPR time must be finite"):
        LatencyModel().expected_epr_time(huge)


def test_unused_remote_latency_does_not_overflow_local_cost() -> None:
    model = LatencyModel(epr_gen=1e308, classical_rtt=1e308)
    metrics = _metrics(n_1q=1, n_2q=0, swaps=0, remote_2q=0, depth=0, size=1)

    cost = estimate_cost(metrics, model)
    assert cost.remote == 0.0
    assert cost.total == model.estimate_latency(1, 0, 0, 0) == 1.0


def test_cost_apis_multiply_operation_counts_before_rounding() -> None:
    from fractions import Fraction

    count = 2**53 + 1
    model = LatencyModel(
        oneq=1.5, twoq=15.0, epr_gen=1.5, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    metrics = _metrics(n_1q=count, n_2q=0, swaps=0, remote_2q=count, depth=count)

    cost = estimate_cost(metrics, model)
    expected_component = float(Fraction(3 * count, 2))
    assert cost.local == cost.remote == cost.depth_penalty == expected_component
    assert cost.total == model.estimate_latency(count, 0, 0, count, depth=count)
    assert cost.total == float(Fraction(9 * count, 2))


def test_cost_apis_round_total_independently_of_components() -> None:
    model = LatencyModel(
        oneq=float(2**53),
        twoq=1.0,
        epr_gen=1.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    metrics = _metrics(n_1q=1, n_2q=1, swaps=0, remote_2q=1, depth=0)

    cost = estimate_cost(metrics, model)
    assert cost.local == float(2**53)
    assert cost.remote == 1.0
    assert cost.total == model.estimate_latency(1, 1, 0, 1) == float(2**53 + 2)


def test_cost_apis_keep_small_components_at_large_latency_scale() -> None:
    model = LatencyModel(
        oneq=2.0**53, twoq=2.0, epr_gen=1.0, classical_rtt=0, remote_gate_overhead=0
    )
    metrics = CircuitMetrics(swaps=0, depth=6, size=6, n_1q=1, n_2q=1, remote_2q=1)

    cost = estimate_cost(metrics, model)

    assert cost.local == 2.0**53 + 2
    assert cost.remote == 1.0
    assert cost.depth_penalty == pytest.approx(1.2)
    assert cost.total == model.estimate_latency(1, 1, 0, 1, depth=6) == 2.0**53 + 4


def test_cost_apis_reject_overflow_when_adding_finite_components() -> None:
    model = LatencyModel(oneq=1e308, epr_gen=1e308)
    metrics = CircuitMetrics(swaps=0, depth=0, size=2, n_1q=1, n_2q=1, remote_2q=1)

    with pytest.raises(ValueError, match="total cost must be finite"):
        estimate_cost(metrics, model)
    with pytest.raises(ValueError, match="estimated latency must be finite"):
        model.estimate_latency(1, 1, 0, 1)


def test_expected_epr_time_rounds_after_dividing_by_success_probability() -> None:
    from sys import float_info

    delay = 2.9961552247705265e306
    model = LatencyModel(epr_gen=delay, epr_success_prob=0.05)

    assert model.expected_epr_time(3) == float_info.max

    larger_delay = math.nextafter(delay, math.inf)
    model = LatencyModel(epr_gen=larger_delay, epr_success_prob=0.05)
    with pytest.raises(ValueError, match="expected EPR time must be finite"):
        model.expected_epr_time(3)


def test_remote_cost_rounds_after_scaling_combined_latency() -> None:
    from dataclasses import replace
    from sys import float_info

    model = LatencyModel(
        oneq=0.0,
        twoq=0.0,
        epr_gen=5.692694927063999e307,
        classical_rtt=2.996155224770532e306,
        remote_gate_overhead=0.0,
    )
    metrics = CircuitMetrics(swaps=0, depth=3, size=3, n_1q=0, n_2q=3, remote_2q=3)

    cost = estimate_cost(metrics, model)
    assert cost.remote == cost.total == float_info.max
    assert model.estimate_latency(0, 3, 0, 3, depth=3) == cost.total

    overflow = replace(model, epr_gen=math.nextafter(model.epr_gen, math.inf))
    with pytest.raises(ValueError, match="remote cost must be finite"):
        estimate_cost(metrics, overflow)


@pytest.mark.parametrize("field", _LATENCY_FIELDS)
@pytest.mark.parametrize("numpy_integer", [False, True])
def test_latency_preserves_large_integer_coefficients(
    field: str, numpy_integer: bool
) -> None:
    import numpy as np

    large = 2**53
    params = dict.fromkeys(_LATENCY_FIELDS, 0.0)
    params[field] = np.int64(large + 1) if numpy_integer else large + 1
    params["twoq" if field == "oneq" else "oneq"] = 1.0
    model = LatencyModel(**params)
    metrics = _metrics(n_1q=1, n_2q=1, swaps=1, remote_2q=1, depth=0)

    assert estimate_cost(metrics, model).total == float(large + 2)
    assert model.estimate_latency(1, 1, 1, 1) == float(large + 2)


@pytest.mark.parametrize("numpy_integer", [False, True])
@pytest.mark.parametrize("success", [1.0, 0.5])
def test_epr_time_scales_large_integer_coefficients_before_rounding(
    numpy_integer: bool, success: float
) -> None:
    from fractions import Fraction

    import numpy as np

    delay = 2**53 + 1
    model = LatencyModel(
        epr_gen=np.int64(delay) if numpy_integer else delay,
        epr_success_prob=success,
    )

    assert model.expected_epr_time(3) == float(Fraction(3 * delay) / Fraction(success))


def test_integer_latency_detects_overflow_only_after_all_terms_are_added() -> None:
    from sys import float_info

    delay = int(float_info.max) + 2**970 - 1
    model = LatencyModel(oneq=delay, twoq=1)
    assert model.estimate_latency(1, 0, 0, 0) == float_info.max

    with pytest.raises(ValueError, match="local cost must be finite"):
        model.estimate_latency(1, 1, 0, 0)


@pytest.mark.parametrize("unit", ["ns", "s"])
def test_latency_hops_and_operation_counts_reject_numpy_durations(unit: str) -> None:
    import numpy as np

    duration = np.timedelta64(2, unit)
    model = LatencyModel()
    with pytest.raises(ValueError, match="hops must be a non-negative integer"):
        model.expected_epr_time(duration)  # type: ignore[arg-type]
    kwargs: dict[str, Any] = dict(_VALID_LATENCY_KWARGS, n_1q=duration)
    with pytest.raises(ValueError, match="n_1q must be a non-negative integer"):
        model.estimate_latency(**kwargs)
    with pytest.raises(ValueError, match="size must be a non-negative integer"):
        estimate_cost(_metrics(size=duration), model)


@pytest.mark.parametrize("kind", ["duration", "timestamp"])
@pytest.mark.parametrize("unit", ["ns", "s"])
def test_latency_coefficients_reject_numpy_time_values(kind: str, unit: str) -> None:
    import numpy as np

    time_value = (
        np.timedelta64(2, unit) if kind == "duration" else np.datetime64(2, unit)
    )
    model = LatencyModel(oneq=time_value)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="oneq must be numeric"):
        model.estimate_latency(1, 0, 0, 0)


def test_latency_coefficients_accept_unitless_numeric_strings_and_arrays() -> None:
    import numpy as np

    model = LatencyModel(oneq="1.5", twoq=np.array(2.25))  # type: ignore[arg-type]
    assert model.estimate_latency(2, 2, 0, 0) == 7.5
