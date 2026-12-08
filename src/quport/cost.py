# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass

from quport._validation import validate_nonnegative_integral
from quport.config import LatencyModel
from quport.metrics import CircuitMetrics


@dataclass(frozen=True)
class CostBreakdown:
    total: float
    local: float
    remote: float
    depth_penalty: float


def estimate_cost(metrics: CircuitMetrics, model: LatencyModel) -> CostBreakdown:
    validate_nonnegative_integral(metrics.size, label="size")
    total, local, remote, depth_penalty = model._latency_breakdown(
        metrics.n_1q,
        metrics.n_2q,
        metrics.swaps,
        metrics.remote_2q,
        metrics.depth,
        total_label="total cost",
    )
    return CostBreakdown(
        total=total,
        local=local,
        remote=remote,
        depth_penalty=depth_penalty,
    )
