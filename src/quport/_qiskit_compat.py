# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compatibility for supported Qiskit releases."""

import warnings
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def _legacy_mcx_synthesis() -> Iterator[None]:
    """Allow Qiskit 2.0 to use its own deprecated helpers during synthesis."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=(
                r"The (?:method|class) ``qiskit\.circuit\.library\.standard_gates\.x\."
                r"(?:MCXGate\.get_num_ancilla_qubits\(\)|MCXRecursive|MCXVChain)`` "
                r"is pending deprecation as of Qiskit 1\.3\."
            ),
            category=PendingDeprecationWarning,
            module=r"qiskit\.circuit\.(?:quantumcircuit|library\.standard_gates\.x)$",
        )
        yield
