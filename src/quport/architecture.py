# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import get_args

from qiskit.transpiler import CouplingMap

from quport._validation import _is_integral_index
from quport.config import InterTopology, IntraTopology, MultiQPUConfig
from quport.network import QpuShortestPaths, all_pairs_shortest_paths, build_qpu_graph

_SUPPORTED_INTRA_TOPOLOGIES = frozenset(get_args(IntraTopology))
_SUPPORTED_INTER_TOPOLOGIES = frozenset(get_args(InterTopology))


def _physical_count(wires: Sequence[int]) -> int:
    """Count positions without limiting a range to a machine-sized integer."""
    if isinstance(wires, range):
        return max(0, -((wires.start - wires.stop) // wires.step))
    return len(wires)


def _coerce_integral(value: object, *, label: str) -> int:
    """Return an integer value, rejecting bools and non-integral objects."""
    if not _is_integral_index(value):
        raise ValueError(f"{label} must be an integer")
    return int(value)


def _validate_nonnegative_int(value: object, *, label: str) -> int:
    """Return a non-negative integer."""
    out = _coerce_integral(value, label=label)
    if out < 0:
        raise ValueError(f"{label} must be non-negative")
    return out


def _validate_positive_int(value: object, *, label: str) -> int:
    """Return a strictly positive integer."""
    out = _coerce_integral(value, label=label)
    if out <= 0:
        raise ValueError(f"{label} must be positive")
    return out


def _validate_architecture_config(cfg: MultiQPUConfig) -> None:
    """Validate structural architecture settings before deriving indices/edges."""
    _validate_positive_int(cfg.n_qpus, label="n_qpus")
    _validate_nonnegative_int(
        cfg.compute_qubits_per_qpu, label="compute_qubits_per_qpu"
    )
    _validate_nonnegative_int(cfg.comm_qubits_per_qpu, label="comm_qubits_per_qpu")
    if (
        not isinstance(cfg.intra_topology, str)
        or cfg.intra_topology not in _SUPPORTED_INTRA_TOPOLOGIES
    ):
        raise ValueError(f"Unknown intra_topology: {cfg.intra_topology}")
    if (
        not isinstance(cfg.inter_topology, str)
        or cfg.inter_topology not in _SUPPORTED_INTER_TOPOLOGIES
    ):
        raise ValueError(f"Unknown inter_topology: {cfg.inter_topology}")


def validate_architecture_config(cfg: MultiQPUConfig) -> None:
    """Check a config describes a buildable architecture, without building one.

    It runs the checks ``MultiQPUArchitecture`` runs in its constructor, plus
    the two the constructor leaves to the build itself: the ``grid2d``
    dimensions and, for a ``degree_d`` interconnect, ``inter_degree``. They
    are checked only for the topologies and QPU counts that use them.
    Callers that only read the inter-QPU graph never construct an
    architecture, so this gives them the invariants without the cost of
    deriving every coupling map.
    """
    _validate_architecture_config(cfg)
    if cfg.intra_topology == "grid2d":
        _grid_dimensions(
            cfg.compute_qubits_per_qpu + cfg.comm_qubits_per_qpu,
            cfg.grid_rows,
            cfg.grid_cols,
        )
    if (
        cfg.inter_topology == "degree_d"
        and cfg.n_qpus > 1
        and cfg.comm_qubits_per_qpu > 0
    ):
        _coerce_integral(cfg.inter_degree, label="inter_degree")


def _add_bidir(edges: list[tuple[int, int]], a: int, b: int) -> None:
    """Add a symmetric (bidirectional) connection to a directed CouplingMap."""
    if a == b:
        return
    edges.append((a, b))
    edges.append((b, a))


def _all_pairs(nodes: list[int]) -> Iterable[tuple[int, int]]:
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            yield nodes[i], nodes[j]


def _ring_qpu_pairs(n_qpus: int) -> Iterable[tuple[int, int]]:
    """Yield each undirected ring adjacency ``(q, (q+1) % N)`` exactly once.

    Iterating ``(a, (a + 1) % n_qpus)`` for every ``a`` degenerates at small
    ring sizes: with one QPU it produces the self pair ``(0, 0)``, and with two
    QPUs it produces the same undirected link twice.  Both cases must be avoided
    here because comm ports are wired per QPU pair, so a self pair would invent
    an intra-QPU link between two distinct comm ports and a repeated pair would
    emit duplicate physical edges.  This matches the ring adjacency built by
    :func:`quport.network.build_qpu_graph`, which deduplicates through sets.
    """
    if n_qpus <= 1:
        return
    if n_qpus == 2:
        yield 0, 1
        return
    for a in range(n_qpus):
        yield a, (a + 1) % n_qpus


def _grid_dimensions(
    n: int, rows: object | None, cols: object | None
) -> tuple[int, int]:
    """Infer and validate row-major grid dimensions for ``n`` qubits."""
    if n <= 0:
        return 0, 0

    if rows is None and cols is None:
        resolved_rows = math.isqrt(n)
        resolved_cols = -(-n // resolved_rows)
    elif rows is None:
        resolved_cols = _validate_positive_int(cols, label="grid_cols")
        resolved_rows = -(-n // resolved_cols)
    elif cols is None:
        resolved_rows = _validate_positive_int(rows, label="grid_rows")
        resolved_cols = -(-n // resolved_rows)
    else:
        resolved_rows = _validate_positive_int(rows, label="grid_rows")
        resolved_cols = _validate_positive_int(cols, label="grid_cols")
        if resolved_rows * resolved_cols < n:
            raise ValueError(
                "grid_rows * grid_cols must cover all local qubits "
                f"({resolved_rows} * {resolved_cols} < {n})"
            )

    return resolved_rows, resolved_cols


@dataclass(frozen=True)
class QPUBlock:
    compute: list[int]
    comm: list[int]


class MultiQPUArchitecture:
    """A multi-QPU architecture encoded as a global directed CouplingMap.

    Qiskit's CouplingMap is directed: each edge (u, v) indicates an allowed **direction**
    for 2Q operations (e.g., CNOT control->target). If your physical connectivity is
    symmetric, you must add **both** directions.

    This class builds:
    - intra-QPU connectivity among compute+comm qubits
    - inter-QPU connectivity among comm qubits only, based on a chosen topology
    """

    def __init__(self, cfg: MultiQPUConfig):
        _validate_architecture_config(cfg)
        self.cfg = cfg
        self.block = cfg.compute_qubits_per_qpu + cfg.comm_qubits_per_qpu
        self.n_phys = cfg.n_qpus * self.block

    def qpu_of_phys(self, p: int) -> int:
        phys = _coerce_integral(p, label="physical qubit index")
        if phys < 0 or phys >= self.n_phys:
            raise ValueError(f"physical qubit index out of range: {p}")
        if self.block <= 0:
            raise ValueError("physical qubit index out of range: no physical qubits")
        return phys // self.block

    def block_of_qpu(self, qpu_id: int) -> QPUBlock:
        compute, comm = self._block_ranges(qpu_id)
        return QPUBlock(list(compute), list(comm))

    def _block_ranges(self, qpu_id: int) -> tuple[range, range]:
        """Return physical positions without allocating storage for every wire."""
        qpu = _coerce_integral(qpu_id, label="qpu_id")
        if qpu < 0 or qpu >= self.cfg.n_qpus:
            raise ValueError("qpu_id out of range")
        base = qpu * self.block
        first_comm = base + self.cfg.compute_qubits_per_qpu
        return range(base, first_comm), range(first_comm, base + self.block)

    def all_blocks(self) -> list[QPUBlock]:
        return [self.block_of_qpu(i) for i in range(self.cfg.n_qpus)]

    def _intra_edges(self, block: QPUBlock) -> list[tuple[int, int]]:
        edges: list[tuple[int, int]] = []
        local = block.compute + block.comm

        if self.cfg.intra_topology == "clique":
            for a, b in _all_pairs(local):
                _add_bidir(edges, a, b)

        elif self.cfg.intra_topology == "line":
            for i in range(len(local) - 1):
                _add_bidir(edges, local[i], local[i + 1])

        elif self.cfg.intra_topology == "ring":
            for i in range(len(local) - 1):
                _add_bidir(edges, local[i], local[i + 1])
            if len(local) > 2:
                _add_bidir(edges, local[-1], local[0])

        elif self.cfg.intra_topology == "grid2d":
            n = len(local)
            rows, cols = _grid_dimensions(n, self.cfg.grid_rows, self.cfg.grid_cols)
            # place local qubits row-major in a grid
            for idx, qid in enumerate(local):
                r, c = divmod(idx, cols)
                # right neighbor: only connect within the same declared grid row.
                if c + 1 < cols and idx + 1 < len(local):
                    _add_bidir(edges, qid, local[idx + 1])
                # down neighbor
                down = idx + cols
                if r + 1 < rows and down < len(local):
                    _add_bidir(edges, qid, local[down])

        else:
            raise ValueError(f"Unknown intra_topology: {self.cfg.intra_topology}")

        return edges

    def _uses_default_blocks(self) -> bool:
        return (
            getattr(self.block_of_qpu, "__func__", None)
            is MultiQPUArchitecture.block_of_qpu
            and getattr(self._block_ranges, "__func__", None)
            is MultiQPUArchitecture._block_ranges
        )

    def _communication_positions(self) -> list[Sequence[int]]:
        """Read communication positions without allocating compute ranges."""
        if (
            getattr(self.block_of_qpu, "__func__", None)
            is MultiQPUArchitecture.block_of_qpu
        ):
            return [self._block_ranges(qpu)[1] for qpu in range(self.cfg.n_qpus)]
        return [self.block_of_qpu(qpu).comm for qpu in range(self.cfg.n_qpus)]

    def _communication_port_counts(self) -> list[int]:
        """Return usable defaults for resources with a per-QPU port budget."""
        nominal = _validate_nonnegative_int(
            self.cfg.comm_qubits_per_qpu, label="comm_qubits_per_qpu"
        )
        if nominal == 0 or self._uses_default_blocks():
            return [nominal] * self.cfg.n_qpus
        return [_physical_count(wires) for wires in self._communication_positions()]

    def _interconnect_links(self) -> Iterator[tuple[int, int, int | None]]:
        """Yield candidate QPU links with an ordinal for dedicated ports."""
        topo = self.cfg.inter_topology
        if topo in ("switch", "mesh"):
            # all-to-all among comm qubits
            for a in range(self.cfg.n_qpus):
                for b in range(a + 1, self.cfg.n_qpus):
                    yield a, b, None

        elif topo == "ring":
            for a, b in _ring_qpu_pairs(self.cfg.n_qpus):
                yield a, b, None

        elif topo in ("degree_d", "fat_tree"):
            qg = build_qpu_graph(self.cfg)
            # Fat tree uses one representative port. Degree-d can use all.
            port = 0 if topo == "fat_tree" else None
            for a, neighbors in enumerate(qg):
                for b in neighbors:
                    if a < b:
                        yield a, b, port

        elif topo == "clos":
            # 2-level approximation using two comm ports per QPU:
            # - port0: full mesh within pods
            # - port1: full mesh across pods (spine)
            if self.cfg.comm_qubits_per_qpu < 2:
                # fallback to degree-2 ring if not enough ports
                for a, b in _ring_qpu_pairs(self.cfg.n_qpus):
                    yield a, b, 0
            else:
                pod_size = max(2, math.ceil(math.sqrt(self.cfg.n_qpus)))
                pods: list[list[int]] = []
                qpus = list(range(self.cfg.n_qpus))
                for i in range(0, len(qpus), pod_size):
                    pods.append(qpus[i : i + pod_size])

                # within-pod using port0
                for pod in pods:
                    for i in range(len(pod)):
                        for j in range(i + 1, len(pod)):
                            a, b = pod[i], pod[j]
                            yield a, b, 0

                # across pods using port1 (spine): full mesh across all QPUs' port1
                for a in range(self.cfg.n_qpus):
                    for b in range(a + 1, self.cfg.n_qpus):
                        yield a, b, 1
        else:
            raise ValueError(f"Unknown inter_topology: {topo}")

    def _available_interconnect_links(
        self, comms: Sequence[Sequence[int]]
    ) -> Iterator[tuple[int, int, int | None]]:
        """Keep links with the required communication positions at both ends."""
        for a, b, port in self._interconnect_links():
            index = 0 if port is None else port
            if comms[a][index : index + 1] and comms[b][index : index + 1]:
                yield a, b, port

    def _inter_edges(self) -> list[tuple[int, int]]:
        edges: list[tuple[int, int]] = []
        if self.cfg.comm_qubits_per_qpu <= 0:
            return edges
        comms = self._communication_positions()
        for a, b, port in self._available_interconnect_links(comms):
            if port is None:
                for qa in comms[a]:
                    for qb in comms[b]:
                        _add_bidir(edges, qa, qb)
            else:
                _add_bidir(edges, comms[a][port], comms[b][port])
        return edges

    def build_coupling_map(self) -> CouplingMap:
        edges: list[tuple[int, int]] = []
        for q in range(self.cfg.n_qpus):
            edges.extend(self._intra_edges(self.block_of_qpu(q)))
        edges.extend(self._inter_edges())

        cm = CouplingMap(edges)
        # Qiskit adds isolated gaps up to the highest edge endpoint. Add the
        # trailing isolated nodes in bulk while the map's caches are empty.
        cm.graph.add_nodes_from(range(cm.graph.num_nodes(), self.n_phys))
        return cm

    # -------------------------
    # QPU-level network helpers
    # -------------------------

    def qpu_graph(self) -> list[list[int]]:
        """Return the inter-QPU adjacency list (undirected)."""
        if self.cfg.comm_qubits_per_qpu <= 0 or self._uses_default_blocks():
            return build_qpu_graph(self.cfg)
        neighbors: list[set[int]] = [set() for _ in range(self.cfg.n_qpus)]
        for a, b, _ in self._available_interconnect_links(
            self._communication_positions()
        ):
            neighbors[a].add(b)
            neighbors[b].add(a)
        return [sorted(adjacent) for adjacent in neighbors]

    def build_intra_coupling_map(self, qpu_id: int) -> CouplingMap:
        """Coupling map that contains **only intra-QPU edges** for a single QPU.

        This is useful for *distributed compilation* where routing is performed
        independently within each QPU block, and inter-QPU gates are implemented
        by teleportation-based remote-gate protocols (rather than SWAPping quantum
        state across QPUs).

        The returned coupling map is defined over the full physical index range
        ``0..n_phys-1``, but contains edges only within ``block_of_qpu(qpu_id)``.
        """
        return self._coupling_map_over_device(
            self._intra_edges(self.block_of_qpu(qpu_id))
        )

    def build_interconnect_coupling_map(self) -> CouplingMap:
        """Coupling map with only inter-QPU edges between comm qubits.

        This is mostly for analysis; global transpilation can also use
        :func:`build_coupling_map`.
        """
        return self._coupling_map_over_device(self._inter_edges())

    def _coupling_map_over_device(
        self, edges: Iterable[tuple[int, int]]
    ) -> CouplingMap:
        """Build a map with every physical node before adding the supplied edges."""
        cm = CouplingMap()
        # Adding nodes one at a time rebuilds Qiskit's physical-qubit list
        # for every insertion. Bulk insertion preserves node IDs and labels.
        cm.graph.add_nodes_from(range(self.n_phys))
        cm.graph.add_edges_from_no_data(edges)
        return cm

    def qpu_shortest_paths(self) -> QpuShortestPaths:
        """All-pairs shortest paths on the inter-QPU network."""
        return all_pairs_shortest_paths(self.qpu_graph())
