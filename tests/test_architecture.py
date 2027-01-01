# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Iterator, Sequence

import pytest

pytest.importorskip("qiskit")

from quport.architecture import MultiQPUArchitecture, QPUBlock
from quport.config import InterTopology, MultiQPUConfig


def test_bidirectional_edges_in_switch() -> None:
    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        inter_topology="switch",
    )
    arch = MultiQPUArchitecture(cfg)
    cm = arch.build_coupling_map()
    edges = set(cm.get_edges())
    # pick a comm qubit in qpu0 and qpu1
    comm0 = arch.block_of_qpu(0).comm[0]
    comm1 = arch.block_of_qpu(1).comm[0]
    assert (comm0, comm1) in edges
    assert (comm1, comm0) in edges


def test_intra_clique_bidirectional() -> None:
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        intra_topology="clique",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)
    cm = arch.build_coupling_map()
    edges = set(cm.get_edges())
    nodes = arch.block_of_qpu(0).compute + arch.block_of_qpu(0).comm
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            a, b = nodes[i], nodes[j]
            assert (a, b) in edges
            assert (b, a) in edges


def _qpu_comm_edge_pairs(arch: MultiQPUArchitecture) -> set[tuple[int, int]]:
    inter_cm = arch.build_interconnect_coupling_map()
    qpu_pairs: set[tuple[int, int]] = set()
    for u, v in inter_cm.get_edges():
        if u < v:
            a = arch.qpu_of_phys(u)
            b = arch.qpu_of_phys(v)
            if a != b:
                qpu_pairs.add((a, b))
    return qpu_pairs


def _expected_qpu_pairs(arch: MultiQPUArchitecture) -> set[tuple[int, int]]:
    return {
        (a, b)
        for a, neighbors in enumerate(arch.qpu_graph())
        for b in neighbors
        if a < b
    }


def _undirected_comm_phys_edges(arch: MultiQPUArchitecture) -> set[tuple[int, int]]:
    inter_cm = arch.build_interconnect_coupling_map()
    edges: set[tuple[int, int]] = set()
    for u, v in inter_cm.get_edges():
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        if arch.qpu_of_phys(a) != arch.qpu_of_phys(b):
            edges.add((a, b))
    return edges


@pytest.mark.parametrize(
    ("n_qpus", "inter_degree"),
    [
        (6, 3),  # odd degree with even n: includes diametric links
        (5, 3),  # odd degree with odd n: no diametric matching available
        (4, 99),  # saturates to complete graph
        (2, 1),  # smallest non-trivial network
    ],
)
def test_degree_d_interconnect_matches_qpu_graph_across_edge_cases(
    n_qpus: int, inter_degree: int
) -> None:
    cfg = MultiQPUConfig(
        n_qpus=n_qpus,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=2,
        intra_topology="line",
        inter_topology="degree_d",
        inter_degree=inter_degree,
    )
    arch = MultiQPUArchitecture(cfg)
    assert _qpu_comm_edge_pairs(arch) == _expected_qpu_pairs(arch)


def test_degree_d_interconnect_honors_zero_degree() -> None:
    cfg = MultiQPUConfig(
        n_qpus=5,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        inter_topology="degree_d",
        inter_degree=0,
    )
    arch = MultiQPUArchitecture(cfg)
    assert _qpu_comm_edge_pairs(arch) == set()


def test_fat_tree_interconnect_matches_qpu_graph_adjacency() -> None:
    cfg = MultiQPUConfig(
        n_qpus=9,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=2,
        intra_topology="line",
        inter_topology="fat_tree",
    )
    arch = MultiQPUArchitecture(cfg)
    assert _qpu_comm_edge_pairs(arch) == _expected_qpu_pairs(arch)


def test_degree_d_interconnect_uses_all_comm_port_pairs_per_qpu_link() -> None:
    cfg = MultiQPUConfig(
        n_qpus=6,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=3,
        intra_topology="line",
        inter_topology="degree_d",
        inter_degree=3,
    )
    arch = MultiQPUArchitecture(cfg)
    comm_per_qpu = cfg.comm_qubits_per_qpu

    # For each adjacent QPU pair in qpu_graph, degree_d should realize a full
    # bipartite comm-port connectivity: comm_per_qpu^2 undirected phys links.
    expected_undirected_links = len(_expected_qpu_pairs(arch)) * (comm_per_qpu**2)
    assert len(_undirected_comm_phys_edges(arch)) == expected_undirected_links


def test_fat_tree_interconnect_uses_single_comm_port_per_qpu_link() -> None:
    cfg = MultiQPUConfig(
        n_qpus=9,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=3,
        intra_topology="line",
        inter_topology="fat_tree",
    )
    arch = MultiQPUArchitecture(cfg)

    # fat_tree intentionally models one representative comm link per QPU edge.
    assert len(_undirected_comm_phys_edges(arch)) == len(_expected_qpu_pairs(arch))


def test_degree_d_interconnect_clamps_negative_degree_to_zero() -> None:
    cfg = MultiQPUConfig(
        n_qpus=6,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=2,
        intra_topology="line",
        inter_topology="degree_d",
        inter_degree=-7,
    )
    arch = MultiQPUArchitecture(cfg)
    assert _qpu_comm_edge_pairs(arch) == set()
    assert _undirected_comm_phys_edges(arch) == set()


def test_global_coupling_map_preserves_isolated_physical_qubits() -> None:
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)
    cm = arch.build_coupling_map()

    assert cm.physical_qubits == [0]
    assert cm.size() == cfg.total_physical_qubits()
    assert cm.get_edges() == []


def test_clos_single_comm_port_qpu_graph_matches_ring_fallback_edges() -> None:
    cfg = MultiQPUConfig(
        n_qpus=5,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        inter_topology="clos",
    )
    arch = MultiQPUArchitecture(cfg)

    assert _qpu_comm_edge_pairs(arch) == _expected_qpu_pairs(arch)
    assert _expected_qpu_pairs(arch) == {(0, 1), (0, 4), (1, 2), (2, 3), (3, 4)}


def _expected_grid2d_undirected_edges(
    n: int, rows: int | None, cols: int | None
) -> set[tuple[int, int]]:
    """Expected row-major grid2d edges for tests, independent of implementation."""
    if n <= 1:
        return set()

    import math

    if rows is None and cols is None:
        resolved_rows = max(1, int(math.sqrt(n)))
        resolved_cols = max(1, math.ceil(n / resolved_rows))
    elif rows is None:
        assert cols is not None
        resolved_cols = cols
        resolved_rows = math.ceil(n / resolved_cols)
    elif cols is None:
        resolved_rows = rows
        resolved_cols = math.ceil(n / resolved_rows)
    else:
        resolved_rows = rows
        resolved_cols = cols

    occupied = {divmod(idx, resolved_cols): idx for idx in range(n)}
    edges: set[tuple[int, int]] = set()
    for (row, col), idx in occupied.items():
        for neighbor_coord in ((row, col + 1), (row + 1, col)):
            neighbor = occupied.get(neighbor_coord)
            if neighbor is None:
                continue
            a, b = sorted((idx, neighbor))
            edges.add((a, b))
    return edges


def _grid2d_undirected_edges(
    *, n_local: int, rows: int | None = None, cols: int | None = None
) -> set[tuple[int, int]]:
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=n_local,
        comm_qubits_per_qpu=0,
        intra_topology="grid2d",
        grid_rows=rows,
        grid_cols=cols,
    )
    arch = MultiQPUArchitecture(cfg)
    edges: set[tuple[int, int]] = set()
    for u, v in arch.build_coupling_map().get_edges():
        if u < v:
            edges.add((u, v))
    return edges


@pytest.mark.parametrize(
    ("n_local", "rows", "cols"),
    [
        (0, None, None),
        (1, None, None),
        (2, None, None),
        (5, None, None),
        (5, 2, None),
        (5, None, 2),
        (5, 1, 10),
        (6, 10, None),
        (10, None, 2),
        (10, 5, 2),
    ],
)
def test_grid2d_edges_match_row_major_grid_for_inferred_and_explicit_dimensions(
    n_local: int, rows: int | None, cols: int | None
) -> None:
    assert _grid2d_undirected_edges(n_local=n_local, rows=rows, cols=cols) == (
        _expected_grid2d_undirected_edges(n_local, rows, cols)
    )


def test_grid2d_rejects_explicit_dimensions_that_do_not_cover_qubits() -> None:
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=10,
        comm_qubits_per_qpu=0,
        intra_topology="grid2d",
        grid_rows=3,
        grid_cols=2,
    )
    arch = MultiQPUArchitecture(cfg)

    with pytest.raises(ValueError, match=r"grid_rows \* grid_cols must cover"):
        arch.build_coupling_map()


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("grid_rows", 0, "grid_rows must be positive"),
        ("grid_rows", -1, "grid_rows must be positive"),
        ("grid_rows", True, "grid_rows must be an integer"),
        ("grid_rows", 1.5, "grid_rows must be an integer"),
        ("grid_cols", 0, "grid_cols must be positive"),
        ("grid_cols", -1, "grid_cols must be positive"),
        ("grid_cols", False, "grid_cols must be an integer"),
        ("grid_cols", "2", "grid_cols must be an integer"),
    ],
)
def test_grid2d_rejects_invalid_grid_dimensions(
    field: str, value: object, match: str
) -> None:
    if field == "grid_rows":
        cfg = MultiQPUConfig(
            n_qpus=1,
            compute_qubits_per_qpu=4,
            comm_qubits_per_qpu=0,
            intra_topology="grid2d",
            grid_rows=value,  # type: ignore[arg-type]
        )
    else:
        cfg = MultiQPUConfig(
            n_qpus=1,
            compute_qubits_per_qpu=4,
            comm_qubits_per_qpu=0,
            intra_topology="grid2d",
            grid_cols=value,  # type: ignore[arg-type]
        )
    arch = MultiQPUArchitecture(cfg)

    with pytest.raises(ValueError, match=match):
        arch.build_coupling_map()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_qpus": 0}, "n_qpus must be positive"),
        ({"n_qpus": -1}, "n_qpus must be positive"),
        ({"n_qpus": True}, "n_qpus must be an integer"),
        ({"compute_qubits_per_qpu": -1}, "compute_qubits_per_qpu must be non-negative"),
        ({"compute_qubits_per_qpu": 1.5}, "compute_qubits_per_qpu must be an integer"),
        ({"comm_qubits_per_qpu": -1}, "comm_qubits_per_qpu must be non-negative"),
        ({"comm_qubits_per_qpu": False}, "comm_qubits_per_qpu must be an integer"),
        ({"intra_topology": "bad"}, "Unknown intra_topology"),
        ({"inter_topology": "bad"}, "Unknown inter_topology"),
    ],
)
def test_architecture_rejects_invalid_structural_config(
    kwargs: dict[str, object], match: str
) -> None:
    cfg = MultiQPUConfig(**kwargs)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=match):
        MultiQPUArchitecture(cfg)


@pytest.mark.parametrize("phys", [-1, 4, True, 1.5, "1"])
def test_qpu_of_phys_rejects_invalid_physical_indices(phys: object) -> None:
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )

    with pytest.raises(ValueError, match="physical qubit index"):
        arch.qpu_of_phys(phys)  # type: ignore[arg-type]


def test_qpu_of_phys_maps_valid_physical_indices() -> None:
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )

    assert [arch.qpu_of_phys(i) for i in range(4)] == [0, 0, 1, 1]


@pytest.mark.parametrize("unit", ["ns", "s"])
def test_architecture_rejects_numpy_durations_as_selectors(unit: str) -> None:
    import numpy as np

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=3, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    selector = np.timedelta64(2, unit)
    with pytest.raises(ValueError, match="physical qubit index must be an integer"):
        arch.qpu_of_phys(selector)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="qpu_id must be an integer"):
        arch.block_of_qpu(selector)  # type: ignore[arg-type]


@pytest.mark.parametrize("qpu_id", [-1, 2, True, 1.5, "1"])
def test_block_of_qpu_rejects_invalid_qpu_ids(qpu_id: object) -> None:
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )

    with pytest.raises(ValueError, match="qpu_id"):
        arch.block_of_qpu(qpu_id)  # type: ignore[arg-type]


def test_zero_qubit_qpu_preserves_empty_device_behavior() -> None:
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=0, comm_qubits_per_qpu=0)
    )

    assert arch.n_phys == 0
    assert arch.block_of_qpu(0).compute == []
    assert arch.block_of_qpu(0).comm == []
    assert arch.build_coupling_map().size() == 0
    assert arch.build_intra_coupling_map(0).size() == 0
    assert arch.build_interconnect_coupling_map().size() == 0


@pytest.mark.parametrize("dimension", ["grid_rows", "grid_cols"])
def test_grid_inference_uses_integer_dimensions(dimension: str) -> None:
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=0,
        intra_topology="grid2d",
        **{dimension: 10**400},
    )

    edges = MultiQPUArchitecture(config).build_coupling_map().get_edges()
    assert set(edges) == {(0, 1), (1, 0), (1, 2), (2, 1)}


@pytest.mark.parametrize("qpu_id", [-1, 2, True, 1.5, "1"])
def test_build_intra_coupling_map_reuses_qpu_id_validation(qpu_id: object) -> None:
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )

    with pytest.raises(ValueError, match="qpu_id"):
        arch.build_intra_coupling_map(qpu_id)  # type: ignore[arg-type]


def test_architecture_accepts_integral_subclasses_for_structural_config() -> None:
    class FancyInt(int):
        pass

    cfg = MultiQPUConfig(
        n_qpus=FancyInt(2),
        compute_qubits_per_qpu=FancyInt(1),
        comm_qubits_per_qpu=FancyInt(1),
    )
    arch = MultiQPUArchitecture(cfg)

    assert arch.n_phys == 4
    assert arch.block_of_qpu(FancyInt(1)).compute == [2]
    assert arch.qpu_of_phys(FancyInt(3)) == 1


def _inter_coupling_edge_list(arch: MultiQPUArchitecture) -> list[tuple[int, int]]:
    """Return inter-QPU coupling edges as a list so duplicates stay visible."""
    return [
        (int(u), int(v)) for u, v in arch.build_interconnect_coupling_map().get_edges()
    ]


@pytest.mark.parametrize("comm_qubits_per_qpu", [1, 2, 3])
def test_ring_interconnect_never_links_a_single_qpu_to_itself(
    comm_qubits_per_qpu: int,
) -> None:
    """A one-QPU ring has no inter-QPU link, so comm ports must stay unwired.

    Wiring ``(a, (a + 1) % n_qpus)`` blindly would pair QPU 0 with itself and
    invent an intra-QPU link between two distinct comm ports.
    """
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=comm_qubits_per_qpu,
        intra_topology="line",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    assert _inter_coupling_edge_list(arch) == []
    assert arch.qpu_graph() == [[]]

    # The global map must expose only the declared line topology: comm ports that
    # sit more than one hop apart on the line must never be joined to each other.
    n_local = 1 + comm_qubits_per_qpu
    expected_line_edges = {
        edge for i in range(n_local - 1) for edge in ((i, i + 1), (i + 1, i))
    }
    assert set(arch.build_coupling_map().get_edges()) == expected_line_edges


@pytest.mark.parametrize("inter_topology", ["ring", "clos"])
def test_two_qpu_ring_emits_each_inter_link_exactly_once(inter_topology: str) -> None:
    """A two-QPU ring has a single undirected link, not one per direction.

    ``clos`` falls back to the same ring wiring when there are fewer than two
    comm ports per QPU, so both paths must avoid emitting duplicate edges.
    """
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        inter_topology=inter_topology,
    )
    arch = MultiQPUArchitecture(cfg)

    edges = _inter_coupling_edge_list(arch)
    assert sorted(edges) == [(1, 3), (3, 1)]
    assert len(edges) == len(set(edges))
    assert _qpu_comm_edge_pairs(arch) == {(0, 1)} == _expected_qpu_pairs(arch)


@pytest.mark.parametrize(
    "inter_topology",
    ["switch", "mesh", "ring", "degree_d", "clos", "fat_tree"],
)
@pytest.mark.parametrize("n_qpus", [1, 2, 3, 5])
@pytest.mark.parametrize("comm_qubits_per_qpu", [0, 1, 2])
def test_interconnect_edges_are_unique_and_match_the_qpu_graph(
    inter_topology: str, n_qpus: int, comm_qubits_per_qpu: int
) -> None:
    """Physical inter-QPU wiring must agree with the QPU-level network model.

    Every emitted edge has to join two *different* QPUs, appear exactly once per
    direction, and induce precisely the adjacency reported by ``qpu_graph()``.
    """
    cfg = MultiQPUConfig(
        n_qpus=n_qpus,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=comm_qubits_per_qpu,
        intra_topology="line",
        inter_topology=inter_topology,
        inter_degree=2,
    )
    arch = MultiQPUArchitecture(cfg)

    edges = _inter_coupling_edge_list(arch)
    assert len(edges) == len(set(edges))
    assert {(v, u) for u, v in edges} == set(edges)
    for u, v in edges:
        assert arch.qpu_of_phys(u) != arch.qpu_of_phys(v)

    assert _qpu_comm_edge_pairs(arch) == _expected_qpu_pairs(arch)

    global_edges = list(arch.build_coupling_map().get_edges())
    assert len(global_edges) == len(set(global_edges))


@pytest.mark.parametrize("hook", ["candidates", "availability"])
def test_custom_link_hooks_keep_network_paths_on_physical_interconnect(
    hook: str,
) -> None:
    from qiskit import QuantumCircuit

    from quport.config import LatencyModel
    from quport.schedule import estimate_topology_schedule_plan

    links = ((0, 1), (1, 2))

    class CustomCandidates(MultiQPUArchitecture):
        def _interconnect_links(self) -> Iterator[tuple[int, int, int | None]]:
            for first, second in links:
                yield first, second, None

    class CustomAvailability(MultiQPUArchitecture):
        def _available_interconnect_links(
            self, comms: Sequence[Sequence[int]]
        ) -> Iterator[tuple[int, int, int | None]]:
            for first, second, port in super()._available_interconnect_links(comms):
                if (first, second) in links:
                    yield first, second, port

    architecture = CustomCandidates if hook == "candidates" else CustomAvailability
    arch = architecture(
        MultiQPUConfig(
            n_qpus=4,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=1,
            inter_topology="switch",
        )
    )
    assert _qpu_comm_edge_pairs(arch) == set(links)
    assert arch.qpu_graph() == [[1], [0, 2], [1], []]
    paths = arch.qpu_shortest_paths()
    assert paths.path(0, 2) == [0, 1, 2]
    assert paths.path(0, 3) == []

    circuit = QuantumCircuit(arch.n_phys)
    circuit.cx(0, 2 * arch.block)
    circuit.cx(0, 3 * arch.block)
    plan = estimate_topology_schedule_plan(circuit, arch, LatencyModel())
    routed, disconnected = (
        round_ for layer in plan.layers for round_ in layer.remote_rounds
    )
    assert routed.link_utilization == (((0, 1), 1), ((1, 2), 1))
    assert disconnected.unschedulable_ops == 1
    assert disconnected.link_utilization == ()


@pytest.mark.parametrize(
    ("topology", "nominal_ports", "expected"),
    [
        ("switch", 2, {(1, 2), (1, 3), (2, 3)}),
        ("mesh", 2, {(1, 2), (1, 3), (2, 3)}),
        ("ring", 2, {(1, 2), (2, 3)}),
        ("degree_d", 2, {(1, 2), (2, 3)}),
        ("fat_tree", 2, {(2, 3)}),
        ("clos", 1, {(1, 2), (2, 3)}),
        ("clos", 2, {(2, 3)}),
    ],
)
def test_custom_port_ranges_define_realizable_interconnect_links(
    topology: str, nominal_ports: int, expected: set[tuple[int, int]]
) -> None:
    from qiskit import QuantumCircuit

    from quport.config import LatencyModel
    from quport.schedule import (
        audit_topology_schedule_plan,
        estimate_topology_schedule_plan,
    )

    class CustomPortArchitecture(MultiQPUArchitecture):
        def _block_ranges(self, qpu_id: int) -> tuple[range, range]:
            compute, comm = super()._block_ranges(qpu_id)
            split = comm.stop - (0, 1, 2, 2)[qpu_id]
            return range(compute.start, split), range(split, comm.stop)

    arch = CustomPortArchitecture(
        MultiQPUConfig(
            n_qpus=4,
            compute_qubits_per_qpu=2,
            comm_qubits_per_qpu=nominal_ports,
            inter_topology=topology,
            inter_degree=2,
        )
    )
    assert _qpu_comm_edge_pairs(arch) == _expected_qpu_pairs(arch) == expected

    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 2 * arch.block)
    model = LatencyModel()
    plan = estimate_topology_schedule_plan(mapped, arch, model)
    (layer,) = plan.layers
    (round_trace,) = layer.remote_rounds
    assert round_trace.unschedulable_ops == 1
    assert audit_topology_schedule_plan(plan, arch, model, mapped) == ()


@pytest.mark.parametrize(
    ("topology", "links"),
    [
        ("switch", {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)}),
        ("mesh", {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)}),
        ("ring", {(0, 1), (0, 3), (1, 2), (2, 3)}),
        ("degree_d", {(0, 1), (0, 3), (1, 2), (2, 3)}),
        ("clos", {(0, 1), (0, 3), (1, 2), (2, 3)}),
        ("fat_tree", {(0, 1), (0, 2), (2, 3)}),
    ],
)
@pytest.mark.parametrize("portless_first_qpu", [False, True])
def test_custom_port_ranges_enable_links_with_zero_nominal_ports(
    topology: InterTopology,
    links: set[tuple[int, int]],
    portless_first_qpu: bool,
) -> None:
    class CustomPorts(MultiQPUArchitecture):
        def _block_ranges(self, qpu_id: int) -> tuple[range, range]:
            compute, comm = super()._block_ranges(qpu_id)
            if not qpu_id and portless_first_qpu:
                return compute, comm
            split = compute.stop - 1
            return range(compute.start, split), range(split, compute.stop)

    cfg = MultiQPUConfig(
        n_qpus=4,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        inter_topology=topology,
        inter_degree=2,
    )
    arch = CustomPorts(cfg)
    expected = {pair for pair in links if not portless_first_qpu or 0 not in pair}
    ports = [0 if portless_first_qpu else 1, 1, 1, 1]
    physical_links = {(2 * a + 1, 2 * b + 1) for a, b in expected}

    assert arch._communication_port_counts() == ports
    assert _expected_qpu_pairs(arch) == expected
    assert _undirected_comm_phys_edges(arch) == physical_links
    assert MultiQPUArchitecture(cfg).qpu_graph() == [[], [], [], []]


@pytest.mark.parametrize(
    ("ports", "message"),
    [
        ([4], "physical qubit index out of range"),
        ([3], "belongs to QPU 1, expected QPU 0"),
        ([1, 1], "reuses a physical qubit"),
    ],
)
def test_architecture_rejects_invalid_custom_communication_positions(
    ports: list[int], message: str
) -> None:
    class CustomArchitecture(MultiQPUArchitecture):
        def block_of_qpu(self, qpu_id: int) -> QPUBlock:
            if qpu_id == 0:
                return QPUBlock(compute=[0], comm=ports)
            return super().block_of_qpu(qpu_id)

    arch = CustomArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    for build in (
        arch.qpu_graph,
        arch._communication_port_counts,
        arch.build_interconnect_coupling_map,
        arch.build_coupling_map,
        lambda: arch.build_intra_coupling_map(0),
    ):
        with pytest.raises(ValueError, match=message):
            build()


def test_architecture_validates_custom_owners_with_default_blocks() -> None:
    class CustomOwnerArchitecture(MultiQPUArchitecture):
        def qpu_of_phys(self, physical: int) -> int:
            return 1 if physical == 1 else super().qpu_of_phys(physical)

    arch = CustomOwnerArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )

    for build in (
        arch.qpu_graph,
        arch._communication_port_counts,
        arch.build_interconnect_coupling_map,
        arch.build_coupling_map,
        lambda: arch.build_intra_coupling_map(0),
    ):
        with pytest.raises(ValueError, match="physical qubit 1 belongs to QPU 1"):
            build()


@pytest.mark.parametrize(
    ("compute", "message"),
    [
        ([4], "physical qubit index out of range"),
        ([1], "reuses a physical qubit"),
    ],
)
def test_intra_coupling_rejects_invalid_custom_compute_positions(
    compute: list[int], message: str
) -> None:
    class CustomArchitecture(MultiQPUArchitecture):
        def block_of_qpu(self, qpu_id: int) -> QPUBlock:
            if qpu_id == 0:
                return QPUBlock(compute=compute, comm=[1])
            return super().block_of_qpu(qpu_id)

    arch = CustomArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    assert arch.qpu_graph() == [[1], [0]]
    assert arch._communication_port_counts() == [1, 1]
    with pytest.raises(ValueError, match=message):
        arch.build_coupling_map()
    with pytest.raises(ValueError, match=message):
        arch.build_intra_coupling_map(0)


@pytest.mark.parametrize("custom_owner", [False, True])
def test_custom_qpu_graph_keeps_large_strided_port_ranges_sparse(
    custom_owner: bool,
) -> None:
    class CustomArchitecture(MultiQPUArchitecture):
        def _block_ranges(self, qpu_id: int) -> tuple[range, range]:
            compute, ports = super()._block_ranges(qpu_id)
            return compute, ports[::-2]

    class CustomOwnerArchitecture(CustomArchitecture):
        def qpu_of_phys(self, physical: int) -> int:
            return super().qpu_of_phys(physical)

    slots = 2**70
    architecture = CustomOwnerArchitecture if custom_owner else CustomArchitecture
    arch = architecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=slots)
    )

    assert arch.qpu_graph() == [[1], [0]]
    assert arch._communication_port_counts() == [slots // 2, slots // 2]


def test_custom_qpu_graph_validates_owner_of_a_dedicated_interior_port() -> None:
    class CustomArchitecture(MultiQPUArchitecture):
        def _block_ranges(self, qpu_id: int) -> tuple[range, range]:
            return super()._block_ranges(qpu_id)

        def qpu_of_phys(self, physical: int) -> int:
            return 1 if physical == 2 else super().qpu_of_phys(physical)

    arch = CustomArchitecture(
        MultiQPUConfig(
            n_qpus=3,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=4,
            inter_topology="clos",
        )
    )

    with pytest.raises(ValueError, match="physical qubit 2 belongs to QPU 1"):
        arch.qpu_graph()


def test_qpu_shortest_paths_rejects_a_graph_with_extra_qpus() -> None:
    class CustomGraphArchitecture(MultiQPUArchitecture):
        def qpu_graph(self) -> list[list[int]]:
            return [[2], [2], [0, 1]]

    arch = CustomGraphArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )

    with pytest.raises(ValueError, match="QPU graph has 3 rows for 2 configured QPUs"):
        arch.qpu_shortest_paths()


@pytest.mark.parametrize("include_adjacency", [False, True])
def test_schedulers_use_exact_ticks_with_custom_numpy_distances(
    include_adjacency: bool,
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit

    from quport.config import LatencyModel
    from quport.network import QpuShortestPaths
    from quport.schedule import (
        audit_entanglement_schedule,
        audit_topology_schedule_plan,
        estimate_entanglement_schedule,
        estimate_topology_schedule_plan,
    )

    class NumpyDistances(MultiQPUArchitecture):
        def qpu_shortest_paths(self) -> QpuShortestPaths:
            paths = super().qpu_shortest_paths()
            return QpuShortestPaths(
                [[np.int64(distance) for distance in row] for row in paths.dist],
                paths.next_hop,
                paths.adj if include_adjacency else None,
            )

    cfg = MultiQPUConfig(
        n_qpus=4,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
    )
    standard = MultiQPUArchitecture(cfg)
    custom = NumpyDistances(cfg)
    circuit = QuantumCircuit(standard.n_phys)
    circuit.h(0)
    circuit.cx(0, 2 * standard.block)
    model = LatencyModel()

    topology = estimate_topology_schedule_plan(circuit, standard, model)
    entanglement = estimate_entanglement_schedule(circuit, standard, model)
    assert estimate_topology_schedule_plan(circuit, custom, model) == topology
    assert estimate_entanglement_schedule(circuit, custom, model) == entanglement
    assert audit_topology_schedule_plan(topology, custom, model, circuit) == ()
    assert audit_entanglement_schedule(entanglement, circuit, custom, model) == ()


@pytest.mark.parametrize("intra_topology", ["clique", "line", "ring", "grid2d"])
@pytest.mark.parametrize("inter_topology", ["switch", "ring", "degree_d", "fat_tree"])
def test_intra_coupling_map_contains_only_its_own_qpu_block(
    intra_topology: str, inter_topology: str
) -> None:
    """Distributed compilation routes on these maps, so they must be QPU-local.

    `compile_distributed` hands each QPU's map to SABRE precisely so routing can
    never SWAP across an inter-QPU link.  Any edge leaking in from another block,
    or from the interconnect, would silently void that guarantee.
    """
    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=2,
        intra_topology=intra_topology,
        inter_topology=inter_topology,
        inter_degree=2,
    )
    arch = MultiQPUArchitecture(cfg)

    for qpu_id in range(cfg.n_qpus):
        block = arch.block_of_qpu(qpu_id)
        own = set(block.compute + block.comm)
        coupling = arch.build_intra_coupling_map(qpu_id)

        # The identity layout used by compile_distributed needs every physical
        # qubit present, including those belonging to other QPUs.
        assert coupling.size() == arch.n_phys

        edges = [(int(u), int(v)) for u, v in coupling.get_edges()]
        assert len(edges) == len(set(edges))
        for u, v in edges:
            assert u in own and v in own, f"QPU {qpu_id} map leaks edge {(u, v)}"
            assert arch.qpu_of_phys(u) == arch.qpu_of_phys(v) == qpu_id

        # It must be exactly this block's intra edges - nothing missing either.
        assert set(edges) == set(arch._intra_edges(block))


def test_intra_coupling_maps_never_share_an_edge_across_qpus() -> None:
    cfg = MultiQPUConfig(
        n_qpus=4,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology="clique",
        inter_topology="switch",
    )
    arch = MultiQPUArchitecture(cfg)

    seen: set[tuple[int, int]] = set()
    for qpu_id in range(cfg.n_qpus):
        edges = {
            (int(u), int(v))
            for u, v in arch.build_intra_coupling_map(qpu_id).get_edges()
        }
        assert not (edges & seen)
        seen |= edges

    # Together the per-QPU maps reconstruct exactly the global map minus the
    # interconnect, so no intra edge is lost and no inter edge is included.
    global_edges = {(int(u), int(v)) for u, v in arch.build_coupling_map().get_edges()}
    inter_edges = {(int(u), int(v)) for u, v in arch._inter_edges()}
    assert seen == global_edges - inter_edges


def test_intra_ring_does_not_duplicate_the_link_of_a_two_qubit_qpu() -> None:
    """A two-qubit ring is a single link, not a cycle.

    Closing the cycle unconditionally would re-add the path's only edge and emit
    a duplicate physical link.
    """
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        intra_topology="ring",
        inter_topology="switch",
    )
    arch = MultiQPUArchitecture(cfg)

    edges = arch._intra_edges(arch.block_of_qpu(0))
    assert sorted(edges) == [(0, 1), (1, 0)]
    assert len(edges) == len(set(edges))

    global_edges = list(arch.build_coupling_map().get_edges())
    assert len(global_edges) == len(set(global_edges)) == 2


def test_all_blocks_returns_every_qpu_block_in_order() -> None:
    """`all_blocks` is exported but was never called by the suite.

    It must agree with `block_of_qpu` for every QPU, including the last one.
    """
    cfg = MultiQPUConfig(
        n_qpus=4,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=2,
        intra_topology="clique",
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    blocks = arch.all_blocks()

    assert len(blocks) == cfg.n_qpus
    assert blocks == [arch.block_of_qpu(i) for i in range(cfg.n_qpus)]

    covered = [phys for block in blocks for phys in (*block.compute, *block.comm)]
    assert sorted(covered) == list(range(arch.n_phys))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"intra_topology": "grid2d", "grid_rows": 0}, "grid_rows must be positive"),
        (
            {"intra_topology": "grid2d", "grid_rows": 1, "grid_cols": 1},
            r"grid_rows \* grid_cols must cover",
        ),
        (
            {"inter_topology": "degree_d", "inter_degree": 2.5},
            "inter_degree must be an integer",
        ),
    ],
)
def test_validate_architecture_config_checks_what_the_build_reads(
    overrides: dict[str, object], match: str
) -> None:
    """It promises a buildable architecture, so it runs the build-time checks."""
    from quport.architecture import validate_architecture_config

    cfg = MultiQPUConfig(
        n_qpus=4, compute_qubits_per_qpu=4, comm_qubits_per_qpu=1, **overrides  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match=match):
        validate_architecture_config(cfg)


def test_validate_architecture_config_ignores_fields_a_topology_never_reads() -> None:
    from quport.architecture import validate_architecture_config

    for overrides in (
        {"intra_topology": "line", "grid_rows": 0},
        {"inter_topology": "switch", "inter_degree": 2.5},
        {"inter_topology": "degree_d", "inter_degree": -3},  # clamped by design
    ):
        validate_architecture_config(MultiQPUConfig(**overrides))  # type: ignore[arg-type]
