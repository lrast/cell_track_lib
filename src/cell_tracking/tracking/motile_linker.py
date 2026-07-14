"""ILP-based linker using `motile` (Funke lab).

Named in `notes/pipeline_basis.md` as conceptually similar to Ultrack's
linking step and a good point of comparison for it. Unlike the greedy/LAP
linkers, `motile` builds one *candidate* graph (every geometrically plausible
edge) and solves a single global integer program that jointly picks which
nodes/edges to keep, trading off edge proximity against the cost of starting,
ending, or splitting a track.
"""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

from cell_tracking.tracking.base import LINKERS, Linker
from cell_tracking.types import EDGE_COLUMNS, NODE_COLUMNS, Detections, SegmentationHypotheses, TrackingGraph

_INSTALL_HINT = "MotileLinker requires `motile`. Install with `pip install motile`."


@dataclass
class MotileLinkerConfig:
    max_link_dist_um: float = 11.0  # candidate edges beyond this are never considered
    appear_cost: float = 1.0  # penalty for a track starting after frame 0
    disappear_cost: float = 1.0  # penalty for a track ending before the last frame
    node_keep_bonus: float = 0.5  # reward (cost reduction) for keeping a detection at all
    detect_divisions: bool = False
    division_cost: float = 2.0  # penalty per division; only applied if detect_divisions
    solver_timeout_s: float = 30.0
    keep_unselected_nodes: bool = False  # if True, keep detections the solver dropped


@LINKERS.register("motile")
class MotileLinker(Linker):
    """Global ILP linker: builds a candidate graph, then solves for the optimal subset."""

    def __init__(self, config: MotileLinkerConfig | None = None, **overrides) -> None:
        self.config = config or MotileLinkerConfig(**overrides)

    def link(
        self,
        hypotheses: SegmentationHypotheses,
        *,
        scale_zyx: np.ndarray,
        volumes_by_frame: list[np.ndarray] | None = None,
    ) -> TrackingGraph:
        detections_by_frame = self.primary_detections(hypotheses)
        try:
            import motile
            from motile import constraints, costs
            from motile.variables import EdgeSelected, NodeSelected
        except ImportError as exc:
            raise ImportError(_INSTALL_HINT) from exc

        cfg = self.config
        candidate_graph = _build_candidate_graph(detections_by_frame, scale_zyx, cfg.max_link_dist_um)

        track_graph = motile.TrackGraph(candidate_graph, frame_attribute="t")
        solver = motile.Solver(track_graph)
        solver.add_cost(costs.NodeSelection(constant=-cfg.node_keep_bonus))
        solver.add_cost(costs.EdgeSelection(weight=-1.0, attribute="proximity"))
        solver.add_cost(costs.Appear(constant=cfg.appear_cost))
        solver.add_cost(costs.Disappear(constant=cfg.disappear_cost))
        solver.add_constraint(constraints.MaxParents(1))
        if cfg.detect_divisions:
            solver.add_constraint(constraints.MaxChildren(2))
            solver.add_cost(costs.Split(constant=cfg.division_cost))
        else:
            solver.add_constraint(constraints.MaxChildren(1))

        solution = solver.solve(timeout=cfg.solver_timeout_s)
        node_selected = solver.get_variables(NodeSelected)
        edge_selected = solver.get_variables(EdgeSelected)

        selected_nodes = {n for n in candidate_graph.nodes if solution[node_selected[n]] > 0.5}
        selected_edges = [
            (u, v) for u, v in candidate_graph.edges if solution[edge_selected[(u, v)]] > 0.5
        ]

        kept_nodes = candidate_graph.nodes if cfg.keep_unselected_nodes else selected_nodes
        nodes = pd.DataFrame(
            [
                {
                    "node_id": n,
                    "t": candidate_graph.nodes[n]["t"],
                    "z": candidate_graph.nodes[n]["z"],
                    "y": candidate_graph.nodes[n]["y"],
                    "x": candidate_graph.nodes[n]["x"],
                    "score": candidate_graph.nodes[n]["score"],
                }
                for n in kept_nodes
            ],
            columns=NODE_COLUMNS,
        )
        edges = pd.DataFrame(selected_edges, columns=EDGE_COLUMNS)
        return TrackingGraph(nodes=nodes, edges=edges)


def _build_candidate_graph(
    detections_by_frame: list[Detections], scale_zyx: np.ndarray, max_dist_um: float
) -> nx.DiGraph:
    """All detections as nodes, with an edge for every pair in consecutive frames
    within `max_dist_um`, weighted by how much closer than the gate they are."""
    graph = nx.DiGraph()
    ids_by_frame: list[np.ndarray] = []
    next_id = 0
    for t, det in enumerate(detections_by_frame):
        ids = np.arange(next_id, next_id + len(det))
        next_id += len(det)
        for node_id, pos, score in zip(ids, det.positions, det.scores):
            graph.add_node(int(node_id), t=t, z=pos[0], y=pos[1], x=pos[2], score=float(score))
        ids_by_frame.append(ids)

    for t in range(len(detections_by_frame) - 1):
        prev_ids, curr_ids = ids_by_frame[t], ids_by_frame[t + 1]
        if len(prev_ids) == 0 or len(curr_ids) == 0:
            continue
        prev_physical = detections_by_frame[t].positions * scale_zyx
        curr_physical = detections_by_frame[t + 1].positions * scale_zyx
        distances = np.sqrt(((prev_physical[:, None] - curr_physical[None]) ** 2).sum(-1))
        for i, pid in enumerate(prev_ids):
            for j, cid in enumerate(curr_ids):
                if distances[i, j] <= max_dist_um:
                    graph.add_edge(int(pid), int(cid), proximity=float(max_dist_um - distances[i, j]))
    return graph
