"""Two-pass, physically-gated Hungarian linker.

A direct port of the linking stage from the Kaggle "Biohub Cell Tracking -
Classical Baseline" notebook: a tight-then-full-gate Hungarian (linear
assignment) match between consecutive frames, with optional constant-velocity
motion prediction and a conservative division heuristic. It only needs scipy,
so — like the classical blob detector — it is always available as the
pipeline's default linker.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from cell_tracking.tracking.base import LINKERS, Linker
from cell_tracking.types import EDGE_COLUMNS, NODE_COLUMNS, Detections, SegmentationHypotheses, TrackingGraph

_GREEDY_FALLBACK_THRESHOLD = 4_000_000  # switch off exact LAP above this cost-matrix size


@dataclass
class HungarianLinkerConfig:
    max_link_dist_um: float = 11.0  # hard gate: never link farther than this in the full pass
    tight_gate_um: float = 7.0  # first pass: prefer close matches, leaving hard cases for pass 2
    use_motion: bool = True  # predict next position via constant frame-to-frame velocity
    detect_divisions: bool = False  # off by default: rare mitoses, and false positives hurt scoring
    division_parent_dist_um: float = 9.0
    division_sister_dist_um: float = 9.0
    division_min_count_gain: int = 1  # only look for divisions if the cell count grew
    prune_isolated_nodes: bool = True  # drop detections with no edge at all (likely false positives)
    keep_strong_isolated_quantile: float = 0.0  # keep isolated nodes scoring above this score quantile


@LINKERS.register("hungarian")
class HungarianLinker(Linker):
    """Frame-to-frame Hungarian matching, gated and motion-aware."""

    def __init__(self, config: HungarianLinkerConfig | None = None, **overrides) -> None:
        self.config = config or HungarianLinkerConfig(**overrides)

    def link(
        self,
        hypotheses: SegmentationHypotheses,
        *,
        scale_zyx: np.ndarray,
        volumes_by_frame: list[np.ndarray] | None = None,
    ) -> TrackingGraph:
        detections_by_frame = self.primary_detections(hypotheses)
        cfg = self.config
        node_rows: list[dict] = []
        edge_rows: list[dict] = []
        node_scores: dict[int, float] = {}

        prev_ids = np.zeros(0, dtype=int)
        prev_positions = np.zeros((0, 3))
        prev_velocity: np.ndarray | None = None
        next_id = 0

        for t, det in enumerate(detections_by_frame):
            curr_ids = np.arange(next_id, next_id + len(det))
            next_id += len(det)
            for node_id, pos, score in zip(curr_ids, det.positions, det.scores):
                node_rows.append(
                    {"node_id": int(node_id), "t": t, "z": pos[0], "y": pos[1], "x": pos[2], "score": score}
                )
                node_scores[int(node_id)] = float(score)

            if t > 0 and len(prev_positions) and len(det):
                links = _hungarian_link(prev_positions, det.positions, cfg, scale_zyx, prev_velocity)
                if cfg.detect_divisions:
                    links += _detect_divisions(prev_positions, det.positions, links, cfg, scale_zyx)

                velocity_by_prev = np.zeros((len(prev_positions), 3))
                for p, c in links:
                    edge_rows.append({"source_id": int(prev_ids[p]), "target_id": int(curr_ids[c])})
                    velocity_by_prev[p] = (det.positions[c] - prev_positions[p]) * scale_zyx

                next_velocity = np.zeros((len(det), 3))
                for p, c in links:
                    next_velocity[c] = velocity_by_prev[p]
                prev_velocity = next_velocity
            else:
                prev_velocity = None

            prev_ids, prev_positions = curr_ids, det.positions

        nodes = pd.DataFrame(node_rows, columns=NODE_COLUMNS)
        edges = pd.DataFrame(edge_rows, columns=EDGE_COLUMNS)

        if cfg.prune_isolated_nodes and len(edges):
            used = set(edges.source_id) | set(edges.target_id)
            if cfg.keep_strong_isolated_quantile > 0 and node_scores:
                floor = np.quantile(list(node_scores.values()), cfg.keep_strong_isolated_quantile)
                used |= {i for i, s in node_scores.items() if s >= floor}
            nodes = nodes[nodes.node_id.isin(used)].reset_index(drop=True)

        return TrackingGraph(nodes=nodes, edges=edges)


def _hungarian_link(
    prev_positions: np.ndarray,
    curr_positions: np.ndarray,
    cfg: HungarianLinkerConfig,
    scale_zyx: np.ndarray,
    prev_velocity: np.ndarray | None,
) -> list[tuple[int, int]]:
    """Two-pass Hungarian match: a tight gate first, then a full gate for leftovers.

    The tight pass kills "steals" where a single global assignment would
    commit a cell to a distant, wrong match; the second pass mops up the few
    genuinely fast-moving cells at the full distance gate.
    """
    physical_prev = prev_positions * scale_zyx[None, :]
    physical_curr = curr_positions * scale_zyx[None, :]
    predicted = physical_prev + (0.5 * prev_velocity if (cfg.use_motion and prev_velocity is not None) else 0.0)

    n_prev, n_curr = len(physical_prev), len(physical_curr)
    big = 1e9

    if n_prev * n_curr > _GREEDY_FALLBACK_THRESHOLD:
        return _greedy_link(physical_prev, physical_curr, cfg.max_link_dist_um)

    def hungarian_pass(prev_idx: np.ndarray, curr_idx: np.ndarray, gate: float) -> list[tuple[int, int]]:
        if len(prev_idx) == 0 or len(curr_idx) == 0:
            return []
        raw_dist = np.sqrt(((physical_prev[prev_idx][:, None] - physical_curr[curr_idx][None]) ** 2).sum(2))
        pred_dist = np.sqrt(((predicted[prev_idx][:, None] - physical_curr[curr_idx][None]) ** 2).sum(2))
        cost = np.where(raw_dist > gate, big, pred_dist)
        rows, cols = linear_sum_assignment(cost)
        return [(int(prev_idx[r]), int(curr_idx[c])) for r, c in zip(rows, cols) if cost[r, c] < big]

    tight_gate = min(cfg.tight_gate_um, cfg.max_link_dist_um)
    links = hungarian_pass(np.arange(n_prev), np.arange(n_curr), tight_gate)

    matched_prev = {p for p, _ in links}
    matched_curr = {c for _, c in links}
    leftover_prev = np.array([i for i in range(n_prev) if i not in matched_prev], dtype=int)
    leftover_curr = np.array([i for i in range(n_curr) if i not in matched_curr], dtype=int)
    links += hungarian_pass(leftover_prev, leftover_curr, cfg.max_link_dist_um)
    return links


def _greedy_link(
    physical_prev: np.ndarray, physical_curr: np.ndarray, max_dist_um: float
) -> list[tuple[int, int]]:
    """Nearest-neighbor fallback for pathologically dense frames, where the exact
    Hungarian cost matrix would be too large to build."""
    tree = cKDTree(physical_curr)
    candidates = []
    for i, p in enumerate(physical_prev):
        for j in tree.query_ball_point(p, r=max_dist_um):
            candidates.append((float(np.linalg.norm(p - physical_curr[j])), i, int(j)))
    candidates.sort()
    used_prev, used_curr, links = set(), set(), []
    for _dist, i, j in candidates:
        if i in used_prev or j in used_curr:
            continue
        used_prev.add(i)
        used_curr.add(j)
        links.append((i, j))
    return links


def _detect_divisions(
    prev_positions: np.ndarray,
    curr_positions: np.ndarray,
    links: list[tuple[int, int]],
    cfg: HungarianLinkerConfig,
    scale_zyx: np.ndarray,
) -> list[tuple[int, int]]:
    """Conservative mitosis heuristic: an unmatched current cell close to a parent
    that already has a matched daughter, and close to that daughter too, is a
    second daughter from a division."""
    if not cfg.detect_divisions or len(curr_positions) - len(prev_positions) < cfg.division_min_count_gain:
        return []

    physical_prev = prev_positions * scale_zyx[None, :]
    physical_curr = curr_positions * scale_zyx[None, :]
    matched_curr = {c for _, c in links}
    parent_of_curr = {c: p for p, c in links}
    unmatched_curr = [j for j in range(len(curr_positions)) if j not in matched_curr]
    if not unmatched_curr:
        return []

    parent_tree = cKDTree(physical_prev)
    extra_links = []
    for j in unmatched_curr:
        dist, parent = parent_tree.query(physical_curr[j], k=1)
        if dist > cfg.division_parent_dist_um:
            continue
        sisters = [c for c, p in parent_of_curr.items() if p == parent]
        if not sisters:
            continue
        nearest_sister = min(sisters, key=lambda c: np.linalg.norm(physical_curr[c] - physical_curr[j]))
        if np.linalg.norm(physical_curr[nearest_sister] - physical_curr[j]) <= cfg.division_sister_dist_um:
            extra_links.append((int(parent), int(j)))
    return extra_links
