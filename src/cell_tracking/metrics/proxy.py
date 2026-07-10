"""Dependency-free proxy metric.

A port of the Kaggle baseline's `proxy_score`: per-frame point matching within
a physical radius gives node precision/recall/F1, then matched node ids let
edges and divisions be scored the same way. It approximates the host's actual
metric well enough to rank pipeline configurations without installing
`traccuracy` or `py-ctcmetrics`, which makes it a good always-available
default and quick sanity check while iterating.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from cell_tracking.metrics.base import METRICS, Metric
from cell_tracking.types import TrackingGraph


@dataclass
class ProxyF1Config:
    match_radius_um: float = 7.0
    node_weight: float = 0.5
    edge_weight: float = 0.4
    division_weight: float = 0.1


@METRICS.register("proxy")
class ProxyF1Metric(Metric):
    """Weighted node-F1 / edge-F1 / division-F1 combination, in physical units."""

    def __init__(self, config: ProxyF1Config | None = None, **overrides) -> None:
        self.config = config or ProxyF1Config(**overrides)

    def score(
        self, predicted: TrackingGraph, ground_truth: TrackingGraph, *, scale_zyx: np.ndarray
    ) -> dict[str, float]:
        cfg = self.config
        pred_to_gt = _match_nodes(predicted.nodes, ground_truth.nodes, cfg.match_radius_um, scale_zyx)

        true_positive = len(pred_to_gt)
        false_positive = len(predicted.nodes) - true_positive
        false_negative = len(ground_truth.nodes) - true_positive
        node_precision = true_positive / max(true_positive + false_positive, 1)
        node_recall = true_positive / max(true_positive + false_negative, 1)
        node_f1 = _f1(node_precision, node_recall)

        gt_edge_set = set(map(tuple, ground_truth.edges[["source_id", "target_id"]].astype(int).values))
        pred_edges_in_gt_space = {
            (pred_to_gt[s], pred_to_gt[t])
            for s, t in predicted.edges[["source_id", "target_id"]].astype(int).values
            if s in pred_to_gt and t in pred_to_gt
        }
        edge_true_positive = len(pred_edges_in_gt_space & gt_edge_set)
        edge_precision = edge_true_positive / max(len(pred_edges_in_gt_space), 1)
        edge_recall = edge_true_positive / max(len(gt_edge_set), 1)
        edge_f1 = _f1(edge_precision, edge_recall)

        gt_divisions = ground_truth.division_node_ids
        pred_divisions = {pred_to_gt[n] for n in predicted.division_node_ids if n in pred_to_gt}
        if gt_divisions or pred_divisions:
            division_true_positive = len(pred_divisions & gt_divisions)
            division_precision = division_true_positive / max(len(pred_divisions), 1)
            division_recall = division_true_positive / max(len(gt_divisions), 1)
            division_f1 = _f1(division_precision, division_recall)
        else:
            division_f1 = 1.0  # neither predicted nor GT has divisions: trivially correct

        score = cfg.node_weight * node_f1 + cfg.edge_weight * edge_f1 + cfg.division_weight * division_f1

        return {
            "proxy_score": round(score, 4),
            "node_precision": round(node_precision, 4),
            "node_recall": round(node_recall, 4),
            "node_f1": round(node_f1, 4),
            "edge_precision": round(edge_precision, 4),
            "edge_recall": round(edge_recall, 4),
            "edge_f1": round(edge_f1, 4),
            "division_f1": round(division_f1, 4),
            "pred_nodes": len(predicted.nodes),
            "gt_nodes": len(ground_truth.nodes),
        }


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / max(precision + recall, 1e-9)


def _match_nodes(pred_nodes, gt_nodes, radius_um: float, scale_zyx: np.ndarray) -> dict[int, int]:
    """Per-frame Hungarian point matching within `radius_um`; returns `{pred_id: gt_id}`."""
    pred_to_gt: dict[int, int] = {}
    big = 1e6
    shared_frames = sorted(set(pred_nodes.t) & set(gt_nodes.t))
    for t in shared_frames:
        p = pred_nodes[pred_nodes.t == t].reset_index(drop=True)
        g = gt_nodes[gt_nodes.t == t].reset_index(drop=True)
        if len(p) == 0 or len(g) == 0:
            continue
        physical_p = p[["z", "y", "x"]].values * scale_zyx
        physical_g = g[["z", "y", "x"]].values * scale_zyx
        distance = np.sqrt(((physical_p[:, None] - physical_g[None]) ** 2).sum(2))
        cost = np.where(distance <= radius_um, distance, big)
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols):
            if cost[r, c] < big:
                pred_to_gt[int(p.loc[r, "node_id"])] = int(g.loc[c, "node_id"])
    return pred_to_gt
