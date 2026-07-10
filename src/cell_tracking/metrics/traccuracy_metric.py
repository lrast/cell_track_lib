"""Wraps `traccuracy`'s standard metric panel (CHOTA, Node/Edge F1, Division).

This is the same panel the Kaggle baseline validated against, and per
`notes/pipeline_basis.md` it is a widely-used reference for scoring
segmentation+tracking jointly — a stronger sanity check than `ProxyF1Metric`
before trusting a leaderboard submission.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from cell_tracking.metrics.base import METRICS, Metric
from cell_tracking.types import TrackingGraph

_INSTALL_HINT = "TraccuracyMetric requires `traccuracy`. Install with `pip install traccuracy`."


@dataclass
class TraccuracyConfig:
    match_radius_um: float = 7.0
    metric_names: list[str] = field(
        default_factory=lambda: ["basic", "track_overlap", "division", "chota"]
    )


@METRICS.register("traccuracy")
class TraccuracyMetric(Metric):
    """CHOTA + BasicMetrics (node/edge F1) + TrackOverlapMetrics + DivisionMetrics."""

    def __init__(self, config: TraccuracyConfig | None = None, **overrides) -> None:
        self.config = config or TraccuracyConfig(**overrides)

    def score(
        self, predicted: TrackingGraph, ground_truth: TrackingGraph, *, scale_zyx: np.ndarray
    ) -> dict[str, float]:
        try:
            from traccuracy import TrackingGraph as TraccuracyTrackingGraph
            from traccuracy import run_metrics
            from traccuracy.matchers import PointMatcher
            from traccuracy.metrics import BasicMetrics, CHOTAMetric, DivisionMetrics, TrackOverlapMetrics
        except ImportError as exc:
            raise ImportError(_INSTALL_HINT) from exc

        available_metrics = {
            "basic": BasicMetrics,
            "track_overlap": TrackOverlapMetrics,
            "division": DivisionMetrics,
            "chota": CHOTAMetric,
        }
        metrics = [available_metrics[name]() for name in self.config.metric_names]

        matcher = PointMatcher(threshold=self.config.match_radius_um, scale_factor=tuple(scale_zyx))
        results, _matched = run_metrics(
            gt_data=_to_traccuracy_graph(ground_truth, TraccuracyTrackingGraph),
            pred_data=_to_traccuracy_graph(predicted, TraccuracyTrackingGraph),
            matcher=matcher,
            metrics=metrics,
        )
        return _flatten(results)


def _to_traccuracy_graph(graph: TrackingGraph, traccuracy_graph_cls):
    nx_graph = nx.DiGraph()
    for row in graph.nodes.itertuples(index=False):
        nx_graph.add_node(int(row.node_id), t=int(row.t), z=float(row.z), y=float(row.y), x=float(row.x))
    for row in graph.edges.itertuples(index=False):
        if nx_graph.has_node(row.source_id) and nx_graph.has_node(row.target_id):
            nx_graph.add_edge(int(row.source_id), int(row.target_id))
    return traccuracy_graph_cls(nx_graph, frame_key="t", location_keys=("z", "y", "x"))


def _flatten(results, prefix: str = "") -> dict[str, float]:
    """Recursively flatten traccuracy's (possibly nested) per-metric result dicts."""
    flat: dict[str, float] = {}
    if isinstance(results, dict):
        for key, value in results.items():
            flat.update(_flatten(value, f"{prefix}{key}."))
    elif isinstance(results, (list, tuple)):
        for value in results:
            flat.update(_flatten(value, prefix))
    else:
        flat[prefix.rstrip(".")] = results
    return flat
