"""Wraps `py-ctcmetrics`, an implementation of the Cell Tracking Challenge
(CTC) SEG/TRA/DET metrics that `notes/pipeline_basis.md` calls "the de facto
standard" for scoring segmentation+tracking jointly.

`py-ctcmetrics` operates on the CTC's on-disk format: one label-mask TIFF per
frame plus a `L B E P` track lineage file, for both ground truth and result.
Since this dataset's ground truth is **point** annotations (nucleus
centroids), not real segmentation masks, this metric rasterizes both the
predicted and ground-truth points into small synthetic "ball" masks of a
configurable radius before handing them to `py-ctcmetrics`. That makes
DET/TRA meaningful (they only need blobs to overlap near their centers) but
SEG is not requested by default, since it would compare synthetic ball shapes
rather than real cell boundaries.
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np

from cell_tracking.metrics.base import METRICS, Metric
from cell_tracking.types import TrackingGraph

_INSTALL_HINT = "CTCMetric requires `py-ctcmetrics`. Install with `pip install py-ctcmetrics`."


@dataclass
class CTCConfig:
    # Uppercase names, per `ctc_metrics.metrics.ALL_METRICS` (e.g. "DET", "TRA", "SEG", "CHOTA", ...).
    metric_names: list[str] = field(default_factory=lambda: ["DET", "TRA"])
    mask_radius_vox: float = 3.0  # radius of the synthetic ball drawn at each point


@METRICS.register("ctc")
class CTCMetric(Metric):
    """CTC DET/TRA (and, if requested, SEG) via `py-ctcmetrics`."""

    def __init__(self, config: CTCConfig | None = None, **overrides) -> None:
        self.config = config or CTCConfig(**overrides)

    def score(
        self, predicted: TrackingGraph, ground_truth: TrackingGraph, *, scale_zyx: np.ndarray
    ) -> dict[str, float]:
        try:
            import tifffile
            from ctc_metrics import evaluate_sequence
        except ImportError as exc:
            raise ImportError(_INSTALL_HINT) from exc

        with tempfile.TemporaryDirectory(prefix="cell_tracking_ctc_") as tmp:
            tmp_dir = Path(tmp)
            gt_dir, res_dir = tmp_dir / "gt", tmp_dir / "res"
            (gt_dir / "TRA").mkdir(parents=True)
            res_dir.mkdir()

            shape, frames = _shared_canvas(predicted, ground_truth, self.config.mask_radius_vox)
            digits = max(3, len(str(len(frames) - 1)))

            _write_ctc_sequence(
                ground_truth, shape, frames, self.config.mask_radius_vox,
                mask_dir=gt_dir / "TRA", mask_prefix="man_track", track_file=gt_dir / "TRA" / "man_track.txt",
                digits=digits, tifffile=tifffile,
            )
            _write_ctc_sequence(
                predicted, shape, frames, self.config.mask_radius_vox,
                mask_dir=res_dir, mask_prefix="mask", track_file=res_dir / "res_track.txt",
                digits=digits, tifffile=tifffile,
            )

            results = evaluate_sequence(res=str(res_dir), gt=str(gt_dir), metrics=self.config.metric_names)

        return {str(k): float(v) for k, v in results.items() if isinstance(v, (int, float, np.integer, np.floating))}


def _shared_canvas(
    predicted: TrackingGraph, ground_truth: TrackingGraph, radius_vox: float
) -> tuple[tuple[int, int, int], list[int]]:
    """A voxel grid + frame range large enough to hold every point from both graphs."""
    all_nodes = np.concatenate(
        [
            predicted.nodes[["z", "y", "x"]].to_numpy(),
            ground_truth.nodes[["z", "y", "x"]].to_numpy(),
        ]
    ) if len(predicted.nodes) or len(ground_truth.nodes) else np.zeros((0, 3))

    margin = int(np.ceil(radius_vox)) + 1
    if len(all_nodes) == 0:
        shape = (2 * margin, 2 * margin, 2 * margin)
    else:
        shape = tuple(int(np.ceil(all_nodes[:, i].max())) + margin for i in range(3))

    all_t = sorted(set(predicted.nodes["t"]) | set(ground_truth.nodes["t"]))
    frames = list(range(all_t[0], all_t[-1] + 1)) if all_t else [0]
    return shape, frames


def _assign_ctc_tracks(graph: TrackingGraph) -> tuple[dict[int, int], list[tuple[int, int, int, int]]]:
    """Splits a lineage graph into CTC-style linear tracks.

    A new track starts at every node with no parent, or whose parent just
    divided (out-degree > 1) — i.e. exactly the CTC convention where a
    division ends the parent track and begins one new track per daughter.
    Returns `(node_id -> track_id, [(track_id, start_t, end_t, parent_track_id), ...])`.
    """
    nx_graph: nx.DiGraph = graph.to_networkx()
    node_track: dict[int, int] = {}
    track_rows: list[tuple[int, int, int, int]] = []
    next_track_id = 1

    def is_chain_start(node: int) -> bool:
        preds = list(nx_graph.predecessors(node))
        return len(preds) == 0 or nx_graph.out_degree(preds[0]) > 1

    chain_starts = sorted((n for n in nx_graph.nodes if is_chain_start(n)), key=lambda n: nx_graph.nodes[n]["t"])

    for start in chain_starts:
        if start in node_track:
            continue
        preds = list(nx_graph.predecessors(start))
        parent_track_id = node_track[preds[0]] if preds else 0

        track_id = next_track_id
        next_track_id += 1
        chain = [start]
        current = start
        while nx_graph.out_degree(current) == 1:
            successor = next(iter(nx_graph.successors(current)))
            if nx_graph.in_degree(successor) != 1:
                break  # merge event; not expected in this dataset's lineage graphs
            chain.append(successor)
            current = successor

        for node in chain:
            node_track[node] = track_id
        start_t = nx_graph.nodes[chain[0]]["t"]
        end_t = nx_graph.nodes[chain[-1]]["t"]
        track_rows.append((track_id, start_t, end_t, parent_track_id))

    return node_track, track_rows


def _write_ctc_sequence(
    graph: TrackingGraph,
    shape: tuple[int, int, int],
    frames: list[int],
    radius_vox: float,
    *,
    mask_dir: Path,
    mask_prefix: str,
    track_file: Path,
    digits: int,
    tifffile,
) -> None:
    node_track, track_rows = _assign_ctc_tracks(graph)
    nodes_by_frame = {t: g for t, g in graph.nodes.groupby("t")}

    for t in frames:
        volume = np.zeros(shape, dtype=np.uint16)
        frame_nodes = nodes_by_frame.get(t)
        if frame_nodes is not None:
            for row in frame_nodes.itertuples(index=False):
                _paint_ball(volume, (row.z, row.y, row.x), radius_vox, node_track[row.node_id])
        tifffile.imwrite(mask_dir / f"{mask_prefix}{t:0{digits}d}.tif", volume)

    with open(track_file, "w", encoding="utf-8") as f:
        for track_id, start_t, end_t, parent_id in track_rows:
            f.write(f"{track_id} {start_t} {end_t} {parent_id}\n")


def _paint_ball(volume: np.ndarray, center_zyx: tuple[float, float, float], radius_vox: float, label: int) -> None:
    r = int(np.ceil(radius_vox))
    zz, yy, xx = np.mgrid[-r : r + 1, -r : r + 1, -r : r + 1]
    offsets = np.stack([zz, yy, xx], axis=-1).reshape(-1, 3)
    offsets = offsets[np.linalg.norm(offsets, axis=1) <= radius_vox]
    voxels = np.round(center_zyx).astype(int) + offsets
    in_bounds = np.all((voxels >= 0) & (voxels < np.array(volume.shape)), axis=1)
    voxels = voxels[in_bounds]
    volume[voxels[:, 0], voxels[:, 1], voxels[:, 2]] = label
