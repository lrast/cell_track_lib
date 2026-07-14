"""Bayesian linker using `btrack`.

Named in `notes/pipeline_basis.md` alongside `laptrack` as a "lighter-weight
... tracker, useful as a simple baseline". Unlike the LAP-based linkers,
`btrack` maintains an explicit Kalman filter per track and scores candidate
links probabilistically, which tends to make it more robust to a few missed
detections in a row.

The motion/hypothesis model matrices below are `btrack`'s own published
"cell_config" defaults (see the Configuration guide at
https://btrack.readthedocs.io/en/latest/user_guide/configuration.html) —
copied in directly rather than fetched at runtime via `btrack`'s bundled
downloader, so this linker works fully offline.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cell_tracking.tracking.base import LINKERS, Linker
from cell_tracking.types import EDGE_COLUMNS, NODE_COLUMNS, SegmentationHypotheses, TrackingGraph

_INSTALL_HINT = "BtrackLinker requires `btrack`. Install with `pip install btrack`."

# btrack's standard 3D constant-velocity "cell_motion" model: 3 position
# measurements (z, y, x) driving a 6-state (position + velocity) Kalman filter.
_MOTION_A = np.array(
    [
        [1, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 1, 0],
        [0, 0, 1, 0, 0, 1],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
    ],
    dtype=float,
)
_MOTION_H = np.array(
    [[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]], dtype=float
)
_MOTION_P = np.diag([0.1, 0.1, 0.1, 1.0, 1.0, 1.0]) * 150.0
_MOTION_R = np.eye(3) * 5.0
_MOTION_G = np.array([0.5, 0.5, 0.5, 1.0, 1.0, 1.0]) * 15.0


@dataclass
class BtrackLinkerConfig:
    max_link_dist_um: float = 30.0  # btrack's `max_search_radius`
    accuracy: float = 7.5
    max_lost: int = 5
    prob_not_assign: float = 0.1
    volume_margin_um: float = 50.0  # padding around the detected point cloud
    detect_divisions: bool = False  # runs btrack's global optimizer with a HypothesisModel


@LINKERS.register("btrack")
class BtrackLinker(Linker):
    """Wraps `btrack.BayesianTracker`, converting to/from physical (µm) coordinates."""

    def __init__(self, config: BtrackLinkerConfig | None = None, **overrides) -> None:
        self.config = config or BtrackLinkerConfig(**overrides)

    def link(
        self,
        hypotheses: SegmentationHypotheses,
        *,
        scale_zyx: np.ndarray,
        volumes_by_frame: list[np.ndarray] | None = None,
    ) -> TrackingGraph:
        detections_by_frame = self.primary_detections(hypotheses)
        try:
            import btrack
            from btrack.config import HypothesisModel, MotionModel, TrackerConfig
            from btrack.utils import objects_from_dict
        except ImportError as exc:
            raise ImportError(_INSTALL_HINT) from exc

        cfg = self.config
        node_rows, ids, z_um, y_um, x_um = [], [], [], [], []
        next_id = 0
        for t, det in enumerate(detections_by_frame):
            for pos, score in zip(det.positions, det.scores):
                node_rows.append(
                    {"node_id": next_id, "t": t, "z": pos[0], "y": pos[1], "x": pos[2], "score": score}
                )
                ids.append(next_id)
                z_um.append(pos[0] * scale_zyx[0])
                y_um.append(pos[1] * scale_zyx[1])
                x_um.append(pos[2] * scale_zyx[2])
                next_id += 1

        nodes = pd.DataFrame(node_rows, columns=NODE_COLUMNS)
        if nodes.empty:
            return TrackingGraph(nodes=nodes)

        objects = objects_from_dict(
            {
                "ID": np.array(ids),
                "t": nodes["t"].to_numpy(),
                "z": np.array(z_um),
                "y": np.array(y_um),
                "x": np.array(x_um),
            }
        )

        motion_model = MotionModel(
            measurements=3,
            states=6,
            A=_MOTION_A,
            H=_MOTION_H,
            P=_MOTION_P,
            R=_MOTION_R,
            G=_MOTION_G,
            dt=1.0,
            accuracy=cfg.accuracy,
            max_lost=cfg.max_lost,
            prob_not_assign=cfg.prob_not_assign,
        )
        tracker_config = TrackerConfig(motion_model=motion_model)

        margin = cfg.volume_margin_um
        volume = (
            (min(x_um) - margin, max(x_um) + margin),
            (min(y_um) - margin, max(y_um) + margin),
            (min(z_um) - margin, max(z_um) + margin),
        )

        with btrack.BayesianTracker() as tracker:
            tracker.configure(tracker_config)
            tracker.max_search_radius = cfg.max_link_dist_um
            tracker.volume = volume
            tracker.append(objects)
            tracker.track()

            if cfg.detect_divisions:
                # btrack's own published "cell_hypothesis" defaults.
                tracker.hypothesis_model = HypothesisModel(
                    hypotheses=["P_FP", "P_init", "P_term", "P_link", "P_branch", "P_dead"],
                    lambda_time=5.0,
                    lambda_dist=5.0,
                    lambda_link=5.0,
                    lambda_branch=5.0,
                    eta=1e-10,
                    theta_dist=5.0,
                    theta_time=5.0,
                    dist_thresh=10,
                    time_thresh=3,
                    apop_thresh=2,
                    segmentation_miss_rate=0.1,
                    apoptosis_rate=0.1,
                    relax=False,
                )
                tracker.optimize()

            tracks = tracker.tracks

        edge_rows = []
        track_by_id = {track.ID: track for track in tracks}
        for track in tracks:
            refs = list(track.refs)
            edge_rows.extend(zip(refs[:-1], refs[1:]))
            if cfg.detect_divisions and track.parent != track.ID and track.parent in track_by_id:
                parent_refs = list(track_by_id[track.parent].refs)
                if parent_refs and refs:
                    edge_rows.append((parent_refs[-1], refs[0]))

        edges = pd.DataFrame(edge_rows, columns=EDGE_COLUMNS)
        return TrackingGraph(nodes=nodes, edges=edges)
