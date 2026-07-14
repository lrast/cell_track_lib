"""LAP-based linker using `laptrack`.

Named in `notes/pipeline_basis.md` alongside `btrack` as a "lighter-weight,
linear-assignment-problem-based tracker" — a good simple baseline and a
natural point of comparison against the hand-rolled `HungarianLinker`, since
both solve the same kind of assignment problem but `laptrack` additionally
supports gap-closing and division (via its standard Jaqaman et al. 2008 LAP
formulation).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cell_tracking.tracking.base import LINKERS, Linker
from cell_tracking.types import EDGE_COLUMNS, NODE_COLUMNS, SegmentationHypotheses, TrackingGraph

_INSTALL_HINT = "LaptrackLinker requires `laptrack`. Install with `pip install laptrack`."


@dataclass
class LaptrackLinkerConfig:
    max_link_dist_um: float = 11.0  # frame-to-frame linking gate
    gap_closing_max_dist_um: float | None = 11.0  # None disables gap closing entirely
    gap_closing_max_frame_gap: int = 2
    division_max_dist_um: float | None = None  # None disables division (splitting) detection


@LINKERS.register("laptrack")
class LaptrackLinker(Linker):
    """Wraps `laptrack.LapTrack`, converting to/from physical (µm) coordinates."""

    def __init__(self, config: LaptrackLinkerConfig | None = None, **overrides) -> None:
        self.config = config or LaptrackLinkerConfig(**overrides)

    def link(
        self,
        hypotheses: SegmentationHypotheses,
        *,
        scale_zyx: np.ndarray,
        volumes_by_frame: list[np.ndarray] | None = None,
    ) -> TrackingGraph:
        detections_by_frame = self.primary_detections(hypotheses)
        try:
            from laptrack import LapTrack
        except ImportError as exc:
            raise ImportError(_INSTALL_HINT) from exc

        cfg = self.config
        rows = []
        next_id = 0
        for t, det in enumerate(detections_by_frame):
            for pos, score in zip(det.positions, det.scores):
                rows.append(
                    {
                        "node_id": next_id,
                        "t": t,
                        "z": pos[0] * scale_zyx[0],
                        "y": pos[1] * scale_zyx[1],
                        "x": pos[2] * scale_zyx[2],
                        "voxel_z": pos[0],
                        "voxel_y": pos[1],
                        "voxel_x": pos[2],
                        "score": score,
                    }
                )
                next_id += 1
        detections_df = pd.DataFrame(rows)

        if detections_df.empty:
            return TrackingGraph(nodes=pd.DataFrame(columns=NODE_COLUMNS))

        tracker = LapTrack(
            metric="sqeuclidean",
            cutoff=cfg.max_link_dist_um**2,
            gap_closing_cutoff=(
                cfg.gap_closing_max_dist_um**2 if cfg.gap_closing_max_dist_um is not None else False
            ),
            gap_closing_max_frame_count=cfg.gap_closing_max_frame_gap,
            splitting_cutoff=(
                cfg.division_max_dist_um**2 if cfg.division_max_dist_um is not None else False
            ),
        )
        track_df, split_df, _merge_df = tracker.predict_dataframe(
            detections_df, coordinate_cols=["z", "y", "x"], frame_col="t"
        )

        # `track_df` carries both the physical z/y/x used for matching and our
        # original voxel z/y/x; keep the voxel ones so downstream code and
        # metrics all work in the same (voxel) coordinate convention.
        nodes = track_df.drop(columns=["z", "y", "x"]).rename(
            columns={"voxel_z": "z", "voxel_y": "y", "voxel_x": "x"}
        )
        nodes = nodes.reindex(columns=NODE_COLUMNS)

        edge_rows = []
        for _track_id, group in track_df.sort_values("t").groupby("track_id"):
            node_ids = group["node_id"].tolist()
            edge_rows.extend(zip(node_ids[:-1], node_ids[1:]))

        # Divisions: connect the last node of the parent track to the first
        # node of each child track (laptrack reports these at the track level).
        if not split_df.empty:
            last_node_of_track = track_df.sort_values("t").groupby("track_id")["node_id"].last()
            first_node_of_track = track_df.sort_values("t").groupby("track_id")["node_id"].first()
            for _, row in split_df.iterrows():
                parent_id = last_node_of_track.get(row["parent_track_id"])
                child_id = first_node_of_track.get(row["child_track_id"])
                if parent_id is not None and child_id is not None:
                    edge_rows.append((parent_id, child_id))

        edges = pd.DataFrame(edge_rows, columns=EDGE_COLUMNS)
        return TrackingGraph(nodes=nodes, edges=edges)
