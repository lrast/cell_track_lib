"""Learned linker using `trackastra` (Weigert lab).

`notes/pipeline_basis.md` calls out Trackastra as the pipeline's existing
learned linker, worth comparing against Ultrack/motile's ILP-based linking.
Trackastra links *instance segmentation masks*, not raw points, so this
wrapper rasterizes point-only detectors' output into small masks via
`Detections.label_image()` — the same adapter used by the Ultrack linker —

Caveat: Trackastra's publicly released pretrained weights
(https://github.com/weigertlab/trackastra-models) are all 2D. This wrapper
therefore matches on each frame's Z-max-intensity projection (consistent with
how this repo already visualizes the data, see `notebooks/0.1`) and re-attaches
each node's original 3D position/score afterward — so the *linking decisions*
are 2D, but the resulting `TrackingGraph` is still in full 3D voxel coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from cell_tracking.tracking.base import LINKERS, Linker
from cell_tracking.types import EDGE_COLUMNS, NODE_COLUMNS, SegmentationHypotheses, TrackingGraph

_INSTALL_HINT = "TrackastraLinker requires `trackastra`. Install with `pip install trackastra`."


@dataclass
class TrackastraLinkerConfig:
    model_name: str = "general_2d"  # or "ctc"; see trackastra.model.pretrained
    device: str = "cpu"  # "cpu", "cuda", "mps", or "automatic"
    mode: Literal["greedy_nodiv", "greedy", "ilp"] = "greedy"
    mask_radius_vox: float = 3.0  # only used to rasterize point-only detectors


@LINKERS.register("trackastra")
class TrackastraLinker(Linker):
    """Wraps `trackastra.model.Trackastra`, matching on Z-max-projected 2D masks."""

    def __init__(self, config: TrackastraLinkerConfig | None = None, **overrides) -> None:
        self.config = config or TrackastraLinkerConfig(**overrides)
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from trackastra.model import Trackastra
            except ImportError as exc:
                raise ImportError(_INSTALL_HINT) from exc
            self._model = Trackastra.from_pretrained(self.config.model_name, device=self.config.device)
        return self._model

    def link(
        self,
        hypotheses: SegmentationHypotheses,
        *,
        scale_zyx: np.ndarray,
        volumes_by_frame: list[np.ndarray] | None = None,
    ) -> TrackingGraph:
        detections_by_frame = self.primary_detections(hypotheses)
        if volumes_by_frame is None:
            raise ValueError("TrackastraLinker needs the raw volumes (volumes_by_frame=...)")

        cfg = self.config
        model = self._get_model()

        original_by_frame_label: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
        imgs_2d, masks_2d = [], []
        for t, (det, volume) in enumerate(zip(detections_by_frame, volumes_by_frame)):
            mask_3d = det.label_image(volume.shape, radius_vox=cfg.mask_radius_vox)
            masks_2d.append(mask_3d.max(axis=0))
            imgs_2d.append(volume.max(axis=0))
            for i, (pos, score) in enumerate(zip(det.positions, det.scores)):
                original_by_frame_label[(t, i + 1)] = (pos, float(score))

        imgs = np.stack(imgs_2d).astype(np.float32)
        masks = np.stack(masks_2d).astype(np.int32)

        track_graph, _tracked_masks = model.track(imgs, masks, mode=cfg.mode)

        node_rows = []
        for node_id, data in track_graph.nodes(data=True):
            key = (int(data["time"]), int(data["label"]))
            position, score = original_by_frame_label.get(key, (np.zeros(3), 1.0))
            node_rows.append(
                {
                    "node_id": int(node_id),
                    "t": int(data["time"]),
                    "z": float(position[0]),
                    "y": float(position[1]),
                    "x": float(position[2]),
                    "score": score,
                }
            )

        nodes = pd.DataFrame(node_rows, columns=NODE_COLUMNS)
        edges = pd.DataFrame(list(track_graph.edges()), columns=EDGE_COLUMNS)
        return TrackingGraph(nodes=nodes, edges=edges)
