"""StarDist segmenter — documented but not installed (see notes/pipeline_basis.md).

StarDist's star-convex shape prior is a strong fit for the roughly
round/oval nuclei in this dataset, but it depends on `tensorflow`, a second
heavy DL framework alongside the `torch` already needed for Cellpose/
Trackastra. It is registered here (so `SEGMENTERS` lists it and the intended
config surface is clear) but left uninstalled for now; install it explicitly
to use it.

Install with: `pip install -e .[stardist]` (adds `stardist` + `tensorflow`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cell_tracking.segmentation.base import SEGMENTERS, Segmenter
from cell_tracking.types import Detections

_STARDIST_INSTALL_HINT = (
    "StarDistSegmenter is a documented-but-uninstalled stub. Install with "
    "`pip install -e .[stardist]` (adds `stardist` + `tensorflow`) to use it."
)


@dataclass
class StarDistConfig:
    model_name: str = "3D_demo"  # swap for a fine-tuned nuclei model when available
    prob_thresh: float | None = None
    nms_thresh: float | None = None


@SEGMENTERS.register("stardist")
class StarDistSegmenter(Segmenter):
    """Star-convex shape-prior segmenter. Raises until `stardist`+`tensorflow` are installed."""

    def __init__(self, config: StarDistConfig | None = None, **overrides) -> None:
        self.config = config or StarDistConfig(**overrides)
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from stardist.models import StarDist3D
            except ImportError as exc:
                raise ImportError(_STARDIST_INSTALL_HINT) from exc
            self._model = StarDist3D.from_pretrained(self.config.model_name)
        return self._model

    def segment(self, volume: np.ndarray, *, scale_zyx: np.ndarray) -> Detections:
        model = self._get_model()
        labels, _details = model.predict_instances(
            volume / max(volume.max(), 1),
            prob_thresh=self.config.prob_thresh,
            nms_thresh=self.config.nms_thresh,
        )
        return Detections.from_labels(labels, intensity_image=volume)
