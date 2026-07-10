"""Cellpose segmenter — generalist deep-learning nuclei/cell segmentation.

Named in `notes/pipeline_basis.md` as one of the two standard DL segmenters
("easy to fine-tune") to plug into pipelines like this one. Cellpose depends
on `torch`, so the import is lazy: the module loads fine even if the SOTA
extras aren't installed, and only errors when you actually try to use it.

Install with: `pip install -r requirements-sota.txt` (or `pip install -e .[sota]`).

Future option (not wired up yet): once the lightweight-tier `UltrackPipeline`
exists, it could take `CellposeSegmenter` as its candidate segmenter instead
of the classical `blob` detector, the same way `notes/pipeline_basis.md`
describes feeding Ultrack multiple Cellpose parameter settings as
segmentation hypotheses.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cell_tracking.segmentation.base import SEGMENTERS, Segmenter
from cell_tracking.types import Detections

_SOTA_INSTALL_HINT = (
    "CellposeSegmenter requires the SOTA extras. Install with "
    "`pip install -r requirements-sota.txt` (or `pip install -e .[sota]`)."
)


@dataclass
class CellposeConfig:
    model_type: str = "nuclei"  # "nuclei" or "cyto3"; nuclei fits the H2B marker in this dataset
    diameter: float | None = None  # None = let Cellpose estimate it
    do_3d: bool = True
    gpu: bool = False
    flow_threshold: float = 0.4
    cellprob_threshold: float = 0.0


@SEGMENTERS.register("cellpose")
class CellposeSegmenter(Segmenter):
    """Runs a Cellpose model over the full 3D volume and reports mask centroids."""

    def __init__(self, config: CellposeConfig | None = None, **overrides) -> None:
        self.config = config or CellposeConfig(**overrides)
        self._model = None  # lazily constructed on first `segment()` call

    def _get_model(self):
        if self._model is None:
            try:
                from cellpose import models
            except ImportError as exc:
                raise ImportError(_SOTA_INSTALL_HINT) from exc
            self._model = models.CellposeModel(gpu=self.config.gpu, model_type=self.config.model_type)
        return self._model

    def segment(self, volume: np.ndarray, *, scale_zyx: np.ndarray) -> Detections:
        model = self._get_model()
        cfg = self.config

        masks, _flows, _styles = model.eval(
            volume,
            z_axis=0 if cfg.do_3d else None,
            channel_axis=None,
            anisotropy=(scale_zyx[0] / scale_zyx[1]) if cfg.do_3d else None,
            diameter=cfg.diameter,
            do_3D=cfg.do_3d,
            flow_threshold=cfg.flow_threshold,
            cellprob_threshold=cfg.cellprob_threshold,
        )
        masks = np.asarray(masks)
        return Detections.from_labels(masks, intensity_image=volume)
