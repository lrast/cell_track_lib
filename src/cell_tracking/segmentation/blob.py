"""Classical, dependency-light blob detector.

A direct port of the detection stage from the Kaggle "Biohub Cell Tracking -
Classical Baseline" notebook: XY-pool to near-isotropic resolution, smooth,
threshold robustly, find local-intensity-maxima, refine each peak to an
intensity-weighted centroid on the full-resolution volume, then suppress
near-duplicates in physical (micrometre) units. It has no GPU/deep-learning
dependency, so it is always available as the pipeline's default segmenter.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

from cell_tracking.segmentation.base import SEGMENTERS, Segmenter
from cell_tracking.types import Detections

try:
    from skimage.feature import peak_local_max
    from skimage.filters import threshold_otsu

    _HAS_SKIMAGE = True
except ImportError:  # pragma: no cover - scikit-image is a core dependency
    _HAS_SKIMAGE = False


@dataclass
class BlobDetectorConfig:
    xy_downsample: int = 4  # pool factor to bring anisotropic XY near Z resolution
    smooth_sigma: float = 1.0
    thresh_rel: float = 0.18  # threshold, as a fraction of (p99.9 - median) above median
    use_otsu: bool = True  # take max(otsu, thresh_rel) when scikit-image is available
    min_peak_distance: int = 2  # voxels, on the pooled grid
    nms_radius_um: float = 4.0  # physical non-max-suppression radius
    border_z: int = 0  # exclude peaks within this many Z slices of the volume edge
    max_detections_per_frame: int = 0  # 0 = unlimited
    refine_radius_z: int = 2
    refine_radius_yx: int = 5


@SEGMENTERS.register("blob")
class ClassicalBlobDetector(Segmenter):
    """Local-intensity-maxima detector tuned for sparse, roughly round nuclei."""

    def __init__(self, config: BlobDetectorConfig | None = None, **overrides) -> None:
        self.config = config or BlobDetectorConfig(**overrides)

    def segment(self, volume: np.ndarray, *, scale_zyx: np.ndarray) -> Detections:
        cfg = self.config
        f = cfg.xy_downsample
        pooled = _block_mean_xy(volume, f) if f > 1 else volume.astype(np.float32)
        smoothed = gaussian_filter(pooled, cfg.smooth_sigma) if cfg.smooth_sigma > 0 else pooled

        threshold = _robust_threshold(smoothed, cfg)
        peaks = _peaks(smoothed, threshold, cfg.min_peak_distance)
        if len(peaks) == 0:
            return Detections(positions=np.zeros((0, 3)), scores=np.zeros(0))

        # Map pooled-grid peak coordinates back to full-resolution voxel space.
        full_res = peaks.astype(float)
        full_res[:, 1] = full_res[:, 1] * f + (f - 1) / 2
        full_res[:, 2] = full_res[:, 2] * f + (f - 1) / 2

        n_z = volume.shape[0]
        positions, scores = [], []
        for peak in full_res:
            if peak[0] < cfg.border_z or peak[0] > n_z - 1 - cfg.border_z:
                continue
            centroid, score = _refine_centroid(volume, peak, cfg)
            positions.append(centroid)
            scores.append(score)

        if not positions:
            return Detections(positions=np.zeros((0, 3)), scores=np.zeros(0))

        positions = np.array(positions)
        scores = np.array(scores)
        positions, scores = _physical_nms(positions, scores, cfg.nms_radius_um, scale_zyx)

        if cfg.max_detections_per_frame and len(positions) > cfg.max_detections_per_frame:
            keep = np.argsort(-scores)[: cfg.max_detections_per_frame]
            positions, scores = positions[keep], scores[keep]

        return Detections(positions=positions, scores=scores)


def _block_mean_xy(volume: np.ndarray, factor: int) -> np.ndarray:
    """Downsample the Y, X axes by averaging non-overlapping `factor`x`factor` blocks."""
    n_z, n_y, n_x = volume.shape
    y_crop, x_crop = (n_y // factor) * factor, (n_x // factor) * factor
    cropped = volume[:, :y_crop, :x_crop].astype(np.float32, copy=False)
    return cropped.reshape(n_z, y_crop // factor, factor, x_crop // factor, factor).mean(axis=(2, 4))


def _robust_threshold(smoothed: np.ndarray, cfg: BlobDetectorConfig) -> float:
    background = float(np.median(smoothed))
    high = float(np.percentile(smoothed, 99.9))
    relative = background + cfg.thresh_rel * max(high - background, 1e-6)
    if cfg.use_otsu and _HAS_SKIMAGE:
        try:
            return max(float(threshold_otsu(smoothed)), relative)
        except ValueError:
            pass  # e.g. a constant image
    return max(float(np.percentile(smoothed, 96.0)), relative)


def _peaks(smoothed: np.ndarray, threshold: float, min_distance: int) -> np.ndarray:
    if _HAS_SKIMAGE:
        return peak_local_max(
            smoothed, min_distance=int(min_distance), threshold_abs=threshold, exclude_border=False
        ).astype(np.int32)
    size = 2 * int(min_distance) + 1
    local_max = maximum_filter(smoothed, size=size, mode="nearest")
    return np.argwhere((smoothed >= local_max) & (smoothed > threshold)).astype(np.int32)


def _refine_centroid(
    volume: np.ndarray, peak_zyx: np.ndarray, cfg: BlobDetectorConfig
) -> tuple[np.ndarray, float]:
    """Intensity-weighted centroid of a small window around `peak_zyx`, on full-res data."""
    n_z, n_y, n_x = volume.shape
    z, y, x = (int(round(v)) for v in peak_zyx)
    z0, z1 = max(0, z - cfg.refine_radius_z), min(n_z, z + cfg.refine_radius_z + 1)
    y0, y1 = max(0, y - cfg.refine_radius_yx), min(n_y, y + cfg.refine_radius_yx + 1)
    x0, x1 = max(0, x - cfg.refine_radius_yx), min(n_x, x + cfg.refine_radius_yx + 1)

    window = volume[z0:z1, y0:y1, x0:x1].astype(np.float32)
    background = float(window.min())
    weights = np.clip(window - background, 0, None)
    total_weight = float(weights.sum())
    if total_weight <= 0:
        return np.array([z, y, x], dtype=float), 0.0

    zz, yy, xx = np.mgrid[z0:z1, y0:y1, x0:x1]
    centroid = np.array(
        [(zz * weights).sum(), (yy * weights).sum(), (xx * weights).sum()]
    ) / total_weight
    score = float(window.max() - background)
    return centroid, score


def _physical_nms(
    positions: np.ndarray, scores: np.ndarray, radius_um: float, scale_zyx: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Greedily keep the highest-scoring detection within each `radius_um` neighborhood."""
    if len(positions) <= 1:
        return positions, scores

    physical = positions * scale_zyx[None, :]
    order = np.argsort(-scores)
    tree = cKDTree(physical)
    suppressed = np.zeros(len(positions), dtype=bool)
    keep = []
    for i in order:
        if suppressed[i]:
            continue
        keep.append(int(i))
        suppressed[tree.query_ball_point(physical[i], r=radius_um)] = True
    keep = np.array(keep)
    return positions[keep], scores[keep]
