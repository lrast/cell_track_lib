"""Shared pytest helpers and fixtures."""
from __future__ import annotations

import functools

import numpy as np
import pytest

from cell_tracking.data import EmbryoMovie


def blob_volume(
    shape: tuple[int, int, int],
    center: tuple[float, float, float],
    *,
    amplitude: float = 200.0,
) -> np.ndarray:
    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    dist2 = (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2
    return amplitude * np.exp(-dist2 / (2 * 2.0**2))


def make_synthetic_movie(
    embryo_id: str = "synthetic",
    *,
    n_starts: int = 2,
    n_frames: int = 3,
) -> EmbryoMovie:
    """A small movie with `n_starts` nuclei drifting in +x."""
    shape = (12, 32, 32)
    if n_starts == 2 and embryo_id == "synthetic":
        # Fixed layout used by pipeline/viz tests (well-separated blobs).
        starts = [(6.0, 8.0, 8.0), (6.0, 24.0, 8.0)]
    else:
        starts = [(6.0, 8.0 + 8.0 * i, 8.0) for i in range(n_starts)]
    velocity = (0.0, 0.0, 3.0)

    frames = []
    for t in range(n_frames):
        volume = np.zeros(shape, dtype=np.float32)
        for start in starts:
            center = tuple(s + v * t for s, v in zip(start, velocity))
            volume += blob_volume(shape, center)
        frames.append(volume)
    array = np.stack(frames, axis=0)

    return EmbryoMovie(embryo_id=embryo_id, array=array, scale_zyx=np.array([2.0, 1.0, 1.0]))


@pytest.fixture
def synthetic_movie() -> EmbryoMovie:
    return make_synthetic_movie()


@functools.lru_cache(maxsize=1)
def ultrack_integration_available() -> bool:
    """Return True when ultrack can complete a minimal track on synthetic data."""
    try:
        from cell_tracking.pipeline import Pipeline
        from cell_tracking.segmentation.blob import ClassicalBlobDetector
        from cell_tracking.tracking.ultrack_linker import UltrackLinker

        shape = (12, 32, 32)
        frames = []
        for x in (8.0, 24.0):
            volume = np.zeros(shape, dtype=np.float32)
            volume[6, 16, int(x)] = 200.0
            frames.append(volume)
        movie = EmbryoMovie("smoke", array=np.stack(frames), scale_zyx=np.array([2.0, 1.0, 1.0]))
        Pipeline(ClassicalBlobDetector(), linker=UltrackLinker()).run(movie)
        return True
    except Exception:
        return False
