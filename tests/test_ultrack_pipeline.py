"""Tests for `UltrackPipeline` — joint segmentation+tracking via ultrack.

Runs the real `ultrack` library on a small synthetic movie (no downloaded
embryo data, no SOTA model weights). Same dependency tier as motile/laptrack.
"""
from __future__ import annotations

import numpy as np
import pytest

from cell_tracking.data import EmbryoMovie
from cell_tracking.joint.ultrack_pipeline import UltrackPipeline, build_ultrack_pipeline, UltrackPipelineCliConfig
from cell_tracking.segmentation.blob import BlobDetectorConfig, ClassicalBlobDetector
from cell_tracking.types import TrackingGraph


def _blob(shape: tuple[int, int, int], center: tuple[float, float, float], amplitude: float = 200.0):
    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    dist2 = (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2
    return amplitude * np.exp(-dist2 / (2 * 2.0**2))


@pytest.fixture
def synthetic_movie() -> EmbryoMovie:
    """A `(T=3, Z=12, Y=32, X=32)` movie with two nuclei drifting in +x."""
    shape = (12, 32, 32)
    starts = [(6.0, 8.0, 8.0), (6.0, 24.0, 8.0)]
    velocity = (0.0, 0.0, 3.0)

    frames = []
    for t in range(3):
        volume = np.zeros(shape, dtype=np.float32)
        for start in starts:
            center = tuple(s + v * t for s, v in zip(start, velocity))
            volume += _blob(shape, center)
        frames.append(volume)
    array = np.stack(frames, axis=0)

    return EmbryoMovie(embryo_id="synthetic", array=array, scale_zyx=np.array([2.0, 1.0, 1.0]))


def test_ultrack_pipeline_single_hypothesis(synthetic_movie):
    pipeline = UltrackPipeline(ClassicalBlobDetector())
    graph = pipeline.run(synthetic_movie)

    assert isinstance(graph, TrackingGraph)
    # Two tracks x three frames; Ultrack may drop or merge weak hypotheses but
    # should keep both lineages on this easy synthetic data.
    assert graph.n_nodes >= 4
    assert graph.n_edges >= 2
    assert set(graph.nodes["t"]) <= {0, 1, 2}


def test_ultrack_pipeline_multi_hypothesis(synthetic_movie):
    segmenters = [
        ClassicalBlobDetector(),
        ClassicalBlobDetector(BlobDetectorConfig(xy_downsample=2)),
    ]
    pipeline = UltrackPipeline(segmenters)
    graph = pipeline.run(synthetic_movie)

    assert isinstance(graph, TrackingGraph)
    assert graph.n_nodes >= 4
    assert graph.n_edges >= 2


def test_ultrack_pipeline_competition_outputs(synthetic_movie):
    pipeline = UltrackPipeline(ClassicalBlobDetector())
    rows = pipeline.competition_outputs(synthetic_movie)

    assert set(rows["dataset"]) == {synthetic_movie.embryo_id}
    assert set(rows["row_type"]) <= {"node", "edge"}
    assert (rows[rows["row_type"] == "node"]["source_id"] == -1).all()


def test_build_ultrack_pipeline_from_cli_config():
    pipeline = build_ultrack_pipeline(UltrackPipelineCliConfig(segmenters=["blob"]))
    assert isinstance(pipeline, UltrackPipeline)
    assert len(pipeline.segmenters) == 1
