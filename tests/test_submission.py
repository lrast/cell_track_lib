"""Tests for `build_submission`/`write_submission`.

Uses the same dependency-light `blob` + `hungarian` pipeline as
`test_pipeline.py`, but with two distinct synthetic movies (standing in for
two test embryos) to exercise multi-dataset assembly. `EmbryoMovie.load` is
monkeypatched so these run without any real dataset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import cell_tracking.submission as submission_mod
from cell_tracking.data import EmbryoMovie
from cell_tracking.joint.ultrack_pipeline import UltrackPipeline, build_ultrack_pipeline, UltrackPipelineCliConfig
from cell_tracking.pipeline import ComposedPipeline
from cell_tracking.segmentation.blob import ClassicalBlobDetector
from cell_tracking.submission import SUBMISSION_COLUMNS, build_submission, write_submission
from cell_tracking.tracking.hungarian import HungarianLinker


def _blob(shape: tuple[int, int, int], center: tuple[float, float, float], amplitude: float = 200.0):
    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    dist2 = (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2
    return amplitude * np.exp(-dist2 / (2 * 2.0**2))


def _make_movie(embryo_id: str, n_starts: int) -> EmbryoMovie:
    """A `(T=3, Z=12, Y=32, X=32)` movie with `n_starts` nuclei drifting in +x."""
    shape = (12, 32, 32)
    starts = [(6.0, 8.0 + 8.0 * i, 8.0) for i in range(n_starts)]
    velocity = (0.0, 0.0, 3.0)

    frames = []
    for t in range(3):
        volume = np.zeros(shape, dtype=np.float32)
        for start in starts:
            center = tuple(s + v * t for s, v in zip(start, velocity))
            volume += _blob(shape, center)
        frames.append(volume)
    array = np.stack(frames, axis=0)

    return EmbryoMovie(embryo_id=embryo_id, array=array, scale_zyx=np.array([2.0, 1.0, 1.0]))


@pytest.fixture
def pipeline() -> ComposedPipeline:
    return ComposedPipeline(segmenter=ClassicalBlobDetector(), linker=HungarianLinker())


@pytest.fixture
def movies_by_id() -> dict[str, EmbryoMovie]:
    return {"embryo_a": _make_movie("embryo_a", n_starts=2), "embryo_b": _make_movie("embryo_b", n_starts=3)}


@pytest.fixture
def patched_load(monkeypatch, movies_by_id):
    def fake_load(embryo_id, split="test", data_dir=None):  # noqa: ARG001 - signature matches EmbryoMovie.load
        return movies_by_id[embryo_id]

    monkeypatch.setattr(submission_mod.EmbryoMovie, "load", staticmethod(fake_load))


def test_build_submission_has_contiguous_id_column(pipeline, movies_by_id, patched_load):
    submission = build_submission(pipeline, list(movies_by_id))

    assert list(submission["id"]) == list(range(len(submission)))


def test_build_submission_column_order_matches_kaggle_schema(pipeline, movies_by_id, patched_load):
    submission = build_submission(pipeline, list(movies_by_id))
    assert list(submission.columns) == SUBMISSION_COLUMNS


def test_build_submission_concatenates_every_dataset_in_order(pipeline, movies_by_id, patched_load):
    embryo_ids = list(movies_by_id)
    submission = build_submission(pipeline, embryo_ids)

    # Every requested dataset appears, and rows for each dataset are contiguous
    # (one block per embryo, matching the sample_submission.csv layout).
    assert set(submission["dataset"]) == set(embryo_ids)
    seen_order = list(dict.fromkeys(submission["dataset"]))
    assert seen_order == embryo_ids


def test_build_submission_row_types_and_sentinels(pipeline, movies_by_id, patched_load):
    submission = build_submission(pipeline, list(movies_by_id))

    assert set(submission["row_type"]) <= {"node", "edge"}
    node_rows = submission[submission["row_type"] == "node"]
    edge_rows = submission[submission["row_type"] == "edge"]
    assert not node_rows.empty and not edge_rows.empty
    assert (node_rows["source_id"] == -1).all() and (node_rows["target_id"] == -1).all()
    assert (edge_rows["node_id"] == -1).all() and (edge_rows["t"] == -1).all()


def test_build_submission_matches_manual_competition_outputs_concat(pipeline, movies_by_id, patched_load):
    embryo_ids = list(movies_by_id)
    expected_blocks = [
        pipeline.competition_outputs(movies_by_id[embryo_id], dataset=embryo_id) for embryo_id in embryo_ids
    ]
    expected = pd.concat(expected_blocks, ignore_index=True)

    submission = build_submission(pipeline, embryo_ids)

    pd.testing.assert_frame_equal(submission.drop(columns=["id"]), expected)


def test_build_submission_empty_embryo_ids(pipeline):
    submission = build_submission(pipeline, [])
    assert list(submission.columns) == SUBMISSION_COLUMNS
    assert len(submission) == 0


def test_write_submission_round_trips_to_csv(tmp_path, pipeline, movies_by_id, patched_load):
    submission = build_submission(pipeline, list(movies_by_id))
    out_path = tmp_path / "submission.csv"

    write_submission(submission, out_path)
    reloaded = pd.read_csv(out_path)

    assert list(reloaded.columns) == SUBMISSION_COLUMNS
    assert len(reloaded) == len(submission)


def test_build_submission_ultrack_pipeline(movies_by_id, patched_load):
    pipeline = build_ultrack_pipeline(UltrackPipelineCliConfig(segmenters=["blob"]))
    assert isinstance(pipeline, UltrackPipeline)

    submission = build_submission(pipeline, list(movies_by_id), t_max=2)

    assert list(submission.columns) == SUBMISSION_COLUMNS
    assert set(submission["dataset"]) == set(movies_by_id)
    assert (submission["row_type"] == "node").sum() > 0
