"""Tests for `build_submission`/`write_submission`.

Uses the same dependency-light `blob` + `hungarian` pipeline as
`test_pipeline.py`, but with two distinct synthetic movies (standing in for
two test embryos) to exercise multi-dataset assembly. `EmbryoMovie.load` is
monkeypatched so these run without any real dataset.
"""
from __future__ import annotations

import pandas as pd
import pytest

import cell_tracking.submission as submission_mod
from cell_tracking.data import EmbryoMovie
from cell_tracking.pipeline import Pipeline
from cell_tracking.segmentation.blob import ClassicalBlobDetector
from cell_tracking.submission import SUBMISSION_COLUMNS, build_submission, write_submission
from cell_tracking.tracking.hungarian import HungarianLinker

from tests.conftest import make_synthetic_movie


@pytest.fixture
def pipeline() -> Pipeline:
    return Pipeline(ClassicalBlobDetector(), linker=HungarianLinker())


@pytest.fixture
def movies_by_id() -> dict[str, EmbryoMovie]:
    return {
        "embryo_a": make_synthetic_movie("embryo_a", n_starts=2),
        "embryo_b": make_synthetic_movie("embryo_b", n_starts=3),
    }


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
