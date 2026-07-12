"""Assembles the full, multi-embryo `submission.csv` the competition expects.

`TrackingPipeline.competition_outputs()` formats a single movie's result as
one dataset's block of rows (see `cell_tracking.pipeline`); this module
concatenates those blocks across every embryo in a split and adds the one
column `to_submission_rows()` can't know about on its own: a running `id`
index over the *entire* file. The result matches the competition's
`sample_submission.csv` column-for-column:

    id,dataset,row_type,node_id,t,z,y,x,source_id,target_id
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd

from cell_tracking.data import DEFAULT_DATA_DIR, EmbryoMovie
from cell_tracking.pipeline import TrackingPipeline

SUBMISSION_COLUMNS = ["id", "dataset", "row_type", "node_id", "t", "z", "y", "x", "source_id", "target_id"]


def build_submission(
    pipeline: TrackingPipeline,
    embryo_ids: Sequence[str],
    *,
    split: str = "test",
    data_dir: str | Path = DEFAULT_DATA_DIR,
    t_max: int | None = None,
) -> pd.DataFrame:
    """Run `pipeline` over every embryo in `embryo_ids` and concatenate the
    results into one submission-ready table (with the file-wide `id` column).
    """
    blocks = [
        pipeline.competition_outputs(
            EmbryoMovie.load(embryo_id, split=split, data_dir=data_dir),
            dataset=embryo_id,
            t_max=t_max,
        )
        for embryo_id in embryo_ids
    ]
    combined = pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame(columns=SUBMISSION_COLUMNS[1:])
    combined.insert(0, "id", range(len(combined)))
    return combined.reindex(columns=SUBMISSION_COLUMNS)


def write_submission(df: pd.DataFrame, path: str | Path) -> None:
    """Write a `build_submission()` table to disk as the CSV Kaggle expects."""
    df.to_csv(path, index=False)


def discover_test_embryo_ids(data_dir: str | Path, split: str = "test") -> list[str]:
    """Every embryo id with a downloaded `.zarr` store under `<data_dir>/<split>/`."""
    split_dir = Path(data_dir) / split
    if not split_dir.exists():
        return []
    return sorted(p.name.removesuffix(".zarr") for p in split_dir.glob("*.zarr"))
