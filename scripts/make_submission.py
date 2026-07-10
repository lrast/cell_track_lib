#!/usr/bin/env python3
"""Build the competition's `submission.csv` end-to-end.

Runs a `ComposedPipeline` (built from `PipelineConfig` names/kwargs, same as
the rest of the codebase) over every downloaded test embryo and writes the
combined result in the exact schema Kaggle expects.

Usage:
    python scripts/make_submission.py
    python scripts/make_submission.py --segmenter cellpose --linker trackastra
    python scripts/make_submission.py --embryo-id 44b6_0113de3b --embryo-id 44b6_0b24845f
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cell_tracking.data import DEFAULT_DATA_DIR
from cell_tracking.pipeline import PipelineConfig, build_pipeline
from cell_tracking.submission import build_submission, write_submission


def discover_test_embryo_ids(data_dir: str | Path, split: str = "test") -> list[str]:
    """Every embryo id with a downloaded `.zarr` store under `<data_dir>/<split>/`."""
    split_dir = Path(data_dir) / split
    if not split_dir.exists():
        return []
    return sorted(p.name.removesuffix(".zarr") for p in split_dir.glob("*.zarr"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embryo-id",
        dest="embryo_ids",
        action="append",
        default=None,
        help="Embryo id to include (repeatable). Default: every *.zarr found under --data-dir/--split.",
    )
    parser.add_argument("--split", default="test", choices=["train", "test"], help="Data split")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="Local data directory")
    parser.add_argument("--segmenter", default="blob", help="Registered segmenter name")
    parser.add_argument(
        "--segmenter-kwargs", default="{}", help="JSON dict of kwargs for the segmenter constructor"
    )
    parser.add_argument("--linker", default="hungarian", help="Registered linker name")
    parser.add_argument(
        "--linker-kwargs", default="{}", help="JSON dict of kwargs for the linker constructor"
    )
    parser.add_argument("--t-max", type=int, default=None, help="Only process the first N frames per embryo")
    parser.add_argument("--out", default="submission.csv", help="Output CSV path")
    args = parser.parse_args()

    embryo_ids = args.embryo_ids or discover_test_embryo_ids(args.data_dir, args.split)
    if not embryo_ids:
        raise SystemExit(
            f"No embryo ids found under '{Path(args.data_dir) / args.split}'. Pass --embryo-id explicitly, "
            f"or download test data first with `python scripts/download_embryo.py --split {args.split} "
            f"--embryo-id <id>`."
        )
    print(f"Building submission for {len(embryo_ids)} embryo(s): {embryo_ids}")

    config = PipelineConfig(
        segmenter=args.segmenter,
        segmenter_kwargs=json.loads(args.segmenter_kwargs),
        linker=args.linker,
        linker_kwargs=json.loads(args.linker_kwargs),
    )
    pipeline = build_pipeline(config)

    submission = build_submission(
        pipeline, embryo_ids, split=args.split, data_dir=args.data_dir, t_max=args.t_max
    )
    write_submission(submission, args.out)
    print(f"Wrote {len(submission)} rows to '{args.out}'.")


if __name__ == "__main__":
    main()
