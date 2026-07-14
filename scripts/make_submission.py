#!/usr/bin/env python3
"""Build the competition's `submission.csv` end-to-end.

Runs a swappable `TrackingPipeline` over every downloaded test embryo and
writes the combined result in the exact schema Kaggle expects:

- `composed` (default): independent `Segmenter` + `Linker` via `ComposedPipeline`
- `ultrack`: joint segmentation-selection + tracking via `UltrackPipeline`

Usage:
    python scripts/make_submission.py
    python scripts/make_submission.py --segmenter cellpose --linker trackastra
    python scripts/make_submission.py --pipeline ultrack
    python scripts/make_submission.py --pipeline ultrack --segmenter blob --segmenter cellpose
    python scripts/make_submission.py --pipeline ultrack --ultrack-kwargs '{"use_images": true}'
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cell_tracking.data import DEFAULT_DATA_DIR
from cell_tracking.joint.ultrack_pipeline import UltrackPipelineCliConfig, build_ultrack_pipeline
from cell_tracking.pipeline import PipelineConfig, build_pipeline
from cell_tracking.submission import build_submission, discover_test_embryo_ids, write_submission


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
    parser.add_argument(
        "--pipeline",
        default="composed",
        choices=["composed", "ultrack"],
        help="Top-level pipeline: composed (segmenter+linker) or ultrack (joint ILP)",
    )
    parser.add_argument(
        "--segmenter",
        dest="segmenters",
        action="append",
        default=None,
        help="Registered segmenter name (repeatable for ultrack multi-hypothesis; default: blob)",
    )
    parser.add_argument(
        "--segmenter-kwargs",
        dest="segmenter_kwargs_list",
        action="append",
        default=None,
        help="JSON dict of kwargs for each --segmenter (repeatable; padded with {} if fewer than segmenters)",
    )
    parser.add_argument("--linker", default="hungarian", help="Registered linker name (composed pipeline only)")
    parser.add_argument(
        "--linker-kwargs", default="{}", help="JSON dict of kwargs for the linker (composed pipeline only)"
    )
    parser.add_argument(
        "--ultrack-kwargs",
        default="{}",
        help='JSON dict forwarded to UltrackPipelineConfig (ultrack pipeline only, e.g. \'{"use_images": true}\')',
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

    segmenters = args.segmenters or ["blob"]
    segmenter_kwargs_list = [json.loads(k) for k in (args.segmenter_kwargs_list or [])]

    if args.pipeline == "ultrack":
        pipeline = build_ultrack_pipeline(
            UltrackPipelineCliConfig(
                segmenters=segmenters,
                segmenter_kwargs=segmenter_kwargs_list,
                ultrack_kwargs=json.loads(args.ultrack_kwargs),
            )
        )
    else:
        if len(segmenters) != 1:
            raise SystemExit("composed pipeline accepts exactly one --segmenter (pass --pipeline ultrack for multiple)")
        if segmenter_kwargs_list and len(segmenter_kwargs_list) != 1:
            raise SystemExit("composed pipeline accepts at most one --segmenter-kwargs")
        pipeline = build_pipeline(
            PipelineConfig(
                segmenter=segmenters[0],
                segmenter_kwargs=segmenter_kwargs_list[0] if segmenter_kwargs_list else {},
                linker=args.linker,
                linker_kwargs=json.loads(args.linker_kwargs),
            )
        )

    submission = build_submission(
        pipeline, embryo_ids, split=args.split, data_dir=args.data_dir, t_max=args.t_max
    )
    write_submission(submission, args.out)
    print(f"Wrote {len(submission)} rows to '{args.out}'.")


if __name__ == "__main__":
    main()
