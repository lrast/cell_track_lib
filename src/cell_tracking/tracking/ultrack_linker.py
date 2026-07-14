"""Joint segmentation-selection + tracking via Ultrack (Royer lab).

Ultrack evaluates multiple candidate segmentations and solves tracking as a
single ILP, picking per-frame which segmentation hypothesis is temporally
consistent. Registered as the default linker for multi-hypothesis pipelines.

Install with: `pip install -e .[lightweight]` (or `pip install ultrack`).
"""
from __future__ import annotations

import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd

from cell_tracking.tracking.base import LINKERS, Linker
from cell_tracking.types import EDGE_COLUMNS, NODE_COLUMNS, SegmentationHypotheses, TrackingGraph

_INSTALL_HINT = (
    "UltrackLinker requires `ultrack`. Install with "
    "`pip install -e .[lightweight]` (or `pip install ultrack`)."
)

NO_PARENT = -1


@dataclass
class UltrackLinkerConfig:
    """Knobs forwarded into `ultrack.config.MainConfig` and `ultrack.track()`."""

    working_dir: Path | None = None  # None => fresh auto-cleaned temp dir per `link()`
    sigma: float | Sequence[float] | None = None
    use_images: bool = False
    n_workers: int = 1
    overwrite: Literal["all", "links", "solutions", "none", True, False] = "all"
    segmentation_kwargs: dict[str, Any] = field(default_factory=dict)
    linking_kwargs: dict[str, Any] = field(default_factory=dict)
    tracking_kwargs: dict[str, Any] = field(default_factory=dict)


def _apply_subconfig_kwargs(target: object, kwargs: dict[str, Any]) -> None:
    for key, value in kwargs.items():
        setattr(target, key, value)


def _build_main_config(cfg: UltrackLinkerConfig, working_dir: Path):
    try:
        from ultrack.config import MainConfig
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc

    main_config = MainConfig()
    main_config.data_config.working_dir = working_dir
    main_config.data_config.n_workers = cfg.n_workers
    main_config.segmentation_config.n_workers = cfg.n_workers
    main_config.linking_config.n_workers = cfg.n_workers
    _apply_subconfig_kwargs(main_config.segmentation_config, cfg.segmentation_kwargs)
    _apply_subconfig_kwargs(main_config.linking_config, cfg.linking_kwargs)
    _apply_subconfig_kwargs(main_config.tracking_config, cfg.tracking_kwargs)
    return main_config


def _ultrack_solution_to_tracking_graph(tracks_df: pd.DataFrame) -> TrackingGraph:
    """Convert `ultrack.to_tracks_layer()` output into this repo's `TrackingGraph`."""
    df = tracks_df.reset_index(drop=True)
    nodes = df.assign(node_id=df["id"].astype(int), score=1.0)[
        ["node_id", "t", "z", "y", "x", "score"]
    ]

    if "parent_id" not in df.columns:
        return TrackingGraph(nodes=nodes, edges=pd.DataFrame(columns=EDGE_COLUMNS))

    edge_mask = df["parent_id"] != NO_PARENT
    edges = pd.DataFrame(
        {
            "source_id": df.loc[edge_mask, "parent_id"].astype(int).to_numpy(),
            "target_id": df.loc[edge_mask, "id"].astype(int).to_numpy(),
        },
        columns=EDGE_COLUMNS,
    )
    return TrackingGraph(nodes=nodes, edges=edges)


@LINKERS.register("ultrack")
class UltrackLinker(Linker):
    """Joint segmentation-selection + lineage ILP over one or more label stacks."""

    max_hypotheses: ClassVar[int | None] = None
    needs_label_stacks: ClassVar[bool] = True

    def __init__(self, config: UltrackLinkerConfig | None = None, **overrides) -> None:
        self.config = config or UltrackLinkerConfig(**overrides)

    def link(
        self,
        hypotheses: SegmentationHypotheses,
        *,
        scale_zyx: np.ndarray,
        volumes_by_frame: list[np.ndarray] | None = None,
    ) -> TrackingGraph:
        try:
            import ultrack
        except ImportError as exc:
            raise ImportError(_INSTALL_HINT) from exc

        if hypotheses.label_stacks is None:
            raise ValueError(
                "UltrackLinker requires label stacks; the pipeline should build them "
                "via SegmentationHypotheses.with_label_stacks() before calling link()"
            )
        if not hypotheses.label_stacks:
            return TrackingGraph(nodes=pd.DataFrame(columns=NODE_COLUMNS))

        cfg = self.config
        label_stacks = hypotheses.label_stacks
        if len(label_stacks) == 1:
            labels_input = np.ascontiguousarray(label_stacks[0].copy())
        else:
            labels_input = [np.ascontiguousarray(stack.copy()) for stack in label_stacks]
        volumes = volumes_by_frame or []

        if cfg.working_dir is not None:
            main_config = _build_main_config(cfg, cfg.working_dir)
            ultrack.track(
                main_config,
                labels=labels_input,
                sigma=cfg.sigma,
                images=volumes if cfg.use_images else (),
                scale=scale_zyx.tolist(),
                overwrite=cfg.overwrite,
            )
            tracks_df, _graph = ultrack.to_tracks_layer(
                main_config, include_parents=True, include_node_ids=True
            )
            return _ultrack_solution_to_tracking_graph(tracks_df)

        with tempfile.TemporaryDirectory() as tmp:
            main_config = _build_main_config(cfg, Path(tmp))
            ultrack.track(
                main_config,
                labels=labels_input,
                sigma=cfg.sigma,
                images=volumes if cfg.use_images else (),
                scale=scale_zyx.tolist(),
                overwrite=cfg.overwrite,
            )
            tracks_df, _graph = ultrack.to_tracks_layer(
                main_config, include_parents=True, include_node_ids=True
            )
            return _ultrack_solution_to_tracking_graph(tracks_df)
