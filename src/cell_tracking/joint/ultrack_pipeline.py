"""Joint segmentation-selection + tracking via Ultrack (Royer lab).

Ultrack evaluates multiple candidate segmentations and solves tracking as a
single ILP, picking per-frame which segmentation hypothesis is temporally
consistent. This module wraps that workflow behind the same `TrackingPipeline`
contract as `ComposedPipeline`, but without going through `Segmenter`/`Linker`.

Install with: `pip install -e .[lightweight]` (or `pip install ultrack`).
"""
from __future__ import annotations

import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from cell_tracking.data import EmbryoMovie
from cell_tracking.pipeline import TrackingPipeline
from cell_tracking.segmentation.base import Segmenter
from cell_tracking.types import EDGE_COLUMNS, NODE_COLUMNS, TrackingGraph

_INSTALL_HINT = (
    "UltrackPipeline requires `ultrack`. Install with "
    "`pip install -e .[lightweight]` (or `pip install ultrack`)."
)

NO_PARENT = -1


@dataclass
class UltrackPipelineConfig:
    """Knobs forwarded into `ultrack.config.MainConfig` and `ultrack.track()`."""

    working_dir: Path | None = None  # None => fresh auto-cleaned temp dir per `run()`
    sigma: float | Sequence[float] | None = None
    mask_radius_vox: float = 3.0
    use_images: bool = False
    n_workers: int = 1
    overwrite: Literal["all", "links", "solutions", "none", True, False] = "all"
    segmentation_kwargs: dict[str, Any] = field(default_factory=dict)
    linking_kwargs: dict[str, Any] = field(default_factory=dict)
    tracking_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class UltrackPipelineCliConfig:
    """Names + constructor kwargs for building an `UltrackPipeline` from CLI flags."""

    segmenters: list[str] = field(default_factory=lambda: ["blob"])
    segmenter_kwargs: list[dict[str, Any]] = field(default_factory=list)
    ultrack_kwargs: dict[str, Any] = field(default_factory=dict)


def _padded_kwargs(names: Sequence[str], kwargs_list: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    padded = list(kwargs_list) + [{}] * max(0, len(names) - len(kwargs_list))
    return padded[: len(names)]


def _apply_subconfig_kwargs(target: object, kwargs: dict[str, Any]) -> None:
    for key, value in kwargs.items():
        setattr(target, key, value)


def _build_main_config(cfg: UltrackPipelineConfig, working_dir: Path):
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


def _segmenter_label_stacks(
    segmenters: Sequence[Segmenter],
    volumes: list[np.ndarray],
    *,
    scale_zyx: np.ndarray,
    mask_radius_vox: float,
) -> list[np.ndarray]:
    shape = volumes[0].shape
    stacks = []
    for segmenter in segmenters:
        labels_by_frame = [
            det.label_image(shape, radius_vox=mask_radius_vox)
            for det in (segmenter.segment(v, scale_zyx=scale_zyx) for v in volumes)
        ]
        stacks.append(np.stack(labels_by_frame, axis=0).astype(np.int32))
    return stacks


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


class UltrackPipeline(TrackingPipeline):
    """Feed one or more `Segmenter` hypotheses into Ultrack and return a `TrackingGraph`."""

    def __init__(
        self,
        segmenters: Segmenter | Sequence[Segmenter],
        config: UltrackPipelineConfig | None = None,
        **overrides,
    ) -> None:
        if isinstance(segmenters, Segmenter):
            self.segmenters: list[Segmenter] = [segmenters]
        else:
            self.segmenters = list(segmenters)
        if not self.segmenters:
            raise ValueError("UltrackPipeline requires at least one segmenter")
        self.config = config or UltrackPipelineConfig(**overrides)

    def run(self, movie: EmbryoMovie, *, t_max: int | None = None) -> TrackingGraph:
        try:
            import ultrack
        except ImportError as exc:
            raise ImportError(_INSTALL_HINT) from exc

        cfg = self.config
        volumes = list(movie.frames(t_max))
        if not volumes:
            return TrackingGraph(nodes=pd.DataFrame(columns=NODE_COLUMNS))

        label_stacks = _segmenter_label_stacks(
            self.segmenters,
            volumes,
            scale_zyx=movie.scale_zyx,
            mask_radius_vox=cfg.mask_radius_vox,
        )
        labels_input = label_stacks[0] if len(label_stacks) == 1 else label_stacks

        if cfg.working_dir is not None:
            main_config = _build_main_config(cfg, cfg.working_dir)
            ultrack.track(
                main_config,
                labels=labels_input,
                sigma=cfg.sigma,
                images=volumes if cfg.use_images else (),
                scale=movie.scale_zyx.tolist(),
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
                scale=movie.scale_zyx.tolist(),
                overwrite=cfg.overwrite,
            )
            tracks_df, _graph = ultrack.to_tracks_layer(
                main_config, include_parents=True, include_node_ids=True
            )
            return _ultrack_solution_to_tracking_graph(tracks_df)


def build_ultrack_pipeline(config: UltrackPipelineCliConfig) -> UltrackPipeline:
    """Build an `UltrackPipeline` from registered segmenter names + kwargs."""
    from cell_tracking.segmentation import SEGMENTERS

    segmenters = [
        SEGMENTERS.create(name, **kwargs)
        for name, kwargs in zip(config.segmenters, _padded_kwargs(config.segmenters, config.segmenter_kwargs))
    ]
    return UltrackPipeline(segmenters, UltrackPipelineConfig(**config.ultrack_kwargs))
