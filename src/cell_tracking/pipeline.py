"""Orchestrates a full run: raw movie in, `TrackingGraph` out.

The pipeline base owns one or more `Segmenter` instances (segmentation
hypotheses) and delegates temporal linking to a swappable `Linker`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from cell_tracking.data import EmbryoMovie
from cell_tracking.segmentation.base import Segmenter
from cell_tracking.tracking.base import Linker
from cell_tracking.types import NODE_COLUMNS, SegmentationHypotheses, TrackingGraph


class TrackingPipeline(ABC):
    """Common interface for anything that turns a movie into a `TrackingGraph`."""

    @abstractmethod
    def run(self, movie: EmbryoMovie, *, t_max: int | None = None) -> TrackingGraph:
        raise NotImplementedError

    def competition_outputs(
        self, movie: EmbryoMovie, *, dataset: str | None = None, t_max: int | None = None
    ) -> pd.DataFrame:
        """Run this pipeline end-to-end and format the result as competition
        submission rows for one dataset.

        Thin wrapper around `run()` + `TrackingGraph.to_submission_rows()`
        that every `TrackingPipeline` subclass gets for free — `dataset`
        defaults to `movie.embryo_id` so the caller usually doesn't need to
        pass it explicitly. To build the full multi-embryo `submission.csv`
        (with its file-wide `id` column), see
        `cell_tracking.submission.build_submission()`.
        """
        graph = self.run(movie, t_max=t_max)
        return graph.to_submission_rows(dataset if dataset is not None else movie.embryo_id)


def _normalize_segmenters(segmenters: Segmenter | Sequence[Segmenter]) -> list[Segmenter]:
    if isinstance(segmenters, Segmenter):
        return [segmenters]
    segmenter_list = list(segmenters)
    if not segmenter_list:
        raise ValueError("Pipeline requires at least one segmenter")
    return segmenter_list


def _validate_linker_for_segmenters(linker: Linker, n_segmenters: int) -> None:
    max_hyp = linker.max_hypotheses
    if max_hyp is not None and n_segmenters > max_hyp:
        raise ValueError(
            f"{type(linker).__name__} accepts at most {max_hyp} segmentation "
            f"hypothesis/hypotheses, got {n_segmenters}"
        )


class Pipeline(TrackingPipeline):
    """Multi-segmenter pipeline: run all segmenters, then link across time.

    `run()` is the end-to-end entry point, but `segment()` and `link()` are
    exposed separately so each substep's output can be inspected on its own
    (e.g. checking raw detections before linking). For a single segmenter and
    a geometric linker like Hungarian, `segment().primary()` is the familiar
    per-frame `list[Detections]`.
    """

    def __init__(
        self,
        segmenters: Segmenter | Sequence[Segmenter],
        linker: Linker,
        *,
        mask_radius_vox: float = 3.0,
    ) -> None:
        self.segmenters = _normalize_segmenters(segmenters)
        self.linker = linker
        self.mask_radius_vox = mask_radius_vox
        _validate_linker_for_segmenters(linker, len(self.segmenters))

    def segment(self, movie: EmbryoMovie, *, t_max: int | None = None) -> SegmentationHypotheses:
        """Run every segmenter on every frame; return all hypotheses."""
        volumes = list(movie.frames(t_max))
        return self._segment_volumes(volumes, scale_zyx=movie.scale_zyx)

    def _segment_volumes(self, volumes: list[np.ndarray], *, scale_zyx: np.ndarray) -> SegmentationHypotheses:
        if not volumes:
            return SegmentationHypotheses(detections_by_hypothesis=[[] for _ in self.segmenters])

        detections_by_hypothesis = [
            [segmenter.segment(v, scale_zyx=scale_zyx) for v in volumes] for segmenter in self.segmenters
        ]
        return SegmentationHypotheses(detections_by_hypothesis=detections_by_hypothesis)

    def link(
        self,
        hypotheses: SegmentationHypotheses,
        movie: EmbryoMovie,
        *,
        t_max: int | None = None,
        volumes: list[np.ndarray] | None = None,
    ) -> TrackingGraph:
        """Run the linker over already-computed segmentation hypotheses."""
        frame_volumes = volumes if volumes is not None else list(movie.frames(t_max))
        n_frames = len(frame_volumes)
        for detections_by_frame in hypotheses.detections_by_hypothesis:
            if len(detections_by_frame) != n_frames:
                raise ValueError(
                    f"movie has {n_frames} frame(s) but a hypothesis has "
                    f"{len(detections_by_frame)}; pass the same movie/t_max used for segment()"
                )

        linker = self.linker
        if linker.needs_label_stacks:
            hypotheses = hypotheses.with_label_stacks(
                frame_volumes, mask_radius_vox=self.mask_radius_vox
            )

        return linker.link(
            hypotheses, scale_zyx=movie.scale_zyx, volumes_by_frame=frame_volumes
        )

    def run(self, movie: EmbryoMovie, *, t_max: int | None = None) -> TrackingGraph:
        volumes = list(movie.frames(t_max))
        hypotheses = self._segment_volumes(volumes, scale_zyx=movie.scale_zyx)
        if not volumes:
            return TrackingGraph(nodes=pd.DataFrame(columns=NODE_COLUMNS))
        return self.link(hypotheses, movie, volumes=volumes)


def _padded_kwargs(names: Sequence[str], kwargs_list: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    padded = list(kwargs_list) + [{}] * max(0, len(names) - len(kwargs_list))
    return padded[: len(names)]


@dataclass
class PipelineConfig:
    """Names + constructor kwargs for building a `Pipeline` by name.

    Kept as plain strings/dicts (rather than importing every component's
    dataclass) so it can be built straight from CLI flags or a config file
    without this module depending on every optional tool.
    """

    segmenters: list[str] = field(default_factory=lambda: ["blob"])
    segmenter_kwargs: list[dict[str, Any]] = field(default_factory=list)
    linker: str = "hungarian"
    linker_kwargs: dict[str, Any] = field(default_factory=dict)
    mask_radius_vox: float = 3.0


def build_pipeline(config: PipelineConfig) -> Pipeline:
    # Imported lazily so building a config object never requires every
    # optional segmenter/linker dependency to be importable.
    from cell_tracking.segmentation import SEGMENTERS
    from cell_tracking.tracking import LINKERS

    segmenters = [
        SEGMENTERS.create(name, **kwargs)
        for name, kwargs in zip(config.segmenters, _padded_kwargs(config.segmenters, config.segmenter_kwargs))
    ]
    linker = LINKERS.create(config.linker, **config.linker_kwargs)
    _validate_linker_for_segmenters(linker, len(segmenters))
    return Pipeline(
        segmenters,
        linker=linker,
        mask_radius_vox=config.mask_radius_vox,
    )
