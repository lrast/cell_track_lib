"""Orchestrates a full run: raw movie in, `TrackingGraph` out.

Two swappable top-level pipelines share this one contract:
- `ComposedPipeline` — segment every frame independently, then link across
  time. Almost every tool in `notes/pipeline_basis.md` is either a
  `Segmenter` or a `Linker` plugged in here.
- `cell_tracking.joint.ultrack_pipeline.UltrackPipeline` — Ultrack solves
  segmentation-selection and tracking jointly, so it implements
  `TrackingPipeline` directly instead of going through `Segmenter`/`Linker`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from cell_tracking.data import EmbryoMovie
from cell_tracking.segmentation.base import Segmenter
from cell_tracking.tracking.base import Linker
from cell_tracking.types import Detections, TrackingGraph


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


class ComposedPipeline(TrackingPipeline):
    """The default pipeline: an independent `Segmenter` followed by a `Linker`.

    `run()` is the end-to-end entry point, but `segment()` and `link()` are
    exposed separately so each substep's output can be inspected on its own
    (e.g. checking the raw detections before linking them). Both stages'
    outputs are, or convert directly into, plain arrays that
    `cell_tracking.viz` can hand to napari:

        detections = pipeline.segment(movie)
        graph = pipeline.link(detections, movie)
        cell_tracking.viz.view_pipeline_output(
            movie=movie, detections_by_frame=detections, tracking_graph=graph
        )
    """

    def __init__(self, segmenter: Segmenter, linker: Linker) -> None:
        self.segmenter = segmenter
        self.linker = linker

    def segment(self, movie: EmbryoMovie, *, t_max: int | None = None) -> list[Detections]:
        """Run just the segmentation stage: one `Detections` per frame.

        The result stacks into an `(N, 4)` `(t, z, y, x)` point cloud (and, if
        the segmenter produces masks, a `(T, Z, Y, X)` label volume) via
        `cell_tracking.viz.detections_to_napari_points()` /
        `detections_to_napari_labels()`.
        """
        return [self.segmenter.segment(v, scale_zyx=movie.scale_zyx) for v in movie.frames(t_max)]

    def link(
        self,
        detections_by_frame: list[Detections],
        movie: EmbryoMovie,
        *,
        t_max: int | None = None,
    ) -> TrackingGraph:
        """Run just the linking stage over already-computed `Detections`.

        `movie` supplies `scale_zyx` and (for appearance-aware linkers like
        Trackastra) the raw volumes; it must have the same number of frames
        as `detections_by_frame`. The result converts into a napari Tracks
        layer via `TrackingGraph.to_napari_tracks()` /
        `cell_tracking.viz.tracking_graph_to_napari_tracks()`.
        """
        volumes = list(movie.frames(t_max))
        if len(volumes) != len(detections_by_frame):
            raise ValueError(
                f"movie has {len(volumes)} frame(s) but detections_by_frame has "
                f"{len(detections_by_frame)}; pass the same movie/t_max used for segment()"
            )
        return self.linker.link(
            detections_by_frame, scale_zyx=movie.scale_zyx, volumes_by_frame=volumes
        )

    def run(self, movie: EmbryoMovie, *, t_max: int | None = None) -> TrackingGraph:
        # Reads each frame once (rather than delegating to segment() + link(),
        # which would each read the movie independently) since `volumes` is
        # shared between the segmentation and linking passes below.
        volumes = list(movie.frames(t_max))
        detections = [self.segmenter.segment(v, scale_zyx=movie.scale_zyx) for v in volumes]
        return self.linker.link(detections, scale_zyx=movie.scale_zyx, volumes_by_frame=volumes)


@dataclass
class PipelineConfig:
    """Names + constructor kwargs for building a `ComposedPipeline` by name.

    Kept as plain strings/dicts (rather than importing every component's
    dataclass) so it can be built straight from CLI flags or a config file
    without this module depending on every optional tool.
    """

    segmenter: str = "blob"
    segmenter_kwargs: dict[str, Any] = field(default_factory=dict)
    linker: str = "hungarian"
    linker_kwargs: dict[str, Any] = field(default_factory=dict)


def build_pipeline(config: PipelineConfig) -> ComposedPipeline:
    # Imported lazily so building a config object never requires every
    # optional segmenter/linker dependency to be importable.
    from cell_tracking.segmentation import SEGMENTERS
    from cell_tracking.tracking import LINKERS

    segmenter = SEGMENTERS.create(config.segmenter, **config.segmenter_kwargs)
    linker = LINKERS.create(config.linker, **config.linker_kwargs)
    return ComposedPipeline(segmenter=segmenter, linker=linker)
