"""Napari-ready conversions for pipeline substep outputs.

`ComposedPipeline.segment()` and `.link()` (see `cell_tracking.pipeline`)
return the same `Detections`/`TrackingGraph` dataclasses used everywhere else
in the pipeline, so intermediate results stay consistent with `.run()` and
every metric/linker. The helpers here turn those into the plain arrays
`napari.Viewer.add_points()` / `add_labels()` / `add_tracks()` expect, so
segmentation and linking can each be inspected interactively.

Napari itself is an optional extra (`pip install -e .[napari]`); nothing in
this module imports it eagerly except `view_pipeline_output()`, which does so
lazily so the rest of the conversions work (and are testable) without it
installed.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import napari

from cell_tracking.types import Detections, TrackingGraph


def detections_to_napari_points(detections_by_frame: Sequence[Detections]) -> np.ndarray:
    """Stack per-frame `Detections` into an `(N, 4)` array of `(t, z, y, x)`.

    Ready for `viewer.add_points(points, name="detections")`.
    """
    if not detections_by_frame:
        return np.zeros((0, 4))

    rows = [
        np.column_stack([np.full(len(det), t), det.positions])
        for t, det in enumerate(detections_by_frame)
        if len(det)
    ]
    if not rows:
        return np.zeros((0, 4))
    return np.concatenate(rows, axis=0).astype(float)


def detections_to_napari_labels(detections_by_frame: Sequence[Detections]) -> np.ndarray | None:
    """Stack per-frame instance-mask `labels` into a `(T, Z, Y, X)` volume.

    Ready for `viewer.add_labels(labels, name="segmentation")`. Returns
    `None` if none of the frames carry a `labels` mask (e.g. the classical
    point-only blob detector) — plot `detections_to_napari_points()` instead.
    """
    if not detections_by_frame or all(det.labels is None for det in detections_by_frame):
        return None

    shape = next(det.labels.shape for det in detections_by_frame if det.labels is not None)
    stack = np.zeros((len(detections_by_frame), *shape), dtype=np.int32)
    for t, det in enumerate(detections_by_frame):
        if det.labels is not None:
            stack[t] = det.labels
    return stack


def tracking_graph_to_napari_tracks(graph: TrackingGraph) -> tuple[np.ndarray, dict[int, list[int]]]:
    """Thin alias for `TrackingGraph.to_napari_tracks()`.

    Kept here so every pipeline-substep-output-to-napari conversion is
    importable from one place (`cell_tracking.viz`).
    """
    return graph.to_napari_tracks()


def tracking_graph_to_napari_points(graph: TrackingGraph) -> np.ndarray:
    """`(N, 4)` array of `(t, z, y, x)` from every node in `graph`.

    Ready for `viewer.add_points(points, name="ground truth")`. Unlike
    `detections_to_napari_points()`, this works directly off a
    `TrackingGraph` (e.g. `EmbryoMovie.ground_truth()`), which has no
    per-frame `Detections` to draw from.
    """
    if graph.nodes.empty:
        return np.zeros((0, 4))
    return graph.nodes[["t", "z", "y", "x"]].to_numpy(dtype=float)


def view_pipeline_output(
    *,
    movie=None,
    detections_by_frame: Sequence[Detections] | None = None,
    tracking_graph: TrackingGraph | None = None,
    ground_truth: TrackingGraph | None = None,
    recompute_positions_from_labels: bool = False,
    viewer=None,
):
    """Open (or add layers to) a napari viewer for pipeline substep outputs.

    Any of `movie`, `detections_by_frame`, `tracking_graph`, `ground_truth`
    may be omitted — pass just the substep(s) you want to inspect, e.g. only
    `detections_by_frame=pipeline.segment(movie)` right after segmenting.

    `ground_truth`, if given, is added as its own `"ground truth centroids"`
    points layer and `"ground truth tracks"` tracks layer (e.g.
    `movie.ground_truth()`), so GT can be inspected alongside a prediction.

    If `recompute_positions_from_labels` is set, every frame in
    `detections_by_frame` that carries a `labels` mask has its displayed
    points rebuilt from that mask's centroids (via `Detections.from_labels()`)
    rather than trusting whatever `positions` are already stored. This only
    affects the points/labels layers built from `detections_by_frame`;
    `tracking_graph`/`ground_truth` are unaffected since a `TrackingGraph`'s
    nodes carry no back-reference to a per-frame label mask to recompute from.

    Requires napari (`pip install -e .[napari]`); imported lazily so the rest
    of this module works without it.
    """

    viewer = viewer or napari.Viewer()

    # `movie.scale_zyx` is micrometres-per-voxel; every points/tracks/image layer
    # must share this same `(t, z, y, x)` scale, or their voxel-index coordinates
    # render misaligned against the physically-scaled image.
    point_scale = [1, *movie.scale_zyx] if movie is not None else None

    if movie is not None:
        viewer.add_image(np.asarray(movie.array), name="movie", scale=point_scale)

    if detections_by_frame is not None:
        if recompute_positions_from_labels:
            detections_by_frame = [
                Detections.from_labels(det.labels) if det.labels is not None else det
                for det in detections_by_frame
            ]

        points = detections_to_napari_points(detections_by_frame)
        viewer.add_points(
            points, name="detections", size=5, out_of_slice_display=True, scale=point_scale
        )

        labels = detections_to_napari_labels(detections_by_frame)
        if labels is not None:
            viewer.add_labels(labels, name="segmentation")

    if tracking_graph is not None:
        data, track_graph = tracking_graph_to_napari_tracks(tracking_graph)
        viewer.add_tracks(data, graph=track_graph, name="tracks", scale=point_scale)

    if ground_truth is not None:
        gt_points = tracking_graph_to_napari_points(ground_truth)
        viewer.add_points(
            gt_points,
            name="ground truth centroids",
            size=5,
            out_of_slice_display=True,
            face_color="cyan",
            scale=point_scale,
        )

        gt_data, gt_track_graph = tracking_graph_to_napari_tracks(ground_truth)
        viewer.add_tracks(
            gt_data, graph=gt_track_graph, name="ground truth tracks", colormap="cyan", scale=point_scale
        )

    return viewer
