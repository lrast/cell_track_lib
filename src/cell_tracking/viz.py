"""Napari-ready conversions for pipeline substep outputs.

`Pipeline.segment()` and `.link()` (see `cell_tracking.pipeline`)
return the same `Detections`/`TrackingGraph` dataclasses used everywhere else
in the pipeline, so intermediate results stay consistent with `.run()` and
every metric/linker. The helpers here turn those into the plain arrays
`napari.Viewer.add_points()` / `add_labels()` / `add_tracks()` expect, so
segmentation and linking can each be inspected interactively.

`enable_lineage_filters()` then wires interactive 'h'/'d' key commands onto a
points+tracks layer pair, so lineages can be narrowed down by clicking points
in the viewer — see `view_pipeline_output()`, which sets this up
automatically for every points+tracks pair it builds from a `TrackingGraph`.

Napari itself is an optional extra (`pip install -e .[napari]`); nothing in
this module imports it eagerly except `view_pipeline_output()`, which does so
lazily so the rest of the conversions work (and are testable) without it
installed. `enable_lineage_filters()` only touches napari inside its key
callbacks, for the same reason.
"""
from __future__ import annotations

from typing import Sequence

import networkx as nx
import numpy as np

from cell_tracking.types import Detections, TrackingGraph

_NODE_MATCH_TOL_VOX = 2.0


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


def detections_to_napari_labels(
    detections_by_frame: Sequence[Detections],
    *,
    tracking_graph: TrackingGraph | None = None,
) -> np.ndarray | None:
    """Stack per-frame instance-mask `labels` into a `(T, Z, Y, X)` volume.

    Ready for `viewer.add_labels(labels, name="segmentation")`. Returns
    `None` if none of the frames carry a `labels` mask (e.g. the classical
    point-only blob detector) — plot `detections_to_napari_points()` instead.

    When `tracking_graph` is given, per-frame local label ids are rewritten
    to napari track ids so linked cells keep the same color across frames
    (see `relabel_segmentation_by_tracks()`).
    """
    if not detections_by_frame or all(det.labels is None for det in detections_by_frame):
        return None

    shape = next(det.labels.shape for det in detections_by_frame if det.labels is not None)
    stack = np.zeros((len(detections_by_frame), *shape), dtype=np.int32)
    for t, det in enumerate(detections_by_frame):
        if det.labels is not None:
            stack[t] = det.labels
    if tracking_graph is not None:
        stack = relabel_segmentation_by_tracks(stack, detections_by_frame, tracking_graph)
    return stack


def _local_label_to_node_id(
    graph: TrackingGraph,
    detections_by_frame: Sequence[Detections],
) -> dict[tuple[int, int], int]:
    """Map `(frame_index, mask_label_value)` to `node_id` via mask centroids."""
    from skimage.measure import regionprops

    result: dict[tuple[int, int], int] = {}
    if graph.nodes.empty:
        return result

    nodes_by_t = graph.nodes.groupby("t")
    for t, det in enumerate(detections_by_frame):
        if det.labels is None or det.labels.max() == 0:
            continue
        if t not in nodes_by_t.groups:
            continue

        frame_nodes = nodes_by_t.get_group(t)
        node_positions = frame_nodes[["z", "y", "x"]].to_numpy()
        node_ids = frame_nodes["node_id"].to_numpy()

        candidates: list[tuple[float, int, int]] = []
        for prop in regionprops(det.labels):
            local_label = int(prop.label)
            dists = np.linalg.norm(node_positions - np.asarray(prop.centroid), axis=1)
            j = int(dists.argmin())
            candidates.append((float(dists[j]), local_label, int(node_ids[j])))

        candidates.sort(key=lambda item: item[0])
        used_nodes: set[int] = set()
        for dist, local_label, node_id in candidates:
            if dist <= _NODE_MATCH_TOL_VOX and node_id not in used_nodes:
                result[(t, local_label)] = node_id
                used_nodes.add(node_id)

    return result


def relabel_segmentation_by_tracks(
    labels: np.ndarray,
    detections_by_frame: Sequence[Detections],
    tracking_graph: TrackingGraph,
) -> np.ndarray:
    """Rewrite per-frame label ids to stable napari track ids.

    Local mask label value at frame `t` is matched to a graph node via the
    region's centroid, then mapped to `napari_track_id + 1` (0 stays
    background). Labels with no matching graph node keep their original id.
    """
    label_to_node = _local_label_to_node_id(tracking_graph, detections_by_frame)
    track_id_by_node = tracking_graph.napari_track_id_by_node()

    out = labels.copy()
    for t, det in enumerate(detections_by_frame):
        if det.labels is None:
            continue
        max_label = int(out[t].max())
        if max_label == 0:
            continue
        remap = np.arange(max_label + 1, dtype=np.int32)
        for local_label in np.unique(det.labels):
            local_label = int(local_label)
            if local_label == 0:
                continue
            node_id = label_to_node.get((t, local_label))
            if node_id is not None and node_id in track_id_by_node:
                remap[local_label] = track_id_by_node[node_id] + 1
        out[t] = remap[out[t]]
    return out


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


def _lineage_component_by_node(graph: TrackingGraph) -> dict[int, int]:
    """Map each node_id to an int id for its weakly-connected lineage component.

    Two nodes share a component iff connected by *some* path through the
    graph's edges, direction ignored — i.e. the same family tree: ancestors,
    descendants, and any sibling branch split off by a division anywhere in
    the lineage. This is the unit `enable_lineage_filters()` filters by.
    """
    return {
        int(node_id): comp_idx
        for comp_idx, component in enumerate(nx.weakly_connected_components(graph.to_networkx()))
        for node_id in component
    }


def enable_lineage_filters(
    points_layer,
    tracks_layer,
    graph: TrackingGraph,
    *,
    hide_key: str = "h",
    divisions_key: str = "d",
) -> None:
    """Wire toggleable `hide_key`/`divisions_key` commands onto a points+tracks pair.

    `points_layer` must carry a `"node_id"` property in the same row order as
    its `.data` (as `view_pipeline_output()` sets up for any points layer
    backed by a `TrackingGraph`), and `tracks_layer` must be built from the
    same `graph` (e.g. via `tracking_graph_to_napari_tracks()`), so every
    point/track can be traced back to a node/lineage in `graph`.

    `hide_key` (default `"h"`) toggles showing only the whole lineage(s) of
    the currently `points_layer.selected_data` point(s) — every node in the
    same weakly-connected family tree, including ancestors, descendants, and
    sibling branches split off by a division — hiding everything else in
    both layers. Changing the selection while this filter is active updates
    it live; no need to re-press the key. Pressing it with nothing selected
    is a no-op (with an in-viewer hint) rather than hiding everything.

    `divisions_key` (default `"d"`) toggles showing only lineages that
    contain at least one division (`graph.division_node_ids`).

    Both keys are independent toggles that combine (logical AND) when active
    together, and each is bound on *both* `points_layer` and `tracks_layer`
    so it doesn't matter which of the pair is the active layer when pressed.

    If a filter combination keeps no lineages, `points_layer.shown` still
    empties out normally, but `tracks_layer` is hidden via `.visible = False`
    instead of being given empty `.data` — napari's `Tracks` layer can't
    hold zero rows without raising internally.
    """
    from napari.utils.notifications import show_info

    node_ids = np.asarray(points_layer.properties["node_id"], dtype=int)
    component_of_node = _lineage_component_by_node(graph)
    division_components = {component_of_node[int(n)] for n in graph.division_node_ids}

    full_tracks_data, full_tracks_graph = tracking_graph_to_napari_tracks(graph)
    component_of_track = {
        int(track_id): component_of_node[int(node_id)]
        for node_id, track_id in zip(graph.nodes["node_id"].to_numpy(), full_tracks_data[:, 0])
    }

    state = {"hide_on": False, "divisions_on": False}

    def _kept_components() -> set[int]:
        kept = set(component_of_node.values())
        if state["divisions_on"]:
            kept &= division_components
        if state["hide_on"]:
            selected_nodes = {int(node_ids[i]) for i in points_layer.selected_data}
            kept &= {component_of_node[n] for n in selected_nodes}
        return kept

    def _apply() -> None:
        kept = _kept_components()
        node_components = np.array([component_of_node[n] for n in node_ids])
        points_layer.shown = np.isin(node_components, list(kept))

        keep_track_ids = [tid for tid, comp in component_of_track.items() if comp in kept]
        if keep_track_ids:
            mask = np.isin(full_tracks_data[:, 0], keep_track_ids)
            tracks_layer.data = full_tracks_data[mask]
            tracks_layer.graph = {
                child: parents for child, parents in full_tracks_graph.items() if child in keep_track_ids
            }
            tracks_layer.visible = True
        else:
            # A napari `Tracks` layer can't hold zero rows (its internal
            # manager raises on empty `.data`), so fall back to hiding the
            # whole layer when a filter combination legitimately keeps none.
            tracks_layer.visible = False

    def _toggle_hide(_layer) -> None:
        if not state["hide_on"] and not points_layer.selected_data:
            show_info("Select a point first to hide everything outside its lineage.")
            return
        state["hide_on"] = not state["hide_on"]
        _apply()

    def _toggle_divisions(_layer) -> None:
        state["divisions_on"] = not state["divisions_on"]
        _apply()

    def _on_selection_changed(_event=None) -> None:
        if state["hide_on"]:
            _apply()

    for layer in (points_layer, tracks_layer):
        layer.bind_key(hide_key, _toggle_hide, overwrite=True)
        layer.bind_key(divisions_key, _toggle_divisions, overwrite=True)

    points_layer.selected_data.events.items_changed.connect(_on_selection_changed)


def view_pipeline_output(
    *,
    movie=None,
    detections_by_frame: Sequence[Detections] | None = None,
    tracking_graph: TrackingGraph | None = None,
    ground_truth: TrackingGraph | None = None,
    recompute_positions_from_labels: bool = False,
    hide_key: str = "h",
    divisions_key: str = "d",
    viewer=None,
):
    """Open (or add layers to) a napari viewer for pipeline substep outputs.

    Any of `movie`, `detections_by_frame`, `tracking_graph`, `ground_truth`
    may be omitted — pass just the substep(s) you want to inspect, e.g. only
    `detections_by_frame=pipeline.segment(movie)` right after segmenting.

    `ground_truth`, if given, is added as its own `"ground truth centroids"`
    points layer and `"ground truth tracks"` tracks layer (e.g.
    `movie.ground_truth()`), so GT can be inspected alongside a prediction.

    Every points+tracks pair built from a `TrackingGraph` — `"detections"` +
    `"tracks"` whenever `tracking_graph` is given, and `"ground truth
    centroids"` + `"ground truth tracks"` whenever `ground_truth` is given —
    gets two toggleable key commands wired onto it via
    `enable_lineage_filters()`: `hide_key` (default `"h"`) shows only the
    whole lineage(s) of the currently-selected point(s), hiding everything
    else in both layers, and updates live as the selection changes;
    `divisions_key` (default `"d"`) shows only lineages that contain a
    division (`TrackingGraph.division_node_ids`). Both combine (logical AND)
    when toggled on together. Pass different letters if either ever
    conflicts with something else bound in your napari session.

    Whenever `tracking_graph` is given, the `"detections"` points layer is
    built from `tracking_graph.nodes` (via `tracking_graph_to_napari_points()`)
    rather than from `detections_by_frame`, so every point carries a
    `node_id` property the lineage filters can key off of. Because of this,
    `recompute_positions_from_labels` only affects the points layer when no
    `tracking_graph` is given — once a graph exists, its own stored
    positions are what get shown. `ground_truth`'s points are always
    graph-backed the same way. When both `detections_by_frame` and
    `tracking_graph` are given, the `"segmentation"` labels layer is
    relabeled by napari track id so linked cells keep the same color across
    frames; pass only `detections_by_frame` to keep raw per-frame label ids.

    Requires napari (`pip install -e .[napari]`); imported lazily so the rest
    of this module works without it.
    """
    import napari

    viewer = viewer or napari.Viewer()

    # `movie.scale_zyx` is micrometres-per-voxel; every points/tracks/image layer
    # must share this same `(t, z, y, x)` scale, or their voxel-index coordinates
    # render misaligned against the physically-scaled image.
    point_scale = [1, *movie.scale_zyx] if movie is not None else None

    if movie is not None:
        viewer.add_image(np.asarray(movie.array), name="movie", scale=point_scale)

    points_layer = None
    if detections_by_frame is not None or tracking_graph is not None:
        if tracking_graph is not None:
            # Graph-backed (rather than detections_by_frame-derived) so each
            # point carries a `node_id` property `enable_lineage_filters()`
            # can trace back to a lineage.
            points = tracking_graph_to_napari_points(tracking_graph)
            points_properties = {"node_id": tracking_graph.nodes["node_id"].to_numpy()}
        else:
            if recompute_positions_from_labels:
                detections_by_frame = [
                    Detections.from_labels(det.labels) if det.labels is not None else det
                    for det in detections_by_frame
                ]
            points = detections_to_napari_points(detections_by_frame)
            points_properties = None

        points_layer = viewer.add_points(
            points,
            name="detections",
            size=5,
            out_of_slice_display=False,
            scale=point_scale,
            properties=points_properties,
        )

        if detections_by_frame is not None:
            labels = detections_to_napari_labels(
                detections_by_frame, tracking_graph=tracking_graph
            )
            if labels is not None:
                viewer.add_labels(labels, name="segmentation", scale=point_scale)

    if tracking_graph is not None:
        data, track_graph = tracking_graph_to_napari_tracks(tracking_graph)
        tracks_layer = viewer.add_tracks(data, graph=track_graph, name="tracks", scale=point_scale)
        enable_lineage_filters(
            points_layer, tracks_layer, tracking_graph, hide_key=hide_key, divisions_key=divisions_key
        )

    if ground_truth is not None:
        gt_points = tracking_graph_to_napari_points(ground_truth)
        gt_points_layer = viewer.add_points(
            gt_points,
            name="ground truth centroids",
            size=5,
            out_of_slice_display=False,
            scale=point_scale,
            face_color="cyan",
            properties={"node_id": ground_truth.nodes["node_id"].to_numpy()},
        )

        gt_data, gt_track_graph = tracking_graph_to_napari_tracks(ground_truth)
        gt_tracks_layer = viewer.add_tracks(
            gt_data, graph=gt_track_graph, name="ground truth tracks", colormap="cyan", scale=point_scale
        )
        enable_lineage_filters(
            gt_points_layer, gt_tracks_layer, ground_truth, hide_key=hide_key, divisions_key=divisions_key
        )

    return viewer
