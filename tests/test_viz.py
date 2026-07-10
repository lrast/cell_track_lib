"""Tests for `cell_tracking.viz.enable_lineage_filters()`'s 'h'/'d' key commands.

Builds real (headless, no `Viewer`/Qt needed) `napari.layers.Points`/`Tracks`
instances directly against a hand-built `TrackingGraph`, matching how
`view_pipeline_output()` wires them up. `napari` stays optional for the rest
of the package, so everything here is skipped if it isn't installed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

napari = pytest.importorskip("napari")

from cell_tracking.types import TrackingGraph  # noqa: E402
from cell_tracking.viz import (  # noqa: E402
    enable_lineage_filters,
    tracking_graph_to_napari_points,
    tracking_graph_to_napari_tracks,
)


@pytest.fixture
def branching_graph() -> TrackingGraph:
    """Two lineages: one that divides twice, one that never divides.

    Lineage A: 0 -> {1, 2} (division), 1 -> {3, 4} (division again).
    Lineage B: 10 -> 11 -> 12, no division.
    """
    nodes = [
        {"node_id": 0, "t": 0, "z": 0.0, "y": 0.0, "x": 0.0, "score": 1.0},
        {"node_id": 1, "t": 1, "z": 0.0, "y": 1.0, "x": 0.0, "score": 1.0},
        {"node_id": 2, "t": 1, "z": 0.0, "y": 2.0, "x": 0.0, "score": 1.0},
        {"node_id": 3, "t": 2, "z": 0.0, "y": 3.0, "x": 0.0, "score": 1.0},
        {"node_id": 4, "t": 2, "z": 0.0, "y": 4.0, "x": 0.0, "score": 1.0},
        {"node_id": 10, "t": 0, "z": 0.0, "y": 10.0, "x": 0.0, "score": 1.0},
        {"node_id": 11, "t": 1, "z": 0.0, "y": 11.0, "x": 0.0, "score": 1.0},
        {"node_id": 12, "t": 2, "z": 0.0, "y": 12.0, "x": 0.0, "score": 1.0},
    ]
    edges = [
        {"source_id": 0, "target_id": 1},
        {"source_id": 0, "target_id": 2},
        {"source_id": 1, "target_id": 3},
        {"source_id": 1, "target_id": 4},
        {"source_id": 10, "target_id": 11},
        {"source_id": 11, "target_id": 12},
    ]
    return TrackingGraph(nodes=pd.DataFrame(nodes), edges=pd.DataFrame(edges))


def _make_layers(graph: TrackingGraph):
    """Build a `(points_layer, tracks_layer)` pair the way `view_pipeline_output()` does."""
    points = tracking_graph_to_napari_points(graph)
    points_layer = napari.layers.Points(
        points, properties={"node_id": graph.nodes["node_id"].to_numpy()}
    )
    data, track_graph = tracking_graph_to_napari_tracks(graph)
    tracks_layer = napari.layers.Tracks(data, graph=track_graph)
    return points_layer, tracks_layer


def _press(layer, key: str) -> None:
    """Simulate pressing `key` while `layer` is the active layer."""
    for key_binding, func in layer.keymap.items():
        if str(key_binding) == key.upper():
            func(layer)
            return
    raise AssertionError(f"no keybinding for {key!r} on {layer}")


def _shown_node_ids(points_layer) -> set[int]:
    node_ids = points_layer.properties["node_id"]
    return {int(n) for n, shown in zip(node_ids, points_layer.shown) if shown}


def _track_node_ids(tracks_layer, graph: TrackingGraph) -> set[int]:
    """Node ids still present in `tracks_layer.data`, resolved via `(t, z, y, x)`.

    A napari `Tracks` layer can't hold zero rows, so `enable_lineage_filters()`
    hides the whole layer (`.visible = False`) instead when nothing should be
    kept; treat that the same as "no node ids shown" here.
    """
    if not tracks_layer.visible:
        return set()
    lookup = {
        (int(row.t), row.z, row.y, row.x): int(row.node_id) for row in graph.nodes.itertuples(index=False)
    }
    return {lookup[(int(t), z, y, x)] for _, t, z, y, x in tracks_layer.data}


def test_all_shown_by_default(branching_graph):
    points_layer, tracks_layer = _make_layers(branching_graph)
    enable_lineage_filters(points_layer, tracks_layer, branching_graph)

    assert _shown_node_ids(points_layer) == {0, 1, 2, 3, 4, 10, 11, 12}
    assert _track_node_ids(tracks_layer, branching_graph) == {0, 1, 2, 3, 4, 10, 11, 12}


def test_divisions_key_keeps_only_dividing_lineage(branching_graph):
    points_layer, tracks_layer = _make_layers(branching_graph)
    enable_lineage_filters(points_layer, tracks_layer, branching_graph)

    _press(points_layer, "d")

    assert _shown_node_ids(points_layer) == {0, 1, 2, 3, 4}
    assert _track_node_ids(tracks_layer, branching_graph) == {0, 1, 2, 3, 4}


def test_divisions_key_toggles_off(branching_graph):
    points_layer, tracks_layer = _make_layers(branching_graph)
    enable_lineage_filters(points_layer, tracks_layer, branching_graph)

    _press(points_layer, "d")
    _press(points_layer, "d")

    assert _shown_node_ids(points_layer) == {0, 1, 2, 3, 4, 10, 11, 12}
    assert _track_node_ids(tracks_layer, branching_graph) == {0, 1, 2, 3, 4, 10, 11, 12}


def test_hide_key_keeps_whole_family_tree_of_selection(branching_graph):
    points_layer, tracks_layer = _make_layers(branching_graph)
    enable_lineage_filters(points_layer, tracks_layer, branching_graph)

    # Select the point for node 3 (a great-grandchild of node 0's division).
    node_ids = list(points_layer.properties["node_id"])
    points_layer.selected_data = {node_ids.index(3)}
    _press(points_layer, "h")

    # Its whole family tree — including sibling branch node 2 and node 4 —
    # should be kept; the unrelated lineage B should be hidden.
    assert _shown_node_ids(points_layer) == {0, 1, 2, 3, 4}
    assert _track_node_ids(tracks_layer, branching_graph) == {0, 1, 2, 3, 4}


def test_hide_key_no_op_when_nothing_selected(branching_graph):
    points_layer, tracks_layer = _make_layers(branching_graph)
    enable_lineage_filters(points_layer, tracks_layer, branching_graph)

    points_layer.selected_data = set()
    _press(points_layer, "h")

    assert _shown_node_ids(points_layer) == {0, 1, 2, 3, 4, 10, 11, 12}
    assert _track_node_ids(tracks_layer, branching_graph) == {0, 1, 2, 3, 4, 10, 11, 12}


def test_hide_key_live_updates_on_reselection(branching_graph):
    points_layer, tracks_layer = _make_layers(branching_graph)
    enable_lineage_filters(points_layer, tracks_layer, branching_graph)

    node_ids = list(points_layer.properties["node_id"])
    points_layer.selected_data = {node_ids.index(10)}
    _press(points_layer, "h")
    assert _shown_node_ids(points_layer) == {10, 11, 12}

    # Re-selecting a different point without re-pressing 'h' should update
    # the filter live.
    points_layer.selected_data = {node_ids.index(0)}
    assert _shown_node_ids(points_layer) == {0, 1, 2, 3, 4}
    assert _track_node_ids(tracks_layer, branching_graph) == {0, 1, 2, 3, 4}


def test_hide_key_toggles_off(branching_graph):
    points_layer, tracks_layer = _make_layers(branching_graph)
    enable_lineage_filters(points_layer, tracks_layer, branching_graph)

    node_ids = list(points_layer.properties["node_id"])
    points_layer.selected_data = {node_ids.index(10)}
    _press(points_layer, "h")
    _press(points_layer, "h")

    assert _shown_node_ids(points_layer) == {0, 1, 2, 3, 4, 10, 11, 12}
    assert _track_node_ids(tracks_layer, branching_graph) == {0, 1, 2, 3, 4, 10, 11, 12}


def test_hide_and_divisions_keys_combine(branching_graph):
    points_layer, tracks_layer = _make_layers(branching_graph)
    enable_lineage_filters(points_layer, tracks_layer, branching_graph)

    # 'd' first: only the dividing lineage (A) remains.
    _press(points_layer, "d")
    assert _shown_node_ids(points_layer) == {0, 1, 2, 3, 4}

    # Selecting a node in lineage B and pressing 'h' combines (AND) with the
    # still-active division filter, leaving nothing.
    node_ids = list(points_layer.properties["node_id"])
    points_layer.selected_data = {node_ids.index(10)}
    _press(points_layer, "h")
    assert _shown_node_ids(points_layer) == set()
    assert tracks_layer.visible is False
    assert _track_node_ids(tracks_layer, branching_graph) == set()

    # Re-selecting a node inside lineage A satisfies both filters again.
    points_layer.selected_data = {node_ids.index(0)}
    assert _shown_node_ids(points_layer) == {0, 1, 2, 3, 4}
    assert tracks_layer.visible is True
    assert _track_node_ids(tracks_layer, branching_graph) == {0, 1, 2, 3, 4}

    # Turning 'h' back off leaves just the 'd' filter active.
    _press(points_layer, "h")
    assert _shown_node_ids(points_layer) == {0, 1, 2, 3, 4}

    # Turning 'd' off too restores full visibility.
    _press(points_layer, "d")
    assert _shown_node_ids(points_layer) == {0, 1, 2, 3, 4, 10, 11, 12}


def test_keybindings_also_work_from_tracks_layer(branching_graph):
    """Pressing the key should work regardless of which of the pair is active."""
    points_layer, tracks_layer = _make_layers(branching_graph)
    enable_lineage_filters(points_layer, tracks_layer, branching_graph)

    _press(tracks_layer, "d")

    assert _shown_node_ids(points_layer) == {0, 1, 2, 3, 4}
    assert _track_node_ids(tracks_layer, branching_graph) == {0, 1, 2, 3, 4}


def test_custom_key_letters(branching_graph):
    points_layer, tracks_layer = _make_layers(branching_graph)
    enable_lineage_filters(points_layer, tracks_layer, branching_graph, hide_key="j", divisions_key="k")

    _press(points_layer, "k")

    assert _shown_node_ids(points_layer) == {0, 1, 2, 3, 4}
