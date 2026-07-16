"""Tests for `Pipeline`'s substeps and their napari-ready conversions.

Uses the dependency-light `blob` segmenter + `hungarian` linker (both core
dependencies, no torch/tensorflow) on a small synthetic movie, so these run
without any real dataset or SOTA-tier install.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cell_tracking.pipeline import Pipeline, PipelineConfig, build_pipeline
from cell_tracking.segmentation.blob import BlobDetectorConfig, ClassicalBlobDetector
from cell_tracking.tracking.hungarian import HungarianLinker
from cell_tracking.tracking.ultrack_linker import UltrackLinker
from cell_tracking.types import Detections, TrackingGraph
from cell_tracking.viz import (
    detections_to_napari_labels,
    detections_to_napari_points,
    relabel_segmentation_by_tracks,
    tracking_graph_to_napari_points,
    tracking_graph_to_napari_tracks,
)

from tests.conftest import ultrack_integration_available

_ultrack_skip = pytest.mark.skipif(
    not ultrack_integration_available(),
    reason="ultrack ILP integration unavailable in this environment",
)


@pytest.fixture
def pipeline() -> Pipeline:
    return Pipeline(ClassicalBlobDetector(), linker=HungarianLinker())


def test_segment_returns_one_detections_per_frame(pipeline, synthetic_movie):
    hypotheses = pipeline.segment(synthetic_movie)
    detections = hypotheses.primary()

    assert len(detections) == synthetic_movie.n_frames
    assert all(isinstance(d, Detections) for d in detections)
    # Both synthetic blobs should be picked up in every frame.
    assert all(len(d) == 2 for d in detections)


def test_segment_respects_t_max(pipeline, synthetic_movie):
    hypotheses = pipeline.segment(synthetic_movie, t_max=2)
    assert len(hypotheses.primary()) == 2


def test_link_produces_tracking_graph(pipeline, synthetic_movie):
    hypotheses = pipeline.segment(synthetic_movie)
    graph = pipeline.link(hypotheses, synthetic_movie)

    detections = hypotheses.primary()
    assert isinstance(graph, TrackingGraph)
    assert graph.n_nodes == sum(len(d) for d in detections)
    # Two drifting nuclei, 3 frames -> 2 edges per consecutive frame pair.
    assert graph.n_edges == 4


def test_link_rejects_mismatched_frame_count(pipeline, synthetic_movie):
    hypotheses = pipeline.segment(synthetic_movie, t_max=2)
    with pytest.raises(ValueError, match="frame"):
        pipeline.link(hypotheses, synthetic_movie, t_max=3)


def test_pipeline_rejects_multi_segmenter_with_hungarian():
    with pytest.raises(ValueError, match="HungarianLinker accepts at most 1"):
        Pipeline([ClassicalBlobDetector(), ClassicalBlobDetector()], linker=HungarianLinker())


def test_build_pipeline_ultrack():
    pipeline = build_pipeline(PipelineConfig(segmenters=["blob"], linker="ultrack"))
    assert isinstance(pipeline, Pipeline)
    assert len(pipeline.segmenters) == 1
    assert isinstance(pipeline.linker, UltrackLinker)


def test_build_pipeline_rejects_multi_segmenter_with_hungarian():
    with pytest.raises(ValueError, match="HungarianLinker accepts at most 1"):
        build_pipeline(PipelineConfig(segmenters=["blob", "blob"], linker="hungarian"))


@_ultrack_skip
def test_ultrack_single_hypothesis(synthetic_movie):
    pipeline = Pipeline(ClassicalBlobDetector(), linker=UltrackLinker())
    graph = pipeline.run(synthetic_movie)

    assert isinstance(graph, TrackingGraph)
    assert graph.n_nodes >= 4
    assert graph.n_edges >= 2
    assert set(graph.nodes["t"]) <= {0, 1, 2}


@_ultrack_skip
def test_ultrack_multi_hypothesis(synthetic_movie):
    segmenters = [
        ClassicalBlobDetector(),
        ClassicalBlobDetector(BlobDetectorConfig(xy_downsample=2)),
    ]
    pipeline = Pipeline(segmenters, linker=UltrackLinker())
    graph = pipeline.run(synthetic_movie)

    assert isinstance(graph, TrackingGraph)
    assert graph.n_nodes >= 4
    assert graph.n_edges >= 2


def test_competition_outputs_defaults_dataset_to_embryo_id(pipeline, synthetic_movie):
    rows = pipeline.competition_outputs(synthetic_movie)

    assert list(rows.columns) == ["dataset", "row_type", "node_id", "t", "z", "y", "x", "source_id", "target_id"]
    assert set(rows["dataset"]) == {synthetic_movie.embryo_id}


def test_competition_outputs_matches_run_plus_to_submission_rows(pipeline, synthetic_movie):
    graph = pipeline.run(synthetic_movie)
    expected = graph.to_submission_rows(synthetic_movie.embryo_id)

    rows = pipeline.competition_outputs(synthetic_movie)

    pd.testing.assert_frame_equal(rows, expected)


def test_competition_outputs_respects_explicit_dataset(pipeline, synthetic_movie):
    rows = pipeline.competition_outputs(synthetic_movie, dataset="some_other_id")
    assert set(rows["dataset"]) == {"some_other_id"}


def test_competition_outputs_has_one_node_block_and_one_edge_block(pipeline, synthetic_movie):
    graph = pipeline.run(synthetic_movie)
    rows = pipeline.competition_outputs(synthetic_movie)

    assert (rows["row_type"] == "node").sum() == graph.n_nodes
    assert (rows["row_type"] == "edge").sum() == graph.n_edges
    # Sentinel columns are -1 on rows where they don't apply.
    node_rows = rows[rows["row_type"] == "node"]
    edge_rows = rows[rows["row_type"] == "edge"]
    assert (node_rows["source_id"] == -1).all() and (node_rows["target_id"] == -1).all()
    assert (edge_rows["node_id"] == -1).all()


def test_run_matches_segment_then_link(pipeline, synthetic_movie):
    hypotheses = pipeline.segment(synthetic_movie)
    via_substeps = pipeline.link(hypotheses, synthetic_movie)
    via_run = pipeline.run(synthetic_movie)

    pd_testing_cols = ["node_id", "t", "z", "y", "x"]
    assert via_substeps.nodes[pd_testing_cols].equals(via_run.nodes[pd_testing_cols])
    assert via_substeps.edges.equals(via_run.edges)


def test_detections_to_napari_points_shape(pipeline, synthetic_movie):
    detections = pipeline.segment(synthetic_movie).primary()
    points = detections_to_napari_points(detections)

    n_total = sum(len(d) for d in detections)
    assert points.shape == (n_total, 4)
    # Column 0 is the frame index t, and should span every frame present.
    assert set(points[:, 0]) == {0.0, 1.0, 2.0}


def test_detections_to_napari_points_empty():
    assert detections_to_napari_points([]).shape == (0, 4)
    empty_det = Detections(positions=np.zeros((0, 3)), scores=np.zeros(0))
    assert detections_to_napari_points([empty_det]).shape == (0, 4)


def test_detections_to_napari_labels_none_for_point_only_detections(pipeline, synthetic_movie):
    # ClassicalBlobDetector never sets `labels`.
    detections = pipeline.segment(synthetic_movie).primary()
    assert detections_to_napari_labels(detections) is None


def test_detections_to_napari_labels_stacks_masks():
    shape = (4, 5, 5)
    labels_t0 = np.zeros(shape, dtype=np.int32)
    labels_t0[1, 2, 2] = 1
    labels_t1 = np.zeros(shape, dtype=np.int32)
    labels_t1[2, 3, 3] = 1

    det_t0 = Detections(positions=[[1, 2, 2]], scores=[1.0], labels=labels_t0)
    det_t1 = Detections(positions=[[2, 3, 3]], scores=[1.0], labels=labels_t1)

    stack = detections_to_napari_labels([det_t0, det_t1])
    assert stack.shape == (2, *shape)
    np.testing.assert_array_equal(stack[0], labels_t0)
    np.testing.assert_array_equal(stack[1], labels_t1)


def test_detections_from_labels_matches_region_centroids():
    shape = (4, 6, 6)
    labels = np.zeros(shape, dtype=np.int32)
    labels[1, 1:3, 1:3] = 1  # centroid (1, 1.5, 1.5)
    labels[2, 4:6, 4:6] = 2  # centroid (2, 4.5, 4.5)

    detections = Detections.from_labels(labels)

    assert len(detections) == 2
    np.testing.assert_allclose(detections.positions, [[1, 1.5, 1.5], [2, 4.5, 4.5]])
    np.testing.assert_array_equal(detections.scores, [1.0, 1.0])
    np.testing.assert_array_equal(detections.labels, labels)


def test_detections_from_labels_uses_mean_intensity_as_score():
    shape = (2, 4, 4)
    labels = np.zeros(shape, dtype=np.int32)
    labels[0, 0:2, 0:2] = 1
    intensity = np.zeros(shape, dtype=np.float32)
    intensity[0, 0:2, 0:2] = 5.0

    detections = Detections.from_labels(labels, intensity_image=intensity)

    np.testing.assert_allclose(detections.scores, [5.0])


def test_detections_from_labels_empty():
    detections = Detections.from_labels(np.zeros((3, 4, 4), dtype=np.int32))
    assert len(detections) == 0


def test_tracking_graph_to_napari_points_shape(pipeline, synthetic_movie):
    hypotheses = pipeline.segment(synthetic_movie)
    graph = pipeline.link(hypotheses, synthetic_movie)

    points = tracking_graph_to_napari_points(graph)

    assert points.shape == (graph.n_nodes, 4)
    np.testing.assert_array_equal(points, graph.nodes[["t", "z", "y", "x"]].to_numpy(dtype=float))


def test_tracking_graph_to_napari_points_empty():
    empty_graph = TrackingGraph(nodes=pd.DataFrame())
    assert tracking_graph_to_napari_points(empty_graph).shape == (0, 4)


def test_tracking_graph_to_napari_tracks_no_division(pipeline, synthetic_movie):
    hypotheses = pipeline.segment(synthetic_movie)
    graph = pipeline.link(hypotheses, synthetic_movie)

    data, track_graph = tracking_graph_to_napari_tracks(graph)

    assert data.shape == (graph.n_nodes, 5)  # [track_id, t, z, y, x]
    # Two independent, non-dividing lineages -> exactly 2 track ids, no branches.
    assert len(set(data[:, 0])) == 2
    assert track_graph == {}
    # Each track id must have strictly increasing t (napari's Tracks requirement).
    for track_id in set(data[:, 0]):
        ts = sorted(data[data[:, 0] == track_id][:, 1])
        assert ts == sorted(set(ts))


def test_tracking_graph_to_napari_tracks_with_division():
    # node 0 (t=0) divides into nodes 1 and 2 (t=1).
    nodes = [
        {"node_id": 0, "t": 0, "z": 0.0, "y": 0.0, "x": 0.0, "score": 1.0},
        {"node_id": 1, "t": 1, "z": 0.0, "y": 0.0, "x": 0.0, "score": 1.0},
        {"node_id": 2, "t": 1, "z": 0.0, "y": 1.0, "x": 0.0, "score": 1.0},
    ]
    edges = [{"source_id": 0, "target_id": 1}, {"source_id": 0, "target_id": 2}]
    graph = TrackingGraph(nodes=pd.DataFrame(nodes), edges=pd.DataFrame(edges))

    data, track_graph = tracking_graph_to_napari_tracks(graph)

    # 3 distinct track ids: the parent branch, and one new id per daughter.
    track_id_by_node = dict(zip(graph.nodes["node_id"], data[:, 0]))
    parent_track = track_id_by_node[0]
    daughter_tracks = {track_id_by_node[1], track_id_by_node[2]}
    assert len(daughter_tracks) == 2
    assert parent_track not in daughter_tracks

    for daughter_track in daughter_tracks:
        assert track_graph[daughter_track] == [parent_track]


def test_tracking_graph_to_napari_tracks_empty():
    empty_graph = TrackingGraph(nodes=pd.DataFrame())
    data, track_graph = tracking_graph_to_napari_tracks(empty_graph)
    assert data.shape == (0, 5)
    assert track_graph == {}


def test_relabel_segmentation_stable_across_frames():
    shape = (4, 8, 8)
    labels_t0 = np.zeros(shape, dtype=np.int32)
    labels_t0[1, 2, 2] = 1
    labels_t1 = np.zeros(shape, dtype=np.int32)
    labels_t1[2, 3, 3] = 3  # same cell, but third of three detections at this frame

    det_t0 = Detections(positions=[[1, 2, 2]], scores=[1.0], labels=labels_t0)
    det_t1 = Detections(
        positions=[[0, 0, 0], [0, 0, 1], [2, 3, 3]],
        scores=[1.0, 1.0, 1.0],
        labels=labels_t1,
    )
    detections = [det_t0, det_t1]

    nodes = [
        {"node_id": 0, "t": 0, "z": 1.0, "y": 2.0, "x": 2.0, "score": 1.0},
        {"node_id": 1, "t": 1, "z": 0.0, "y": 0.0, "x": 0.0, "score": 1.0},
        {"node_id": 2, "t": 1, "z": 0.0, "y": 0.0, "x": 1.0, "score": 1.0},
        {"node_id": 3, "t": 1, "z": 2.0, "y": 3.0, "x": 3.0, "score": 1.0},
    ]
    edges = [
        {"source_id": 0, "target_id": 3},
        {"source_id": 1, "target_id": 2},
    ]
    graph = TrackingGraph(nodes=pd.DataFrame(nodes), edges=pd.DataFrame(edges))

    relabeled = detections_to_napari_labels(detections, tracking_graph=graph)

    assert relabeled[0, 1, 2, 2] == relabeled[1, 2, 3, 3] == 1


def test_relabel_segmentation_splits_at_division():
    shape = (4, 6, 6)
    labels_t0 = np.zeros(shape, dtype=np.int32)
    labels_t0[0, 0, 0] = 1
    labels_t1 = np.zeros(shape, dtype=np.int32)
    labels_t1[0, 0, 0] = 1
    labels_t1[0, 1, 0] = 2

    det_t0 = Detections(positions=[[0, 0, 0]], scores=[1.0], labels=labels_t0)
    det_t1 = Detections(positions=[[0, 0, 0], [0, 1, 0]], scores=[1.0, 1.0], labels=labels_t1)
    detections = [det_t0, det_t1]

    nodes = [
        {"node_id": 0, "t": 0, "z": 0.0, "y": 0.0, "x": 0.0, "score": 1.0},
        {"node_id": 1, "t": 1, "z": 0.0, "y": 0.0, "x": 0.0, "score": 1.0},
        {"node_id": 2, "t": 1, "z": 0.0, "y": 1.0, "x": 0.0, "score": 1.0},
    ]
    edges = [{"source_id": 0, "target_id": 1}, {"source_id": 0, "target_id": 2}]
    graph = TrackingGraph(nodes=pd.DataFrame(nodes), edges=pd.DataFrame(edges))
    track_id_by_node = graph.napari_track_id_by_node()

    stack = detections_to_napari_labels(detections)
    relabeled = relabel_segmentation_by_tracks(stack, detections, graph)

    assert relabeled[0, 0, 0, 0] == track_id_by_node[0] + 1
    assert relabeled[1, 0, 0, 0] == track_id_by_node[1] + 1
    assert relabeled[1, 0, 1, 0] == track_id_by_node[2] + 1
    assert relabeled[1, 0, 0, 0] != relabeled[1, 0, 1, 0]


def test_relabel_segmentation_keeps_local_id_for_unlinked_detection():
    shape = (4, 5, 5)
    labels_t0 = np.zeros(shape, dtype=np.int32)
    labels_t0[1, 2, 2] = 1
    labels_t0[2, 3, 3] = 2

    det_t0 = Detections(
        positions=[[1, 2, 2], [2, 3, 3]],
        scores=[1.0, 1.0],
        labels=labels_t0,
    )
    graph = TrackingGraph(
        nodes=pd.DataFrame(
            [{"node_id": 0, "t": 0, "z": 1.0, "y": 2.0, "x": 2.0, "score": 1.0}]
        )
    )

    stack = detections_to_napari_labels([det_t0])
    relabeled = relabel_segmentation_by_tracks(stack, [det_t0], graph)

    assert relabeled[0, 1, 2, 2] == 1
    assert relabeled[0, 2, 3, 3] == 2


def test_relabel_segmentation_handles_non_contiguous_label_ids():
    shape = (4, 6, 6)
    labels_t0 = np.zeros(shape, dtype=np.int32)
    labels_t0[1, 1, 1] = 1
    labels_t0[2, 2, 2] = 5
    labels_t1 = np.zeros(shape, dtype=np.int32)
    labels_t1[1, 1, 1] = 2
    labels_t1[2, 2, 2] = 7

    det_t0 = Detections.from_labels(labels_t0)
    det_t1 = Detections.from_labels(labels_t1)
    detections = [det_t0, det_t1]

    nodes = [
        {"node_id": 0, "t": 0, "z": 1.0, "y": 1.0, "x": 1.0, "score": 1.0},
        {"node_id": 1, "t": 0, "z": 2.0, "y": 2.0, "x": 2.0, "score": 1.0},
        {"node_id": 2, "t": 1, "z": 1.0, "y": 1.0, "x": 1.0, "score": 1.0},
        {"node_id": 3, "t": 1, "z": 2.0, "y": 2.0, "x": 2.0, "score": 1.0},
    ]
    edges = [{"source_id": 0, "target_id": 2}, {"source_id": 1, "target_id": 3}]
    graph = TrackingGraph(nodes=pd.DataFrame(nodes), edges=pd.DataFrame(edges))

    relabeled = detections_to_napari_labels(detections, tracking_graph=graph)

    assert relabeled[0, 1, 1, 1] == relabeled[1, 1, 1, 1]
    assert relabeled[0, 2, 2, 2] == relabeled[1, 2, 2, 2]
    assert relabeled[0, 1, 1, 1] != relabeled[0, 2, 2, 2]


def test_relabel_segmentation_tolerates_centroid_offset():
    shape = (4, 5, 5)
    labels_t0 = np.zeros(shape, dtype=np.int32)
    labels_t0[1, 2, 2] = 1
    labels_t1 = np.zeros(shape, dtype=np.int32)
    labels_t1[2, 3, 3] = 1

    det_t0 = Detections(positions=[[1, 2, 2]], scores=[1.0], labels=labels_t0)
    det_t1 = Detections(positions=[[2, 3, 3]], scores=[1.0], labels=labels_t1)
    detections = [det_t0, det_t1]

    nodes = pd.DataFrame(
        [
            {"node_id": 0, "t": 0, "z": 1.5, "y": 2.5, "x": 2.5, "score": 1.0},
            {"node_id": 1, "t": 1, "z": 2.5, "y": 3.5, "x": 3.5, "score": 1.0},
        ]
    )
    edges = pd.DataFrame([{"source_id": 0, "target_id": 1}])
    graph = TrackingGraph(nodes=nodes, edges=edges)

    relabeled = detections_to_napari_labels(detections, tracking_graph=graph)

    assert relabeled[0, 1, 2, 2] == relabeled[1, 2, 3, 3] == 1
