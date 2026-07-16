"""Data contracts shared by every pipeline stage.

Keeping these dataclasses small and stage-agnostic is what lets
segmenters, linkers, pipelines, and metrics be swapped independently:
as long as a component produces/consumes `Detections`, `SegmentationHypotheses`,
and `TrackingGraph`, it slots into `cell_tracking.pipeline` without any other
code changing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

NODE_COLUMNS = ["node_id", "t", "z", "y", "x", "score"]
EDGE_COLUMNS = ["source_id", "target_id"]


@dataclass
class Detections:
    """Candidate cell detections for a single frame.

    Attributes:
        positions: `(N, 3)` array of `(z, y, x)` voxel coordinates.
        scores: `(N,)` confidence/intensity scores, higher = more confident.
        labels: optional `(Z, Y, X)` integer label image, where label `i + 1`
            corresponds to `positions[i]`. Present when the segmenter produces
            instance masks (e.g. Cellpose); `None` for point-only detectors
            (e.g. the classical blob detector). Mask-consuming components
            (Trackastra, Ultrack) that need labels but only got points can
            synthesize one with `label_image()`.
    """

    positions: np.ndarray
    scores: np.ndarray
    labels: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=float).reshape(-1, 3)
        self.scores = np.asarray(self.scores, dtype=float).reshape(-1)
        if len(self.positions) != len(self.scores):
            raise ValueError(
                f"positions ({len(self.positions)}) and scores ({len(self.scores)}) "
                "must have the same length"
            )

    def __len__(self) -> int:
        return len(self.positions)

    @classmethod
    def from_labels(cls, labels: np.ndarray, *, intensity_image: np.ndarray | None = None) -> "Detections":
        """Build `Detections` from a label image via each region's centroid.

        The inverse of `label_image()`. One row per labeled region, ordered
        by label id (row `i` <-> label `i + 1`, matching `label_image()`'s
        convention). `scores` is each region's mean intensity if
        `intensity_image` is given, else `1.0`. Shared by every
        mask-producing segmenter (Cellpose, StarDist) so centroid extraction
        lives in one place, and usable directly on any other generated
        segmentation (e.g. a label volume with no `Detections` built for it
        yet).
        """
        from skimage.measure import regionprops

        if labels.max() == 0:
            return cls(positions=np.zeros((0, 3)), scores=np.zeros(0), labels=labels)

        props = regionprops(labels, intensity_image=intensity_image)
        positions = np.array([p.centroid for p in props])
        scores = (
            np.array([p.mean_intensity for p in props])
            if intensity_image is not None
            else np.ones(len(props))
        )
        return cls(positions=positions, scores=scores, labels=labels)

    def label_image(self, shape: tuple[int, int, int], radius_vox: float = 3.0) -> np.ndarray:
        """Return a label image, rasterizing points into small balls if needed.

        This lets mask-only components (Trackastra, Ultrack) run on top of any
        point-only detector, not just segmenters that natively produce masks.
        """
        if self.labels is not None:
            return self.labels

        labels = np.zeros(shape, dtype=np.int32)
        if len(self) == 0:
            return labels

        r = int(np.ceil(radius_vox))
        zz, yy, xx = np.mgrid[-r : r + 1, -r : r + 1, -r : r + 1]
        offsets = np.stack([zz, yy, xx], axis=-1).reshape(-1, 3)
        offsets = offsets[np.linalg.norm(offsets, axis=1) <= radius_vox]

        for i, center in enumerate(self.positions):
            voxels = np.round(center).astype(int) + offsets
            in_bounds = np.all((voxels >= 0) & (voxels < np.array(shape)), axis=1)
            voxels = voxels[in_bounds]
            labels[voxels[:, 0], voxels[:, 1], voxels[:, 2]] = i + 1
        return labels


@dataclass
class SegmentationHypotheses:
    """Per-segmenter detection streams over time, optionally with label volumes.

    The pipeline base always produces this structure: one ``list[Detections]``
    per registered segmenter (index = hypothesis). Linkers declare how many
    hypotheses they accept via ``Linker.max_hypotheses``; Ultrack consumes all
    of them, while Hungarian/Trackastra use only the first.
    """

    detections_by_hypothesis: list[list[Detections]]
    label_stacks: list[np.ndarray] | None = None

    def __post_init__(self) -> None:
        if not self.detections_by_hypothesis:
            raise ValueError("SegmentationHypotheses requires at least one hypothesis")

    @property
    def n_hypotheses(self) -> int:
        return len(self.detections_by_hypothesis)

    def primary(self) -> list[Detections]:
        """The first (and often only) segmentation hypothesis."""
        return self.detections_by_hypothesis[0]

    def with_label_stacks(
        self,
        volumes: list[np.ndarray],
        *,
        mask_radius_vox: float,
    ) -> SegmentationHypotheses:
        """Return a copy with ``(T, Z, Y, X)`` label stacks built for each hypothesis."""
        if self.label_stacks is not None:
            return self
        if not volumes:
            return SegmentationHypotheses(
                detections_by_hypothesis=self.detections_by_hypothesis,
                label_stacks=[],
            )

        shape = volumes[0].shape
        stacks = []
        for detections_by_frame in self.detections_by_hypothesis:
            labels_by_frame = [
                det.label_image(shape, radius_vox=mask_radius_vox).copy() for det in detections_by_frame
            ]
            stacks.append(np.stack(labels_by_frame, axis=0).astype(np.int32, copy=False))
        return SegmentationHypotheses(
            detections_by_hypothesis=self.detections_by_hypothesis,
            label_stacks=stacks,
        )


@dataclass
class TrackingGraph:
    """A lineage graph: detections over time, linked frame-to-frame.

    `nodes` has columns `[node_id, t, z, y, x, score]` (one row per detection);
    `edges` has columns `[source_id, target_id]` (a node at time `t` linked to
    itself, or a daughter, at `t + 1`). This mirrors the `geff` ground-truth
    format and the competition's submission schema, so every stage output is
    directly scorable and exportable.
    """

    nodes: pd.DataFrame
    edges: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=EDGE_COLUMNS))

    def __post_init__(self) -> None:
        self.nodes = self.nodes.reindex(columns=NODE_COLUMNS)
        self.edges = self.edges.reindex(columns=EDGE_COLUMNS)
        if not self.edges.empty:
            self.edges = self.edges.astype({"source_id": int, "target_id": int})
        if not self.nodes.empty:
            self.nodes = self.nodes.astype({"node_id": int, "t": int})

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    @property
    def division_node_ids(self) -> set[int]:
        """Node ids with two or more outgoing edges (mitosis events)."""
        if self.edges.empty:
            return set()
        out_degree = self.edges.groupby("source_id").size()
        return set(out_degree[out_degree > 1].index)

    def to_networkx(self) -> nx.DiGraph:
        graph = nx.DiGraph()
        for row in self.nodes.itertuples(index=False):
            graph.add_node(
                int(row.node_id), t=int(row.t), z=float(row.z), y=float(row.y), x=float(row.x)
            )
        for row in self.edges.itertuples(index=False):
            graph.add_edge(int(row.source_id), int(row.target_id))
        return graph

    @classmethod
    def from_networkx(cls, graph: nx.DiGraph) -> "TrackingGraph":
        nodes = pd.DataFrame(
            [
                {
                    "node_id": int(n),
                    "t": int(d["t"]),
                    "z": float(d["z"]),
                    "y": float(d["y"]),
                    "x": float(d["x"]),
                    "score": float(d.get("score", 1.0)),
                }
                for n, d in graph.nodes(data=True)
            ],
            columns=NODE_COLUMNS,
        )
        edges = pd.DataFrame(
            [{"source_id": int(u), "target_id": int(v)} for u, v in graph.edges()],
            columns=EDGE_COLUMNS,
        )
        return cls(nodes=nodes, edges=edges)

    def napari_track_id_by_node(self) -> dict[int, int]:
        """Map each `node_id` to its napari-compatible unbranched track id.

        A cell keeps one id along a single path through time; a new id is
        minted for every daughter right after a division (parent out-degree
        > 1). Shared by `to_napari_tracks()` and segmentation relabeling in
        `cell_tracking.viz`.
        """
        return self._napari_track_assignment()[0]

    def _napari_track_assignment(self) -> tuple[dict[int, int], dict[int, int]]:
        if self.nodes.empty:
            return {}, {}

        digraph = self.to_networkx()
        out_degree = dict(digraph.out_degree())

        track_id_by_node: dict[int, int] = {}
        parent_track_of: dict[int, int] = {}
        next_track_id = 0

        # Assign ids in temporal order so every parent is resolved before its children.
        for node_id in self.nodes.sort_values("t")["node_id"]:
            node_id = int(node_id)
            preds = list(digraph.predecessors(node_id))
            if not preds:
                track_id_by_node[node_id] = next_track_id
                next_track_id += 1
                continue

            parent = preds[0]
            parent_track = track_id_by_node[parent]
            if out_degree[parent] > 1:
                track_id_by_node[node_id] = next_track_id
                parent_track_of[next_track_id] = parent_track
                next_track_id += 1
            else:
                track_id_by_node[node_id] = parent_track

        return track_id_by_node, parent_track_of

    def to_napari_tracks(self) -> tuple[np.ndarray, dict[int, list[int]]]:
        """Convert to the `(data, graph)` pair `napari.Viewer.add_tracks()` expects.

        `data` is an `(N, 5)` array with columns `[track_id, t, z, y, x]`, one
        row per node. Napari requires each `track_id` to trace a single
        unbranched path through time, so a new id is minted for every node
        right after a division (a parent with 2+ outgoing edges); `graph`
        then maps each such new id to its parent track's id so napari can
        still draw the lineage branch connecting them.
        """
        if self.nodes.empty:
            return np.zeros((0, 5)), {}

        track_id_by_node, parent_track_of = self._napari_track_assignment()
        track_ids = self.nodes["node_id"].map(track_id_by_node)
        data = self.nodes.assign(track_id=track_ids)[["track_id", "t", "z", "y", "x"]].to_numpy(
            dtype=float
        )
        graph = {child: [parent] for child, parent in parent_track_of.items()}
        return data, graph

    def to_submission_rows(self, dataset: str) -> pd.DataFrame:
        """Long-format rows matching the competition's submission schema:
        `dataset,row_type,node_id,t,z,y,x,source_id,target_id`, one block of
        node rows followed by one block of edge rows per dataset.
        """
        node_rows = self.nodes.assign(
            dataset=dataset, row_type="node", source_id=-1, target_id=-1
        )
        edge_rows = self.edges.assign(
            dataset=dataset, row_type="edge", node_id=-1, t=-1, z=-1, y=-1, x=-1
        )
        columns = ["dataset", "row_type", "node_id", "t", "z", "y", "x", "source_id", "target_id"]
        combined = pd.concat([node_rows, edge_rows], ignore_index=True)
        return combined.reindex(columns=columns)
