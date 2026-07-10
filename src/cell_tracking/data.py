"""Loading a single embryo's raw volume + (optional) ground-truth tracks.

This wraps the same OME-Zarr / geff access patterns already used in
`scripts/download_embryo.py` and `notebooks/0.1-visualize_embryo.ipynb`, behind
one object so every pipeline stage reads from a single, consistent source.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zarr

from cell_tracking.types import TrackingGraph

DEFAULT_DATA_DIR = Path("data")


@dataclass
class EmbryoMovie:
    """A `(T, Z, Y, X)` light-sheet movie plus its physical voxel scale."""

    embryo_id: str
    array: zarr.Array  # lazy — indexing loads one timepoint at a time
    scale_zyx: np.ndarray  # micrometres per (z, y, x) voxel
    geff_path: Path | None = None

    @classmethod
    def load(
        cls,
        embryo_id: str,
        split: str = "train",
        data_dir: str | Path = DEFAULT_DATA_DIR,
    ) -> "EmbryoMovie":
        base = Path(data_dir) / split
        zarr_path = base / f"{embryo_id}.zarr"
        if not zarr_path.exists():
            raise FileNotFoundError(
                f"{zarr_path} not found. Run "
                f"`python scripts/download_embryo.py --embryo-id {embryo_id} --split {split}` first."
            )

        image_group = zarr.open_group(str(zarr_path), mode="r")
        array = image_group["0"]

        multiscale = image_group.attrs["multiscales"][0]
        scale_txyz = multiscale["datasets"][0]["coordinateTransformations"][0]["scale"]
        axis_names = [ax["name"].lower() for ax in multiscale["axes"]]
        scale_by_axis = dict(zip(axis_names, scale_txyz))
        scale_zyx = np.array([scale_by_axis["z"], scale_by_axis["y"], scale_by_axis["x"]])

        geff_path = base / f"{embryo_id}.geff"
        return cls(
            embryo_id=embryo_id,
            array=array,
            scale_zyx=scale_zyx,
            geff_path=geff_path if geff_path.exists() else None,
        )

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return tuple(self.array.shape)

    @property
    def n_frames(self) -> int:
        return self.shape[0]

    def __len__(self) -> int:
        return self.n_frames

    def frame(self, t: int) -> np.ndarray:
        """The raw `(Z, Y, X)` volume at timepoint `t`."""
        return np.asarray(self.array[t])

    def frames(self, t_max: int | None = None):
        """Iterate over `(Z, Y, X)` volumes for `t in [0, t_max)`."""
        n = self.n_frames if t_max is None else min(t_max, self.n_frames)
        for t in range(n):
            yield self.frame(t)

    def ground_truth(self) -> TrackingGraph | None:
        """The GT lineage graph, or `None` if this split has no geff (e.g. test)."""
        if self.geff_path is None:
            return None

        import geff

        result = geff.read(str(self.geff_path), backend="networkx")
        graph = result[0] if isinstance(result, tuple) else result
        return TrackingGraph.from_networkx(graph)
