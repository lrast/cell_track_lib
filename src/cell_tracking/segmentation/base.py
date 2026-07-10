"""The `Segmenter` interface every detection/segmentation stage implements."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from cell_tracking.registry import Registry
from cell_tracking.types import Detections


class Segmenter(ABC):
    """Turns one 3D volume into candidate cell detections.

    Implementations range from dependency-free classical blob detection to
    deep-learning instance segmenters (Cellpose, StarDist). All of them are
    interchangeable as long as they satisfy this one method.
    """

    @abstractmethod
    def segment(self, volume: np.ndarray, *, scale_zyx: np.ndarray) -> Detections:
        """Detect cells in a single `(Z, Y, X)` volume.

        Args:
            volume: raw intensity volume for one timepoint.
            scale_zyx: micrometres per `(z, y, x)` voxel, for components that
                reason about physical distances (e.g. non-max suppression
                radius, expected cell size).
        """
        raise NotImplementedError


# Populated by each concrete module via `@SEGMENTERS.register("name")`.
SEGMENTERS: Registry[Segmenter] = Registry("segmenter")
