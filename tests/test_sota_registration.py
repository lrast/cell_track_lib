"""Registration/construction-only tests for the SOTA tier (Cellpose, Trackastra, StarDist).

Deliberately does **not** call `.segment()`/`.link()` on any of these three
components: doing so loads a pretrained model and runs a real forward pass,
which this repo's SOTA-tier plan explicitly says not to wait on in an agent
session. These tests only check that each component is registered, that its
config dataclass builds with defaults, and that constructing the wrapper
class itself stays lazy (no model loaded until first use).
"""
from __future__ import annotations

import pytest

from cell_tracking.segmentation import SEGMENTERS
from cell_tracking.segmentation.cellpose_seg import CellposeConfig, CellposeSegmenter
from cell_tracking.segmentation.stardist_seg import StarDistConfig, StarDistSegmenter
from cell_tracking.tracking import LINKERS
from cell_tracking.tracking.trackastra_linker import TrackastraLinker, TrackastraLinkerConfig


def test_cellpose_registered():
    assert "cellpose" in SEGMENTERS
    assert SEGMENTERS.get("cellpose") is CellposeSegmenter


def test_trackastra_registered():
    assert "trackastra" in LINKERS
    assert LINKERS.get("trackastra") is TrackastraLinker


def test_stardist_registered():
    assert "stardist" in SEGMENTERS
    assert SEGMENTERS.get("stardist") is StarDistSegmenter


def test_cellpose_config_defaults():
    cfg = CellposeConfig()
    assert cfg.model_type == "nuclei"
    assert cfg.do_3d is True


def test_trackastra_config_defaults():
    cfg = TrackastraLinkerConfig()
    assert cfg.model_name == "general_2d"
    assert cfg.mode == "greedy"


def test_stardist_config_defaults():
    cfg = StarDistConfig()
    assert cfg.model_name == "3D_demo"


def test_cellpose_construction_is_lazy():
    """Building the wrapper must not load the torch model or touch the network."""
    segmenter = SEGMENTERS.create("cellpose")
    assert isinstance(segmenter, CellposeSegmenter)
    assert segmenter._model is None


def test_trackastra_construction_is_lazy():
    linker = LINKERS.create("trackastra")
    assert isinstance(linker, TrackastraLinker)
    assert linker._model is None


def test_stardist_construction_is_lazy():
    segmenter = SEGMENTERS.create("stardist")
    assert isinstance(segmenter, StarDistSegmenter)
    assert segmenter._model is None


def test_stardist_get_model_raises_documented_install_hint():
    """StarDist is a documented-but-uninstalled stub: this is the one call in this
    file that's safe to make, since it fails fast on the missing import rather
    than running any inference."""
    segmenter = SEGMENTERS.create("stardist")
    with pytest.raises(ImportError, match=r"pip install -e \.\[stardist\]"):
        segmenter._get_model()


@pytest.mark.skip(reason="requires a real Cellpose model forward pass — not run in this environment")
def test_cellpose_segment_on_real_data():
    ...


@pytest.mark.skip(reason="requires a real Trackastra model forward pass — not run in this environment")
def test_trackastra_link_on_real_data():
    ...


@pytest.mark.skip(reason="requires stardist+tensorflow install and a real forward pass — not run in this environment")
def test_stardist_segment_on_real_data():
    ...
