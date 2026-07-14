"""Tests for `scripts/assemble_notebook.py`.

`scripts/` isn't an installed package, so the module is loaded directly by
path via `importlib`. These tests stay hermetic (no real dataset, no Jupyter
kernel spawned) and check the two things that actually matter for a notebook
meant to run standalone on Kaggle:

  1. every assembled code cell is valid, self-contained Python (no
     `import cell_tracking` anywhere, and no leftover syntax breakage from
     cutting symbols out of `pipeline.py` -- see the `@dataclass`-decorator
     regression note on `test_prepare_module_source_pipeline_stays_valid_python`).
  2. the driver cells reflect the CLI flags they were built from (segmenter
     /linker names, `--include-metric`, `--include-viz`).

Actually *executing* the assembled notebook end-to-end (real data, a real
Jupyter kernel, `jupyter nbconvert --execute`) was verified manually while
building this script, including a "decoy `cell_tracking` package that raises
on import" check to confirm no accidental import slips through -- that's
deliberately not repeated here since it needs a real downloaded embryo and a
working local kernelspec, neither of which this test suite otherwise depends
on.
"""
from __future__ import annotations

import ast
import importlib.util
import inspect
import re
import sys
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")  # headless test env -- the assembled notebook's viz cell imports pyplot itself

from cell_tracking.data import EmbryoMovie
from cell_tracking.metrics.base import Metric
from cell_tracking.pipeline import ComposedPipeline
from cell_tracking.joint.ultrack_pipeline import UltrackPipeline, UltrackPipelineConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_PATH = REPO_ROOT / "scripts" / "assemble_notebook.py"

_spec = importlib.util.spec_from_file_location("assemble_notebook", _SCRIPT_PATH)
assemble_notebook = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = assemble_notebook
_spec.loader.exec_module(assemble_notebook)

_INTERNAL_IMPORT_RE = re.compile(r"\bimport\s+cell_tracking\b|\bfrom\s+cell_tracking\b")


def _default_args(**overrides):
    argv = []
    for key, value in overrides.items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            argv.append(flag)
        elif value is not False:
            argv.extend([flag, str(value)])
    return assemble_notebook.parse_args(argv)


def test_resolve_component_file_matches_registry():
    assert assemble_notebook.resolve_component_file("segmenter", "blob") == "segmentation/blob.py"
    assert assemble_notebook.resolve_component_file("linker", "hungarian") == "tracking/hungarian.py"
    assert assemble_notebook.resolve_component_file("metric", "proxy") == "metrics/proxy.py"


def test_build_module_list_default_config_omits_metrics():
    modules = assemble_notebook.build_module_list(_default_args())

    assert modules == [
        "registry.py",
        "types.py",
        "data.py",
        "segmentation/base.py",
        "segmentation/blob.py",
        "tracking/base.py",
        "tracking/hungarian.py",
        "pipeline.py",
        "submission.py",
    ]


def test_build_module_list_ultrack_omits_linker_and_includes_joint_module():
    modules = assemble_notebook.build_module_list(_default_args(pipeline="ultrack"))

    assert "tracking/base.py" not in modules
    assert "tracking/hungarian.py" not in modules
    assert "joint/ultrack_pipeline.py" in modules
    assert modules.index("joint/ultrack_pipeline.py") > modules.index("pipeline.py")


def test_build_module_list_ultrack_multi_hypothesis_inlines_each_segmenter():
    args = assemble_notebook.parse_args(["--pipeline", "ultrack", "--segmenter", "blob", "--segmenter", "blob"])
    modules = assemble_notebook.build_module_list(args)

    assert modules.count("segmentation/base.py") == 1
    assert modules.count("segmentation/blob.py") == 2


def test_build_module_list_includes_metric_when_requested():
    modules = assemble_notebook.build_module_list(_default_args(include_metric="proxy"))

    assert modules[-2:] == ["metrics/base.py", "metrics/proxy.py"]


def test_prepare_module_source_strips_internal_imports():
    source = assemble_notebook.prepare_module_source("segmentation/blob.py")

    assert not _INTERNAL_IMPORT_RE.search(source)
    assert "class ClassicalBlobDetector" in source  # real content survives


def test_prepare_module_source_ultrack_drops_cli_builder_symbols():
    source = assemble_notebook.prepare_module_source("joint/ultrack_pipeline.py")

    assert "UltrackPipelineCliConfig" not in source
    assert "def build_ultrack_pipeline" not in source
    assert "class UltrackPipeline" in source


def test_prepare_module_source_pipeline_drops_excluded_symbols():
    source = assemble_notebook.prepare_module_source("pipeline.py")

    assert "PipelineConfig" not in source
    assert "def build_pipeline" not in source
    assert "class ComposedPipeline" in source  # everything else survives


def test_prepare_module_source_pipeline_stays_valid_python():
    """Regression test: cutting a `@dataclass`-decorated class by
    `node.lineno`..`node.end_lineno` alone leaves the decorator line behind
    (its `lineno` precedes the class's own `lineno`), which used to produce
    a dangling `@dataclass` with nothing after it -- a `SyntaxError` at
    notebook-execution time, not at assembly time.
    """
    source = assemble_notebook.prepare_module_source("pipeline.py")

    ast.parse(source)  # raises SyntaxError if the cut left anything dangling
    assert "@dataclass" not in source


@pytest.mark.parametrize(
    "relative_path",
    [
        "registry.py",
        "types.py",
        "data.py",
        "segmentation/base.py",
        "segmentation/blob.py",
        "tracking/base.py",
        "tracking/hungarian.py",
        "pipeline.py",
        "submission.py",
        "joint/ultrack_pipeline.py",
        "metrics/base.py",
        "metrics/proxy.py",
    ],
)
def test_prepare_module_source_is_valid_python_for_every_inlinable_module(relative_path):
    ast.parse(assemble_notebook.prepare_module_source(relative_path))


def test_build_notebook_has_no_internal_imports_and_only_valid_python_cells():
    nb = assemble_notebook.build_notebook(_default_args(include_metric="proxy", include_viz=True))

    code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) > 0
    for cell in code_cells:
        assert not _INTERNAL_IMPORT_RE.search(cell["source"])
        ast.parse(cell["source"])  # every cell must stand on its own as valid Python


def test_build_notebook_omits_optional_cells_by_default():
    nb = assemble_notebook.build_notebook(_default_args())

    combined_source = "\n".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")
    assert "METRICS.create" not in combined_source
    assert "plt.subplots" not in combined_source
    assert "metrics/base.py" not in combined_source


def test_build_notebook_include_metric_adds_scoring_cell():
    nb = assemble_notebook.build_notebook(_default_args(include_metric="proxy"))

    combined_source = "\n".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")
    assert "METRICS.create('proxy')" in combined_source
    assert "plt.subplots" not in combined_source  # --include-viz not set


def test_build_notebook_include_viz_adds_plotting_cells():
    nb = assemble_notebook.build_notebook(_default_args(include_viz=True))

    combined_source = "\n".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")
    assert "plt.subplots" in combined_source
    assert "LineCollection" in combined_source


def test_build_notebook_bakes_in_segmenter_and_linker_names():
    nb = assemble_notebook.build_notebook(_default_args(segmenter="blob", linker="hungarian"))

    combined_source = "\n".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")
    assert "SEGMENTER_NAME = 'blob'" in combined_source
    assert "LINKER_NAME = 'hungarian'" in combined_source
    assert "PIPELINE_LABEL = 'blob+hungarian'" in combined_source


def test_build_notebook_ultrack_bakes_in_multi_hypothesis_config():
    args = assemble_notebook.parse_args(["--pipeline", "ultrack", "--segmenter", "blob", "--segmenter", "blob"])
    nb = assemble_notebook.build_notebook(args)

    combined_source = "\n".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")
    assert "SEGMENTER_NAMES = ['blob', 'blob']" in combined_source
    assert "ULTRACK_KWARGS = {}" in combined_source
    assert "UltrackPipeline(" in combined_source
    assert "LINKER_NAME" not in combined_source
    assert "PIPELINE_LABEL = 'ultrack(blob+blob)'" in combined_source


def test_parse_args_default_output_path_derives_from_date_and_component_names():
    today_str = date.today().strftime("%y%m%d")

    args = assemble_notebook.parse_args(["--segmenter", "blob", "--linker", "hungarian"])

    assert args.out == f"submission_notebooks/submission_{today_str}_blob_hungarian.ipynb"


def test_parse_args_ultrack_default_output_path():
    today_str = date.today().strftime("%y%m%d")

    args = assemble_notebook.parse_args(["--pipeline", "ultrack", "--segmenter", "blob"])

    assert args.out == f"submission_notebooks/submission_{today_str}_ultrack_blob.ipynb"


def test_parse_args_explicit_out_is_respected():
    args = assemble_notebook.parse_args(["--out", "notebooks/custom.ipynb"])

    assert args.out == "notebooks/custom.ipynb"


def test_parse_args_data_dir_defaults_to_local_repo_layout():
    args = assemble_notebook.parse_args([])
    assert args.data_dir == "../data"


def test_parse_args_remote_defaults_data_dir_to_kaggle_input_mount():
    args = assemble_notebook.parse_args(["--remote"])
    assert args.data_dir == assemble_notebook._KAGGLE_DATA_DIR
    assert "biohub-cell-tracking-during-development" in args.data_dir


def test_parse_args_explicit_data_dir_overrides_remote():
    args = assemble_notebook.parse_args(["--remote", "--data-dir", "/custom/path"])
    assert args.data_dir == "/custom/path"


def test_config_cell_bakes_in_remote_data_dir():
    nb = assemble_notebook.build_notebook(_default_args(remote=True))

    combined_source = "\n".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")
    assert f"DATA_DIR = Path({assemble_notebook._KAGGLE_DATA_DIR!r})" in combined_source


def test_module_header_markdown_is_h3():
    assert assemble_notebook._module_header_markdown("registry.py").startswith("### ")


def test_build_notebook_groups_module_cells_under_one_imports_heading():
    args = _default_args()
    nb = assemble_notebook.build_notebook(args)
    markdown_sources = [c["source"] for c in nb["cells"] if c["cell_type"] == "markdown"]

    assert markdown_sources.count("## Imports") == 1
    module_headers = [s for s in markdown_sources if s.startswith("### `src/cell_tracking/")]
    assert len(module_headers) == len(assemble_notebook.build_module_list(args))

    imports_idx = markdown_sources.index("## Imports")
    config_idx = markdown_sources.index("## Configuration")
    assert imports_idx < config_idx
    # Every module header must fall strictly between the "## Imports" section
    # and the next "##" section, i.e. under it, not alongside it.
    other_h2_sections = [s for s in markdown_sources[imports_idx + 1 : config_idx] if s.startswith("## ")]
    assert other_h2_sections == []


def test_diagnostics_cell_keyword_args_match_embryo_movie_load_signature():
    source = assemble_notebook._diagnostics_config_cell_source(_default_args())
    used = assemble_notebook._call_keyword_args(source, "load")
    real_params = set(inspect.signature(EmbryoMovie.load).parameters)

    assert used  # sanity: the call was actually found
    assert used <= real_params


def test_build_pipeline_cell_keyword_args_match_composed_pipeline_signature():
    source = assemble_notebook._build_pipeline_cell_source(_default_args())
    used = assemble_notebook._call_keyword_args(source, "ComposedPipeline")
    real_params = set(inspect.signature(ComposedPipeline.__init__).parameters) - {"self"}

    assert used
    assert used <= real_params


def test_build_ultrack_pipeline_cell_keyword_args_match_ultrack_pipeline_signature():
    source = assemble_notebook._build_pipeline_cell_source(_default_args(pipeline="ultrack"))
    used = assemble_notebook._call_keyword_args(source, "UltrackPipeline")
    real_params = set(inspect.signature(UltrackPipeline.__init__).parameters) - {"self"}

    assert used <= real_params
    assert "UltrackPipeline(segmenters" in source.replace("\n", " ")


def test_metric_cell_keyword_args_match_metric_score_signature():
    source = assemble_notebook._metric_cell_source("proxy")
    used = assemble_notebook._call_keyword_args(source, "score")
    real_params = set(inspect.signature(Metric.score).parameters) - {"self"}

    assert used
    assert used <= real_params


def _blob(shape: tuple[int, int, int], center: tuple[float, float, float], amplitude: float = 200.0):
    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    dist2 = (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2
    return amplitude * np.exp(-dist2 / (2 * 2.0**2))


def _make_synthetic_movie(embryo_id: str = "synthetic", n_starts: int = 2) -> EmbryoMovie:
    """A `(T=3, Z=12, Y=32, X=32)` movie with `n_starts` nuclei drifting in +x.

    Same construction as `tests/test_pipeline.py`'s fixture, duplicated here
    (rather than imported) since `tests/` isn't a package -- matching the
    existing convention in `tests/test_submission.py`.
    """
    shape = (12, 32, 32)
    starts = [(6.0, 8.0 + 8.0 * i, 8.0) for i in range(n_starts)]
    velocity = (0.0, 0.0, 3.0)

    frames = []
    for t in range(3):
        volume = np.zeros(shape, dtype=np.float32)
        for start in starts:
            center = tuple(s + v * t for s, v in zip(start, velocity))
            volume += _blob(shape, center)
        frames.append(volume)
    array = np.stack(frames, axis=0)

    return EmbryoMovie(embryo_id=embryo_id, array=array, scale_zyx=np.array([2.0, 1.0, 1.0]))


def test_assembled_notebook_executes_end_to_end_in_process(tmp_path):
    """`exec()`s every code cell of a fully-loaded assembled notebook (module
    defs + config + pipeline + diagnostics + metric + viz + submission) in
    one shared namespace -- the same semantics notebook execution actually
    uses, just without spawning a Jupyter kernel.

    After the cell that defines the notebook's own `EmbryoMovie` class runs,
    `.load` is monkeypatched (on that class object, not the real
    `cell_tracking.data.EmbryoMovie`, since the assembled notebook never
    imports the real one) to return a synthetic movie; `.ground_truth` is
    likewise patched to hand back the pipeline's own prediction on that
    movie, so the metric/viz cells' "ground truth is available" branches
    run for real too, not just their "no ground truth" fallback.

    This is the regression test that would have caught both real bugs found
    while building this script: the eager `napari` import, and the
    `@dataclass`-decorator line-span bug -- and will catch any future drift
    in the driver-cell templates regardless of cause.
    """
    movie = _make_synthetic_movie()
    out_csv = tmp_path / "submission.csv"
    args = _default_args(
        include_metric="proxy",
        include_viz=True,
        embryo_id=movie.embryo_id,
        out_csv=str(out_csv),
    )
    nb = assemble_notebook.build_notebook(args)

    namespace: dict = {}
    patched = False
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        exec(cell["source"], namespace)
        if not patched and "class EmbryoMovie" in cell["source"]:

            def fake_load(embryo_id, split="test", data_dir=None):
                return movie

            namespace["EmbryoMovie"].load = staticmethod(fake_load)
            movie.ground_truth = lambda: namespace["pipeline"].run(movie)
            patched = True

    assert patched, "expected one of the inlined cells to define EmbryoMovie"
    assert namespace["diagnostics_graph"].n_nodes > 0
    assert namespace["diagnostics_gt"] is not None
    assert out_csv.exists()
    written = pd.read_csv(out_csv)
    assert len(written) > 0
    assert set(written["dataset"]) == {movie.embryo_id}
