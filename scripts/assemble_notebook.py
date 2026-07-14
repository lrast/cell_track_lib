#!/usr/bin/env python3
"""Assemble a self-contained submission notebook from `cell_tracking`.

Kaggle submission notebooks run standalone in a sandboxed kernel with no
access to this repo or an editable `pip install -e .`, which is at odds with
the registry-based plugin architecture (`SEGMENTERS`/`LINKERS`/`METRICS` in
`cell_tracking.registry`) that makes every pipeline stage swappable. This
script resolves one concrete configuration (one segmenter, one linker,
optionally one metric) down to flat, ordered source and writes it out as
notebook cells -- no `import cell_tracking` anywhere in the result.

Two things it deliberately does NOT do, both to avoid pulling in unused heavy
optional dependencies (torch, tensorflow, motile, btrack, ...):
  - It never inlines `segmentation/__init__.py` or `tracking/__init__.py`,
    which eagerly import *every* implementation module for registration side
    effects. Only the one chosen segmenter/linker file (plus its `base.py`)
    is inlined.
  - It drops `PipelineConfig`/`build_pipeline` from the inlined `pipeline.py`,
    since `build_pipeline()` internally does the same eager
    `from cell_tracking.segmentation import SEGMENTERS` import. The driver
    cell instead calls `SEGMENTERS.create(name, **kwargs)` /
    `LINKERS.create(name, **kwargs)` directly.

Usage:
    python scripts/assemble_notebook.py
    python scripts/assemble_notebook.py --segmenter cellpose --linker trackastra \\
        --out notebooks/submission_cellpose_trackastra.ipynb
    python scripts/assemble_notebook.py --pipeline ultrack
    python scripts/assemble_notebook.py --pipeline ultrack --segmenter blob --segmenter cellpose
    python scripts/assemble_notebook.py --include-metric proxy --include-viz
    python scripts/assemble_notebook.py --remote  # DATA_DIR -> the Kaggle input mount
"""
from __future__ import annotations

import argparse
import ast
import inspect
import json
import re
from datetime import date
from pathlib import Path

import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "cell_tracking"

# Where Kaggle mounts this competition's data for a submission notebook run
# with `enable_internet: false` (see kernel-metadata.json) -- baked into
# DATA_DIR by --remote instead of the local-repo-layout default.
_KAGGLE_DATA_DIR = "/kaggle/input/competitions/biohub-cell-tracking-during-development/"

# Every internal import in this codebase is a single-line
# `from cell_tracking[.sub.module] import ...` / `import cell_tracking[.sub.module]`
# statement, so a line-based regex is enough -- and it preserves everything else
# (comments, docstrings, formatting) exactly, unlike a full ast round-trip.
_INTERNAL_IMPORT_RE = re.compile(
    r"^\s*(from cell_tracking(?:\.\S+)? import .+|import cell_tracking(?:\.\S+)?(?:\s+as\s+\S+)?)\s*$"
)

# Top-level class/function names to cut entirely from specific modules before
# inlining -- see the module docstring for why `pipeline.py` needs this.
_EXCLUDE_SYMBOLS: dict[str, set[str]] = {
    "pipeline.py": {"PipelineConfig", "build_pipeline"},
    "ultrack_pipeline.py": {"UltrackPipelineCliConfig", "build_ultrack_pipeline"},
}

# Always-included core modules, in dependency order (each only needs symbols
# from modules earlier in this list, plus its own external imports).
_CORE_MODULES = ["registry.py", "types.py", "data.py"]


def _strip_internal_imports(source: str) -> str:
    lines = [line for line in source.splitlines() if not _INTERNAL_IMPORT_RE.match(line)]
    return "\n".join(lines).strip("\n") + "\n"


def _remove_top_level_symbols(source: str, names: set[str]) -> str:
    """Cut whole top-level class/function defs named in `names`, by line span.

    `node.lineno` for a decorated def/class points at the `def`/`class`
    keyword itself, not its decorators (each decorator has its own, earlier
    `lineno`) -- so the span has to start at the earliest decorator line, or
    a leftover `@dataclass` line would survive the cut.
    """
    tree = ast.parse(source)
    spans = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names:
            start = node.lineno
            if node.decorator_list:
                start = min(start, *(d.lineno for d in node.decorator_list))
            spans.append((start, node.end_lineno))

    lines = source.splitlines(keepends=True)
    for start, end in sorted(spans, reverse=True):
        del lines[start - 1 : end]
    return "".join(lines)


def prepare_module_source(relative_path: str) -> str:
    """Read one `src/cell_tracking/<relative_path>` file, flattened for inlining."""
    source = (SRC_ROOT / relative_path).read_text()
    exclude = _EXCLUDE_SYMBOLS.get(Path(relative_path).name)
    if exclude:
        source = _remove_top_level_symbols(source, exclude)
    return _strip_internal_imports(source)


def resolve_component_file(kind: str, name: str) -> str:
    """Path (relative to `src/cell_tracking/`) backing a registered component.

    Resolved via `inspect.getsourcefile` on the actual registered class, in
    this *builder* process (which has `cell_tracking` installed), so it can
    never drift from the registries themselves.
    """
    if kind == "segmenter":
        from cell_tracking.segmentation import SEGMENTERS as registry
    elif kind == "linker":
        from cell_tracking.tracking import LINKERS as registry
    elif kind == "metric":
        from cell_tracking.metrics import METRICS as registry
    else:
        raise ValueError(f"unknown component kind '{kind}'")

    cls = registry.get(name)
    abs_path = Path(inspect.getsourcefile(cls))
    return str(abs_path.relative_to(SRC_ROOT))


def _segmenter_names(args: argparse.Namespace) -> list[str]:
    return args.segmenters or ["blob"]


def build_module_list(args: argparse.Namespace) -> list[str]:
    modules = list(_CORE_MODULES)
    modules.append("segmentation/base.py")
    for name in _segmenter_names(args):
        modules.append(resolve_component_file("segmenter", name))
    if args.pipeline == "composed":
        modules += ["tracking/base.py", resolve_component_file("linker", args.linker)]
    modules.append("pipeline.py")
    if args.pipeline == "ultrack":
        modules.append("joint/ultrack_pipeline.py")
    modules.append("submission.py")
    if args.include_metric:
        modules += ["metrics/base.py", resolve_component_file("metric", args.include_metric)]
    return modules


def _config_cell_source(args: argparse.Namespace) -> str:
    embryo_ids_literal = repr(args.embryo_ids) if args.embryo_ids else "None"
    segmenters = _segmenter_names(args)
    segmenter_kwargs_list = _padded_segmenter_kwargs(args)
    pipeline_label = (
        f"ultrack({'+'.join(segmenters)})"
        if args.pipeline == "ultrack"
        else f"{segmenters[0]}+{args.linker}"
    )

    if args.pipeline == "ultrack":
        segmenter_config = f"""SEGMENTER_NAMES = {segmenters!r}
SEGMENTER_KWARGS_LIST = {segmenter_kwargs_list!r}
ULTRACK_KWARGS = {json.loads(args.ultrack_kwargs)!r}
"""
    else:
        segmenter_config = f"""SEGMENTER_NAME = {segmenters[0]!r}
SEGMENTER_KWARGS = {segmenter_kwargs_list[0]!r}
LINKER_NAME = {args.linker!r}
LINKER_KWARGS = {json.loads(args.linker_kwargs)!r}
"""

    return f"""from pathlib import Path

# Local repo layout by default; built with --remote for the competition's
# mounted Kaggle input directory instead.
DATA_DIR = Path({args.data_dir!r})
SPLIT = {args.split!r}
T_MAX = {args.t_max!r}
OUT_CSV = {args.out_csv!r}

# Explicit embryo ids to submit for, or None to auto-discover every
# `<DATA_DIR>/<SPLIT>/*.zarr` at run time (same behavior as
# `scripts/make_submission.py`).
EMBRYO_IDS = {embryo_ids_literal}

PIPELINE_LABEL = {pipeline_label!r}
{segmenter_config}"""


def _padded_segmenter_kwargs(args: argparse.Namespace) -> list[dict]:
    segmenters = _segmenter_names(args)
    kwargs_list = [json.loads(k) for k in (args.segmenter_kwargs_list or [])]
    padded = kwargs_list + [{}] * max(0, len(segmenters) - len(kwargs_list))
    return padded[: len(segmenters)]


def _build_pipeline_cell_source(args: argparse.Namespace) -> str:
    if args.pipeline == "ultrack":
        return """segmenters = [
    SEGMENTERS.create(name, **kwargs)
    for name, kwargs in zip(SEGMENTER_NAMES, SEGMENTER_KWARGS_LIST)
]
pipeline = UltrackPipeline(segmenters, UltrackPipelineConfig(**ULTRACK_KWARGS))
print(pipeline.segmenters, pipeline.config)
"""
    return """pipeline = ComposedPipeline(
    segmenter=SEGMENTERS.create(SEGMENTER_NAME, **SEGMENTER_KWARGS),
    linker=LINKERS.create(LINKER_NAME, **LINKER_KWARGS),
)
print(pipeline.segmenter, pipeline.linker)
"""


def _call_keyword_args(source: str, func_name: str) -> set[str]:
    """Keyword argument names passed to any call to `func_name(...)` in `source`.

    Used by the contract tests in `tests/test_assemble_notebook.py` to check
    that a hand-written driver-cell template's keyword arguments are still a
    subset of the real function/method's parameters, without needing to
    exec the (templated, not-yet-filled-in) cell source itself.
    """
    tree = ast.parse(source)
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        called = node.func
        called_name = called.attr if isinstance(called, ast.Attribute) else getattr(called, "id", None)
        if called_name == func_name:
            names.update(kw.arg for kw in node.keywords if kw.arg)
    return names


def _diagnostics_config_cell_source(args: argparse.Namespace) -> str:
    return f"""# A single labeled (train-split) embryo, used only for the sanity-check
# cells below -- separate from EMBRYO_IDS/SPLIT above, which is what the
# final submission is actually built from.
DIAGNOSTICS_EMBRYO_ID = {args.diagnostics_embryo_id!r}
DIAGNOSTICS_SPLIT = {args.diagnostics_split!r}

diagnostics_movie = EmbryoMovie.load(DIAGNOSTICS_EMBRYO_ID, split=DIAGNOSTICS_SPLIT, data_dir=DATA_DIR)
diagnostics_gt = diagnostics_movie.ground_truth()
diagnostics_graph = pipeline.run(diagnostics_movie)
print(
    f"predicted: {{diagnostics_graph.n_nodes}} nodes, {{diagnostics_graph.n_edges}} edges, "
    f"{{len(diagnostics_graph.division_node_ids)}} division events"
)
"""


def _metric_cell_source(metric_name: str) -> str:
    return f"""if diagnostics_gt is None:
    print(f"'{{DIAGNOSTICS_SPLIT}}' split has no ground truth -- skipping scoring.")
else:
    metric = METRICS.create({metric_name!r})
    scores = metric.score(diagnostics_graph, diagnostics_gt, scale_zyx=diagnostics_movie.scale_zyx)
    for name, value in scores.items():
        print(f"{{name:>16s}}: {{value}}")
"""


# Hand-written (not extracted from a notebook): the assembly script sits
# above notebooks in this codebase's code-stability hierarchy (`src/` >
# `scripts/assemble_notebook.py` > `notebooks/`), so it must not read from
# one at build time -- notebooks/1.0-pipeline_demo.ipynb's cells 11/13 are
# the closest hand-maintained reference for this plotting logic, but are
# adapted here as literals, not sourced from it programmatically.
_VIZ_FRAME_CELL_SOURCE = """import matplotlib.pyplot as plt


def _mip(movie, t: int):
    return np.max(movie.frame(t), axis=0)


t_shown = diagnostics_movie.n_frames // 2
pred_at_t = diagnostics_graph.nodes[diagnostics_graph.nodes.t == t_shown]
frame = _mip(diagnostics_movie, t_shown)
vmin, vmax = np.percentile(frame, [1, 99.5])

fig, ax = plt.subplots(figsize=(6, 6))
ax.imshow(frame, cmap="gray", vmin=vmin, vmax=vmax)
ax.scatter(
    pred_at_t.x, pred_at_t.y,
    s=30, facecolors="none", edgecolors="tab:red", linewidths=1.2,
    label=f"predicted ({len(pred_at_t)})",
)
if diagnostics_gt is not None:
    gt_at_t = diagnostics_gt.nodes[diagnostics_gt.nodes.t == t_shown]
    ax.scatter(
        gt_at_t.x, gt_at_t.y,
        s=60, marker="x", color="yellow", linewidths=1.5,
        label=f"ground truth ({len(gt_at_t)})",
    )
ax.set_title(f"t={t_shown}: {PIPELINE_LABEL} predictions vs. ground truth")
ax.legend(loc="upper right")
ax.axis("off")
plt.show()
"""

_VIZ_LINEAGE_CELL_SOURCE = """import networkx as nx
from matplotlib.collections import LineCollection

nx_graph = diagnostics_graph.to_networkx()

background = None
for t in range(diagnostics_movie.n_frames):
    frame_mip = _mip(diagnostics_movie, t)
    background = frame_mip if background is None else np.maximum(background, frame_mip)
vmin, vmax = np.percentile(background, [1, 99.5])

node_x = nx.get_node_attributes(nx_graph, "x")
node_y = nx.get_node_attributes(nx_graph, "y")

lineages = list(nx.weakly_connected_components(nx_graph))
colors = plt.cm.tab20(np.linspace(0, 1, max(len(lineages), 1)))
node_to_color = {n: colors[i % len(colors)] for i, lineage in enumerate(lineages) for n in lineage}

segments = [((node_x[u], node_y[u]), (node_x[v], node_y[v])) for u, v in nx_graph.edges()]
segment_colors = [node_to_color[u] for u, v in nx_graph.edges()]
division_nodes = [n for n in nx_graph.nodes if nx_graph.out_degree(n) > 1]

fig, ax = plt.subplots(figsize=(7, 7))
ax.imshow(background, cmap="gray", vmin=vmin, vmax=vmax)
ax.add_collection(LineCollection(segments, colors=segment_colors, linewidths=1.0))
ax.scatter(
    [node_x[n] for n in division_nodes],
    [node_y[n] for n in division_nodes],
    s=60, marker="*", color="yellow", edgecolors="black", label="division", zorder=3,
)
ax.set_title(f"Predicted: {len(lineages)} lineages, {len(division_nodes)} divisions ({DIAGNOSTICS_EMBRYO_ID})")
ax.legend(loc="upper right")
ax.axis("off")
plt.show()
"""


# `discover_test_embryo_ids` lives in `cell_tracking.submission` (see the
# already-inlined `submission.py` cell above), alongside
# `build_submission`/`write_submission` it's used with -- so it needs no
# separate copy here.
_SUBMISSION_CELL_SOURCE = """embryo_ids = EMBRYO_IDS or discover_test_embryo_ids(DATA_DIR, SPLIT)
if not embryo_ids:
    raise SystemExit(
        f"No embryo ids found under '{DATA_DIR / SPLIT}'. Set EMBRYO_IDS explicitly above."
    )
print(f"Building submission for {len(embryo_ids)} embryo(s): {embryo_ids}")

submission = build_submission(pipeline, embryo_ids, split=SPLIT, data_dir=DATA_DIR, t_max=T_MAX)
write_submission(submission, OUT_CSV)
print(f"Wrote {len(submission)} rows to '{OUT_CSV}'.")
"""


def _module_header_markdown(relative_path: str) -> str:
    return f"### `src/cell_tracking/{relative_path}`"


def _intro_markdown(args: argparse.Namespace) -> str:
    metric_note = f", scored with `{args.include_metric}`" if args.include_metric else ""
    segmenters = _segmenter_names(args)
    if args.pipeline == "ultrack":
        pipeline_desc = f"Ultrack joint pipeline with `{', '.join(segmenters)}` segmentation hypothesis/hypotheses"
        external_note = (
            "\n\nRequires the external `ultrack` package (`pip install ultrack`; "
            "see `pip install 'pandas<3'` if the ILP solver crashes on import)."
        )
    else:
        pipeline_desc = f"`{segmenters[0]}` segmenter + `{args.linker}` linker"
        external_note = ""
    return f"""# Assembled submission notebook: {pipeline_desc}

Generated by `scripts/assemble_notebook.py` -- do not hand-edit; re-run the
script instead. This notebook is fully self-contained: every cell below is
inlined from `src/cell_tracking/`, flattened into notebook cells with no
`import cell_tracking` anywhere, so it can be uploaded to Kaggle without the
package being installed.

Pipeline: {pipeline_desc}{metric_note}.{external_note}
"""


def build_notebook(args: argparse.Namespace) -> "nbf.NotebookNode":
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(_intro_markdown(args))]

    cells.append(nbf.v4.new_markdown_cell("## Imports"))
    for relative_path in build_module_list(args):
        cells.append(nbf.v4.new_markdown_cell(_module_header_markdown(relative_path)))
        cells.append(nbf.v4.new_code_cell(prepare_module_source(relative_path)))

    cells.append(nbf.v4.new_markdown_cell("## Configuration"))
    cells.append(nbf.v4.new_code_cell(_config_cell_source(args)))

    cells.append(nbf.v4.new_markdown_cell("## Build the pipeline"))
    cells.append(nbf.v4.new_code_cell(_build_pipeline_cell_source(args)))

    if args.include_metric or args.include_viz:
        cells.append(
            nbf.v4.new_markdown_cell(
                "## Sanity check on one labeled embryo\n\n"
                "Runs the pipeline on a single train-split embryo with ground truth, "
                "purely as a diagnostic -- unrelated to the submission build below."
            )
        )
        cells.append(nbf.v4.new_code_cell(_diagnostics_config_cell_source(args)))

        if args.include_metric:
            cells.append(nbf.v4.new_code_cell(_metric_cell_source(args.include_metric)))
        if args.include_viz:
            cells.append(nbf.v4.new_code_cell(_VIZ_FRAME_CELL_SOURCE))
            cells.append(nbf.v4.new_code_cell(_VIZ_LINEAGE_CELL_SOURCE))

    cells.append(nbf.v4.new_markdown_cell("## Build & write the submission"))
    cells.append(nbf.v4.new_code_cell(_SUBMISSION_CELL_SOURCE))

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    return nb


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--pipeline",
        default="composed",
        choices=["composed", "ultrack"],
        help="Top-level pipeline: composed (segmenter+linker) or ultrack (joint ILP)",
    )
    parser.add_argument(
        "--segmenter",
        dest="segmenters",
        action="append",
        default=None,
        help="Registered segmenter name (repeatable for ultrack multi-hypothesis; default: blob)",
    )
    parser.add_argument(
        "--segmenter-kwargs",
        dest="segmenter_kwargs_list",
        action="append",
        default=None,
        help="JSON dict of kwargs for each --segmenter (repeatable; padded with {} if fewer than segmenters)",
    )
    parser.add_argument("--linker", default="hungarian", help="Registered linker name (composed pipeline only)")
    parser.add_argument(
        "--linker-kwargs", default="{}", help="JSON dict of kwargs for the linker (composed pipeline only)"
    )
    parser.add_argument(
        "--ultrack-kwargs",
        default="{}",
        help='JSON dict forwarded to UltrackPipelineConfig (ultrack pipeline only, e.g. \'{"use_images": true}\')',
    )
    parser.add_argument(
        "--include-metric",
        default=None,
        help="Registered metric name to add a sanity-check scoring cell for (e.g. 'proxy'). Omit to skip.",
    )
    parser.add_argument(
        "--include-viz",
        action="store_true",
        help="Add matplotlib sanity-check visualization cells (frame overlay + lineage plot).",
    )
    parser.add_argument(
        "--diagnostics-embryo-id",
        default="44b6_0db75fae",
        help="Train-split embryo id used by --include-metric/--include-viz's sanity-check cell.",
    )
    parser.add_argument("--diagnostics-split", default="train", help="Split for --diagnostics-embryo-id")
    parser.add_argument(
        "--embryo-id",
        dest="embryo_ids",
        action="append",
        default=None,
        help="Embryo id to submit for (repeatable). Default: auto-discover at notebook run time.",
    )
    parser.add_argument("--split", default="test", choices=["train", "test"], help="Split to build the submission from")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="DATA_DIR baked into the assembled notebook (default: '../data', or the Kaggle input "
        "mount if --remote is set)",
    )
    parser.add_argument(
        "--remote",
        action="store_true",
        help=f"Default DATA_DIR to the Kaggle competition's mounted input directory ({_KAGGLE_DATA_DIR}) "
        "instead of the local repo layout. Ignored if --data-dir is also passed.",
    )
    parser.add_argument("--t-max", type=int, default=None, help="Only process the first N frames per embryo")
    parser.add_argument("--out-csv", default="submission.csv", help="Output CSV path written by the notebook")
    parser.add_argument(
        "--out",
        default=None,
        help="Output .ipynb path (default: submission_notebooks/submission_<YYMMDD>_<pipeline>_<components>.ipynb)",
    )
    args = parser.parse_args(argv)
    if args.pipeline == "composed" and args.segmenters and len(args.segmenters) != 1:
        parser.error("composed pipeline accepts exactly one --segmenter (use --pipeline ultrack for multiple)")
    if args.pipeline == "composed" and args.segmenter_kwargs_list and len(args.segmenter_kwargs_list) != 1:
        parser.error("composed pipeline accepts at most one --segmenter-kwargs")
    if args.data_dir is None:
        args.data_dir = _KAGGLE_DATA_DIR if args.remote else "../data"
    if args.out is None:
        date_str = date.today().strftime("%y%m%d")
        segmenters = _segmenter_names(args)
        if args.pipeline == "ultrack":
            slug = "_".join(segmenters)
            args.out = f"submission_notebooks/submission_{date_str}_ultrack_{slug}.ipynb"
        else:
            args.out = f"submission_notebooks/submission_{date_str}_{segmenters[0]}_{args.linker}.ipynb"
    return args


def main() -> None:
    args = parse_args()
    nb = build_notebook(args)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out_path)
    print(f"Wrote assembled notebook to '{out_path}' ({len(nb['cells'])} cells).")


if __name__ == "__main__":
    main()
