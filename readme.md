# Cell tracking competition

## Usage

Build a competition submission with the unified `Pipeline` (segmenters + linker):

```bash
python scripts/make_submission.py --segmenter blob --linker hungarian
python scripts/make_submission.py --segmenter blob --segmenter cellpose --linker ultrack
python scripts/assemble_notebook.py --segmenter blob --linker hungarian
```

## Install

Core package (always installed):

```
pip install -e .
```

Optional dependency tiers, layered on top of the core install:

- **Lightweight** (`pip install -e .[lightweight]`, or `pip install -r requirements.txt`) — CPU-only classical/LAP/ILP tracking: `laptrack`, `motile`, `btrack`, `ultrack`, plus the `traccuracy`/`py-ctcmetrics` scoring panels. No deep-learning framework required.
- **SOTA** (`pip install -e .[sota]`, or `pip install -r requirements-sota.txt`) — torch-based deep-learning components: the `cellpose` segmenter and `trackastra` learned linker. Installing this tier does not download any model weights or run inference; that only happens the first time a `CellposeSegmenter`/`TrackastraLinker` instance is actually used.
- **`stardist`** (`pip install -e .[stardist]`) — adds `stardist` + `tensorflow>=2.16,<2.20` for the `StarDistSegmenter`. Left uninstalled by default since it pulls in a second heavy DL framework alongside torch; the segmenter is registered either way and raises a clear install hint until you opt in.
  - macOS / co-install note: `tensorflow>=2.20` and `pyarrow<22` (ultrack pins `pyarrow>=16.1,<20`) crash with `mutex lock failed: Invalid argument` if both load in one process. This extra caps tensorflow below 2.20 so it can share an env with `lightweight` (ultrack). If you need tensorflow 2.20+, use a separate env for StarDist rather than forcing `pyarrow>=22` (that conflicts with ultrack).
