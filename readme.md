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
- **`stardist`** (`pip install -e .[stardist]`) — adds `stardist` + `tensorflow` for the `StarDistSegmenter`. Left uninstalled by default since it pulls in a second heavy DL framework alongside torch; the segmenter is registered either way and raises a clear install hint until you opt in.
  - macOS gotcha: `tensorflow>=2.20` and `pyarrow<22` (the version `ultrack`/`traccuracy` pin) bundle incompatible protobuf/abseil builds and crash with `mutex lock failed: Invalid argument` if both get imported in the same process. This extra pulls in `pyarrow>=22` to avoid it — if you see that crash, run `pip install -U "pyarrow>=22"`.
