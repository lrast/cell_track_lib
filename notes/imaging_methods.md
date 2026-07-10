# Imaging methods: Biohub Cell Tracking During Development

Notes on the structure of the raw imaging data, based on inspecting the downloaded
Zarr metadata (`data/train/44b6_0db75fae.zarr`) plus public info about the source of
the dataset (Chan Zuckerberg Biohub / Royer Group, Zebrahub).

## Data structure

Each embryo's raw image is a single-resolution OME-Zarr (v3) group — there is no
multiscale pyramid, just one array at path `"0"`.

- **Axes:** exactly 4 — `(T, Z, Y, X)`. No channel axis.
- **Example shape:** `44b6_0db75fae` is `(T=100, Z=64, Y=256, X=256)`, `uint16`.
- **Voxel scale** (identical across every embryo checked, both `44b6_*` and `6bba_*`
  ID families, train and test): `t=1s`, `z=1.625um`, `y=x=0.40625um` — i.e. Z is
  ~4x coarser than XY.
- **Chunking:** one chunk per timepoint, covering the full `(Z, Y, X)` volume.

## Channels

There is **no channel axis at all**, and no `omero` metadata block (the standard
place OME-Zarr stores channel name/color/LUT info). Confirmed identical 4-axis
`(T, Z, Y, X)` structure across both embryo-ID families and the test clips.

**Every embryo in this competition is single-channel** — one fluorescence channel
imaged over time. The two ID prefixes (`44b6_...`, `6bba_...`) are two distinct
source embryos/imaging sessions, not two channels of the same embryo.

## Staining

No fluorophore name is embedded in the metadata, but the data is almost certainly
using an **H2B fusion nuclear marker** (histone H2B tagged with a fluorescent
protein) — the standard live-imaging nuclear reporter in zebrafish developmental
biology:

- Visually, MIPs show bright, round, tightly-packed blobs of roughly nuclear
  size/density rather than diffuse cytoplasmic or membrane-outlined staining.
- External descriptions of this dataset (and the related Zebrahub atlas from the
  same lab) describe imaging zebrafish embryos with nuclear-localized reporters.

Practical implication: the `geff` ground-truth tracks are **point annotations at
nucleus centroids**, not segmentation masks — consistent with a nuclear-only
marker where you track dots, not cell boundaries. There is no second channel for
cytoplasm/membrane.

Intensity is raw `uint16` camera counts, background near 0, with per-embryo
variation in brightness (e.g. 99.9th percentile ~2174 for `44b6_0db75fae`, ~4319
max for the `44b6_0113de3b` test clip) — normal exposure/expression-level
variation across imaging sessions.

## Imaging modality: light-sheet, not two-photon

Each voxel is a fluorescence intensity measurement (camera counts) at a 3D point
and time — the same underlying physical quantity you'd get from any fluorescence
microscope, including two-photon. However, the acquisition technique here is
**light-sheet fluorescence microscopy**, not two-photon point-scanning.

This dataset comes from Chan Zuckerberg Biohub's Royer Group (the same group
behind the Zebrahub developmental atlas), who image zebrafish embryos with their
in-house **DaXi** light-sheet microscope. Two-photon is a point-scanning
technique (good optical sectioning/depth, but slow volumetric rates and real
phototoxicity cost) — not well suited to continuously imaging a whole live
embryo for 100+ timepoints. Light-sheet illuminates a whole plane at once and
images it with a camera orthogonal to the sheet, enabling fast, low-phototoxicity
capture of full 3D volumes (here `64x256x256`) every second over long
time-lapses — exactly what's needed for whole-embryo lineage tracing.

This also explains the anisotropic voxel scale: XY sampling is fine (`0.406um`)
but Z step is ~4x coarser (`1.625um`), consistent with light-sheet thickness and
single-objective detection geometry limiting axial resolution more than lateral.

## Sources

- Zarr group/array metadata inspected directly from the downloaded competition
  data (`data/train/44b6_0db75fae.zarr/zarr.json`, `.../0/zarr.json`) and geff
  graph metadata (`data/train/44b6_0db75fae.geff/zarr.json`).
- [Biohub - Cell Tracking During Development (Kaggle)](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development)
- [image.sc forum announcement](https://forum.image.sc/t/biohub-cell-tracking-during-development-kaggle-competition/121671)
- [FEBS Network: Biohub Calls on AI Community to Transform 3D Cell Tracking](https://network.febs.org/posts/biohub-calls-on-ai-community-to-transform-3d-cell-tracking)
- [Zebrahub imaging page](https://zebrahub.sf.czbiohub.org/imaging) (same lab, DaXi light-sheet microscope)
