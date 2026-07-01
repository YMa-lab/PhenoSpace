# PhenoSpace

PHENOtype-aligned SPAtial Cellular Evidence for Spatial Transcriptomics Phenotype Prediction

PhenoSpace is a graph-based multi-sample learning framework for patient-level phenotype prediction from spatially resolved transcriptomics. It employs pseudo-label-based inter-sample communication and entropy-based filtering to identify phenotype-associated spatial regions, enabling accurate phenotype prediction alongside spot-level certainty scores and patient-level embeddings for downstream biological interpretation.

## Installation

### Recommended: conda

```bash
git clone <repo-url> phenospace
cd phenospace
conda env create -f environment.yml      # mamba env create … also works
conda activate phenospace
```

The conda file pins `pytorch-cuda=12.1`. If your driver needs CUDA 11.8,
edit that line in `environment.yml` before running `conda env create`. For
CPU-only installs, drop the `pytorch-cuda` line and the `nvidia` channel.

### Fallback: pip

```bash
pip install -r requirements.txt
```

This route is sensitive to `torch` / `torch-scatter` / `torch-geometric`
build ordering. If pip fails on `torch-scatter`, install `torch` first
and then `torch-scatter` from PyG's wheel index for your exact torch + CUDA
combo (https://data.pyg.org/whl/). The conda path avoids this entirely.

## Quick start

```python
from phenospace import run_phenospace

results = run_phenospace(
    train_folder="data/train/",      # folder of raw .h5ad files
    test_folder="data/test/",
    label_state="disease",           # key in adata.uns holding the label
    # class_dict=None -> auto-inferred from the union of train + test labels

    # preprocessing
    min_counts=100, min_cells=5, target_sum=1e4,
    resolution="spot",               # or "single_cell" (identity graph)

    # training
    epochs=60, batch_size=8, seed=42, init_random_state=33, # seed for global initialization, init_random_state for model intialization

    save_latents=True,
)

print(results["test_acc"], results["test_f1"])
```

The pipeline gathers all train+test AnnData, applies per-sample QC, intersects
the gene set across all samples, log-normalises, builds a kNN spatial graph
from `adata.obsm["spatial"]`, and trains PhenoSpace.

After `save_latents=True`, each AnnData is rewritten with:

- `adata.obsm["X_phenospace"]` — per-spot spot encoder embedding
- `adata.obsm["spot_logits"]` / `adata.obsm["spot_probs"]` - per-spot prediction for pseudo labels
- `adata.uns["sample_embedding"]` — aggregated sample-level vector
- `adata.obs["certainty"]`, `adata.obs["entropy"]`, `adata.obs["norm_entropy"]`, -per-spot certainty related data

See `tutorial.ipynb` for an end-to-end walkthrough.

## Fixed manuscript hyperparameters

These match the values used in the paper and are not exposed as arguments:

| | |
|---|---|
| input modality | gene expression |
| latent dim (`zdim`) | 1024 |
| spot classifier hidden | `[512, 512]` |
| patient classifier hidden | `[512]` |
| entropy filter | enabled, rate = 0.3 |
| patient / spot CE weights | 1.0 / 1.0 |

## Input requirements

Each .h5ad file must contain:

- `adata.X` — spot × gene expression (raw counts).
- `adata.obsm["spatial"]` — 2-D spatial coordinates per spot.
- `adata.uns[label_state]` — the sample-level label string.

The same label space must appear across train and test folders. If you want
a fixed label → index mapping, pass it explicitly via `class_dict=`.

## Repository layout

```
phenospace/
├── __init__.py        public API
├── pipeline.py        run_phenospace(...) entry point
├── preprocess.py      qc_filter / intersect_genes / log_normalize / build_knn_edge_index
├── trainer.py         PhenoSpaceTrainer (single train/test run)
├── model.py           PhenoSpaceModel (Lightning module)
├── submodules.py      encoder blocks
├── layers.py          GCN / MLP primitives
├── dataset.py         AnnData -> PyG graph + DataModule
└── utils.py           write latents / certainty back into AnnData
tutorial.ipynb
requirements.txt
```
