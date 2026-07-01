"""
pipeline.py — Public entry point for PhenoSpace.

Example:
    from phenospace import run_phenospace

    results = run_phenospace(
        train_folder="data/train/",
        test_folder="data/test/",
        label_state="disease",
    )

The pipeline gathers all train+test AnnData, applies per-sample QC, intersects
the gene set across all samples, log-normalizes, builds a kNN spatial graph
for each sample, and then trains PhenoSpace. Architecture / loss / filter
hyperparameters are baked in (gene expression input, zdim=1024,
patient/spot classifier hidden = [512]/[512,512], entropy filter rate=0.3,
CE weights = 1.0); see the ``args`` Namespace built inside ``run_phenospace``.
"""

from __future__ import annotations

import glob
import json
import os
from argparse import Namespace
from typing import Union

import pytorch_lightning as pl
import scanpy as sc
import torch

from .dataset import convert_adata_to_graph
from .preprocess import build_knn_edge_index, preprocess_adatas
from .trainer import PhenoSpaceTrainer
from .utils import save_latents_to_adata, transform_to_certainty


# ── Resolution → spot-spot graph degree ───────────────────────────────────
# 'spot'        → symmetric kNN with k=6 (Visium-style platforms)
# 'single_cell' → identity graph, each cell is its own only neighbour
_RESOLUTION_K = {"spot": 6, "single_cell": 0}


def _load_h5ad_folder(folder: str):
    """Load all .h5ad files in ``folder``; stamp ``adata.uns['file_name']``."""
    if not os.path.isdir(folder):
        raise NotADirectoryError(f"Expected a directory of .h5ad files: {folder!r}")
    paths = sorted(glob.glob(os.path.join(folder, "*.h5ad")))
    if not paths:
        raise FileNotFoundError(f"No .h5ad files found in: {folder}")
    adatas = []
    for p in paths:
        a = sc.read_h5ad(p)
        if "file_name" not in a.uns:
            a.uns["file_name"] = os.path.basename(p)
        adatas.append(a)
    return adatas

def _resolve_class_dict(
    class_dict: Union[dict, str, None],
    train_adatas,
    test_adatas,
    label_state: str,
) -> dict:
    """
    Resolve ``class_dict`` to a ``{label_str: int}`` mapping.

    Accepts a dict, a path to a JSON file, or ``None``. When ``None``, the
    mapping is auto-inferred from the union of labels found in *both* train
    and test AnnData, sorted alphabetically and indexed 0..N-1, so every
    label that can appear at lookup time has an assigned index.

    When a dict or JSON path is provided, the mapping is used as-is and
    validated to cover every train and test label; an unseen label raises
    a ValueError instead of failing later inside ``convert_adata_to_graph``.
    """
    all_adatas = list(train_adatas) + list(test_adatas)
    seen_labels = {a.uns[label_state] for a in all_adatas}

    if class_dict is None:
        return {label: i for i, label in enumerate(sorted(seen_labels))}

    if isinstance(class_dict, str):
        with open(class_dict, "r") as f:
            class_dict = json.load(f)

    if isinstance(class_dict, dict):
        missing = seen_labels - set(class_dict)
        if missing:
            raise ValueError(
                f"class_dict is missing entries for labels found in the data: "
                f"{sorted(missing)}. Either add them to class_dict or pass "
                f"class_dict=None to auto-infer."
            )
        return class_dict

    raise TypeError(f"class_dict must be dict | str | None, got {type(class_dict).__name__}")


def _attach_latents(adatas, latents_dict):
    """Write spot embeddings / certainty into each AnnData in place."""
    for adata in adatas:
        fname = adata.uns.get("file_name")
        if fname in latents_dict:
            save_latents_to_adata(adata, latents_dict, file_name=fname)
            transform_to_certainty(adata)
        else:
            print(f"  Warning: no latents found for {fname!r}, skipping.")


def run_phenospace(
    train_folder: str,
    test_folder: str,
    label_state: str,
    class_dict: Union[dict, str, None] = None,
    # ── Preprocessing ──
    min_counts: int = 100,
    min_cells: int = 5,
    target_sum: float = 1e4,
    resolution: str = "spot",
    # ── Training ──
    epochs: int = 60,
    extra: int = 30,
    lr: float = 1e-4,
    weight_decay: float = 0.0,
    batch_size: int = 8,
    seed: int = 42,
    init_random_state: int = 33,
    # ── Output ──
    save_latents: bool = True,
) -> dict:
    """
    Train PhenoSpace once on a fixed train/test split.

    The pipeline:
      1. Loads all .h5ad files from ``train_folder`` and ``test_folder``.
      2. Filters spots and genes (``qc_filter``) per sample.
      3. Intersects the gene set across all samples.
      4. Log-normalizes each sample.
      5. Builds a per-sample spot-spot graph from ``adata.obsm['spatial']``
         (kNN with k=6 for ``resolution='spot'``, identity / self-loop-only
         for ``resolution='single_cell'``).
      6. Trains PhenoSpace and evaluates on the test samples.
      7. Optionally writes spot embeddings, certainty, and the
         sample-level embedding back into the AnnData.

    Args:
        train_folder:       Directory of train .h5ad files.
        test_folder:        Directory of test .h5ad files.
        label_state:        Key in ``adata.uns`` that holds the sample label.
        class_dict:         ``{label_str: int}`` mapping, OR path to a JSON,
                            OR ``None`` to auto-infer from the union of train
                            and test labels. An explicit mapping is validated
                            to cover every label that appears in the data.

        min_counts:         Spots with ``n_genes_by_counts`` ≤ this are dropped.
        min_cells:          Genes detected in ≤ this many spots are dropped.
        target_sum:         ``sc.pp.normalize_total`` target.
        resolution:         ``"spot"`` (default) builds a symmetric kNN
                            spatial graph with k=6 per sample. ``"single_cell"``
                            builds an identity graph (every cell is its own
                            only neighbour, one self-loop per node) — use
                            this for Slide-seq / MERFISH / dissociated
                            scRNA-seq where there is no meaningful
                            nearest-spot neighbourhood.

        epochs, extra, lr, weight_decay, batch_size, seed:
                            Training hyperparameters.

        save_latents:       If True, attach per-spot/per-sample latents,
                            certainty, and entropy onto each
                            AnnData (in memory) before returning. Nothing
                            is written to disk; the enriched AnnData are
                            returned in ``results['train_adatas']`` /
                            ``results['test_adatas']``.

    Returns:
        dict with:
          ``train_acc``    — patient-level accuracy on the train split
          ``train_f1``     — patient-level weighted F1 on the train split
          ``test_acc``     — patient-level accuracy on the test split
          ``test_f1``      — patient-level weighted F1 on the test split
          ``class_dict``   — resolved label → index mapping
          ``train_adatas`` — preprocessed (and updated, if ``save_latents``) AnnData
          ``test_adatas``  — preprocessed (and updated, if ``save_latents``) AnnData
    """
    # ── 1. Load ──
    print(f"Loading train data from: {train_folder}")
    train_adatas = _load_h5ad_folder(train_folder)
    print(f"  {len(train_adatas)} sample(s) loaded.")

    print(f"Loading test data from:  {test_folder}")
    test_adatas = _load_h5ad_folder(test_folder)
    print(f"  {len(test_adatas)} sample(s) loaded.\n")

    # ── 2. Resolve class_dict (before QC; labels live in adata.uns) ──
    resolved_class_dict = _resolve_class_dict(class_dict, train_adatas, test_adatas, label_state)
    print(f"Class mapping: {resolved_class_dict}\n")

    # ── 3. QC + gene intersection + log1p (over train ∪ test) ──
    print("Preprocessing (QC -> intersect genes -> log1p)...")
    n_train = len(train_adatas)
    all_adatas = preprocess_adatas(
        train_adatas + test_adatas,
        min_counts=min_counts,
        min_cells=min_cells,
        target_sum=target_sum,
    )
    train_adatas = all_adatas[:n_train]
    test_adatas  = all_adatas[n_train:]
    print(f"  Common gene set size: {train_adatas[0].n_vars}\n")

    # ── 4. Determinism ──
    pl.seed_everything(seed, workers=True)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # ── 5. Resolve resolution → graph k, then build edge_index per sample ──
    if resolution not in _RESOLUTION_K:
        raise ValueError(
            f"resolution must be one of {sorted(_RESOLUTION_K)}, got {resolution!r}."
        )
    n_neighbors = _RESOLUTION_K[resolution]
    if n_neighbors == 0:
        print("Building identity (self-loop only) spatial graphs for single-cell data...")
    else:
        print(f"Building {n_neighbors}-NN spatial graphs...")
    train_graphs = [
        convert_adata_to_graph(a, resolved_class_dict, label_state,
                               build_knn_edge_index(a, n_neighbors=n_neighbors))
        for a in train_adatas
    ]
    test_graphs = [
        convert_adata_to_graph(a, resolved_class_dict, label_state,
                               build_knn_edge_index(a, n_neighbors=n_neighbors))
        for a in test_adatas
    ]

    # ── 6. Build args namespace expected by the trainer/model ──
    args = Namespace(
        # training
        epochs=epochs,
        extra=extra,
        lr=lr,
        wd=weight_decay,
        batch_size=batch_size,
        init_random_state=init_random_state,
        # architecture
        zdim=1024,
        enc_dims=[],
        agg_dims=[512],
        spot_cls_dims=[512, 512],
        out_dim=len(resolved_class_dict),
        # loss
        patient_cls_weight=1.0,
        spot_cls_weight=1.0,
        # entropy filter
        filter_rate=0.3,
        # inference
        latent_download=save_latents,
    )

    # ── 7. Train ──
    trainer = PhenoSpaceTrainer(args)
    results = trainer.fit_and_evaluate(args, train_graphs, test_graphs)

    print("\n── Results ───────────────────────────────")
    print(f"  Train accuracy   : {results['train_acc']}")
    print(f"  Train weighted F1: {results['train_f1']}")
    print(f"  Test  accuracy   : {results['test_acc']}")
    print(f"  Test  weighted F1: {results['test_f1']}")
    print("──────────────────────────────────────────\n")

    # ── 8. Attach latents/certainty onto each AnnData (in memory only) ──
    if save_latents:
        all_latents = {
            **results.get("train_latents", {}),
            **results.get("test_latents",  {}),
        }
        _attach_latents(train_adatas, all_latents)
        _attach_latents(test_adatas,  all_latents)

    return {
        "train_acc": results["train_acc"],
        "train_f1":  results["train_f1"],
        "test_acc":  results["test_acc"],
        "test_f1":   results["test_f1"],
        "class_dict":   resolved_class_dict,
        "train_adatas": train_adatas,
        "test_adatas":  test_adatas,
    }
