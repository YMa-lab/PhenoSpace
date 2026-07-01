"""
utils.py — Post-processing helpers for PhenoSpace outputs.

These are invoked automatically by ``run_phenospace`` when
``save_latents=True``; the helpers are also exposed for users who want to
re-run the post-processing manually on an AnnData.
"""

import numpy as np
from scipy.special import softmax


# ── Saving model outputs into AnnData ─────────────────────────────────────────

def save_latents_to_adata(adata, results_dict: dict, file_name: str = None):
    """
    Write model outputs from encode_from_dataloader() into an AnnData object.

    Args:
        adata:        AnnData to update (in place).
        results_dict: Dict returned by model.encode_from_dataloader(), keyed by file_name.
        file_name:    Key to look up in results_dict. Falls back to adata.uns['file_name'].

    Written fields:
        adata.obsm['X_phenospace']    — spot-level GNN embeddings  [N, zdim]
        adata.obsm['spot_logits']     — raw spot classifier logits  [N, n_classes]
        adata.uns['sample_embedding'] — aggregated sample vector    [zdim]
    """
    if file_name is None:
        file_name = adata.uns.get('file_name')
    if file_name is None:
        raise ValueError(
            "file_name must be provided or stored in adata.uns['file_name']."
        )
    if file_name not in results_dict:
        raise KeyError(
            f"'{file_name}' not found in results_dict. "
            f"Available keys: {list(results_dict.keys())}"
        )

    r = results_dict[file_name]
    adata.obsm['X_phenospace']    = r['spot_latent']
    adata.obsm['spot_logits']     = r['spot_logits']
    adata.uns['sample_embedding'] = r['sample_latent']

    return adata


# ── Certainty / probability transform ─────────────────────────────────────────

def transform_to_certainty(adata, logit_key: str = 'spot_logits'):
    """
    Convert stored spot logits into probabilities and certainty scores.

    Args:
        adata:     AnnData with adata.obsm[logit_key] set (e.g. after save_latents_to_adata).
        logit_key: Key in adata.obsm holding raw logits. Default: 'spot_logits'.

    Written fields:
        adata.obsm['spot_probs']   — softmax probabilities        [N, n_classes]
        adata.obs['certainty']     — certainty per spot     [N]  (0–1, higher = more certain)
        adata.obs['entropy']       — Shannon entropy per spot     [N]  
        adata.obs['norm_entropy']  — entropy / log(n_classes)    [N]  (0 = certain, 1 = uniform)

    Returns:
        adata (modified in place)
    """
    if logit_key not in adata.obsm:
        raise KeyError(
            f"'{logit_key}' not found in adata.obsm. "
            "Run save_latents_to_adata() first."
        )

    logits    = adata.obsm[logit_key]               # [N, n_classes]
    n_classes = logits.shape[1]

    probs       = softmax(logits, axis=1)            # [N, n_classes]
    certainty   = probs.max(axis=1)                  # [N]
    entropy     = -np.sum(probs * np.log(probs + 1e-10), axis=1)   # [N]
    norm_entropy = entropy / np.log(n_classes + 1e-10)              # [N]

    adata.obsm['spot_probs']  = probs
    adata.obs['certainty']    = certainty
    adata.obs['entropy']      = entropy
    adata.obs['norm_entropy'] = norm_entropy

    return adata


def predicted_labels(adata, class_dict: dict, logit_key: str = 'spot_logits') -> None:
    """
    Add predicted spot labels to adata.obs['predicted_label'].

    Args:
        adata:      AnnData with adata.obsm[logit_key] set.
        class_dict: {label_str: int} mapping used during training.
        logit_key:  Key in adata.obsm holding raw logits.
    """
    if logit_key not in adata.obsm:
        raise KeyError(f"'{logit_key}' not found in adata.obsm.")

    # Invert class_dict: int → label_str
    idx_to_label = {v: k for k, v in class_dict.items()}

    logits        = adata.obsm[logit_key]
    pred_indices  = logits.argmax(axis=1)
    pred_labels   = np.array([idx_to_label[i] for i in pred_indices])

    adata.obs['predicted_label'] = pred_labels
    return adata
