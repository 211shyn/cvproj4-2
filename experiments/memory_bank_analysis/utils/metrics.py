"""Metrics: GT IoU, DAVIS-style J/F, drift, contamination, bootstrap statistics."""

from __future__ import annotations

import math
from typing import Dict, Iterable, Optional

import cv2
import numpy as np


# ------------------------------------------------------------------ GT IoU (memory quality)
def mask_iou(pred: np.ndarray, gt: np.ndarray, void: Optional[np.ndarray] = None) -> Optional[float]:
    """IoU between binary masks.  Returns None when both are empty (undefined)."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if void is not None:
        keep = ~void.astype(bool)
        pred = pred & keep
        gt = gt & keep
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return None
    return float(np.logical_and(pred, gt).sum() / union)


# ------------------------------------------------------------------ DAVIS evaluation (J, F)
# Re-implementation of davis2017-evaluation (davis2017/metrics.py), same constants.
def db_eval_iou(annotation: np.ndarray, segmentation: np.ndarray, void_pixels=None) -> float:
    annotation = annotation.astype(bool)
    segmentation = segmentation.astype(bool)
    if void_pixels is not None:
        void_pixels = void_pixels.astype(bool)
        annotation = annotation & ~void_pixels
        segmentation = segmentation & ~void_pixels
    union = np.sum(segmentation | annotation)
    if np.isclose(union, 0):
        return 1.0
    return float(np.sum(segmentation & annotation) / union)


def _seg2bmap(seg: np.ndarray) -> np.ndarray:
    seg = seg.astype(bool)
    e = np.zeros_like(seg)
    s = np.zeros_like(seg)
    se = np.zeros_like(seg)
    e[:, :-1] = seg[:, 1:]
    s[:-1, :] = seg[1:, :]
    se[:-1, :-1] = seg[1:, 1:]
    b = seg ^ e | seg ^ s | seg ^ se
    b[-1, :] = seg[-1, :] ^ e[-1, :]
    b[:, -1] = seg[:, -1] ^ s[:, -1]
    b[-1, -1] = 0
    return b


def _disk(radius: int) -> np.ndarray:
    # identical to skimage.morphology.disk
    L = np.arange(-radius, radius + 1)
    X, Y = np.meshgrid(L, L)
    return ((X ** 2 + Y ** 2) <= radius ** 2).astype(np.uint8)


def db_eval_boundary(annotation: np.ndarray, segmentation: np.ndarray, void_pixels=None, bound_th=0.008) -> float:
    fg = segmentation.astype(bool)
    gt = annotation.astype(bool)
    if void_pixels is not None:
        keep = ~void_pixels.astype(bool)
        fg = fg & keep
        gt = gt & keep
    bound_pix = bound_th if bound_th >= 1 else np.ceil(bound_th * np.linalg.norm(fg.shape))
    fg_b = _seg2bmap(fg)
    gt_b = _seg2bmap(gt)
    d = _disk(int(bound_pix))
    fg_dil = cv2.dilate(fg_b.astype(np.uint8), d)
    gt_dil = cv2.dilate(gt_b.astype(np.uint8), d)
    gt_match = gt_b * fg_dil
    fg_match = fg_b * gt_dil
    n_fg, n_gt = np.sum(fg_b), np.sum(gt_b)
    if n_fg == 0 and n_gt > 0:
        precision, recall = 1.0, 0.0
    elif n_fg > 0 and n_gt == 0:
        precision, recall = 0.0, 1.0
    elif n_fg == 0 and n_gt == 0:
        precision, recall = 1.0, 1.0
    else:
        precision = np.sum(fg_match) / float(n_fg)
        recall = np.sum(gt_match) / float(n_gt)
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def davis_object_jf(gt_masks: np.ndarray, pred_masks: np.ndarray, void: Optional[np.ndarray] = None,
                    with_f: bool = True, n_threads: int = 1) -> Dict[str, float]:
    """Per-object J/F mean over frames 1..T-2 (first and last frame excluded, as in davis2017-evaluation).

    gt_masks, pred_masks: [T, H, W] bool; void: [T, H, W] bool or None.
    """
    T = gt_masks.shape[0]
    idx = list(range(1, T - 1) if T > 2 else range(T))
    J = [db_eval_iou(gt_masks[t], pred_masks[t], None if void is None else void[t]) for t in idx]
    if not with_f:
        return {"J": float(np.mean(J)), "F": float("nan"), "n_frames_eval": len(J)}
    fb = lambda t: db_eval_boundary(gt_masks[t], pred_masks[t], None if void is None else void[t])
    if n_threads > 1:
        from concurrent.futures import ThreadPoolExecutor  # cv2 / numpy release the GIL
        with ThreadPoolExecutor(n_threads) as ex:
            F = list(ex.map(fb, idx))
    else:
        F = [fb(t) for t in idx]
    return {"J": float(np.mean(J)), "F": float(np.mean(F)), "n_frames_eval": len(J)}


# ------------------------------------------------------------------ feature-space metrics
def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    return 1.0 - np.sum(a * b, axis=-1) / np.maximum(na * nb, 1e-12)


def drift_curves(vectors: np.ndarray, valid: np.ndarray) -> Dict[str, np.ndarray]:
    """Reference drift (vs first valid vector) and step-wise drift (vs previous valid vector).

    vectors: [T, D] ordered by frame index; valid: [T] bool.  Invalid entries -> NaN.
    Step-wise drift skips invalid frames (compares to the last *valid* frame).
    """
    T = len(vectors)
    ref = np.full(T, np.nan)
    step = np.full(T, np.nan)
    vi = np.where(valid)[0]
    if len(vi) == 0:
        return {"reference": ref, "stepwise": step}
    z0 = vectors[vi[0]]
    ref[vi] = cosine_distance(vectors[vi], z0[None])
    prev = None
    for t in vi:
        if prev is not None:
            step[t] = cosine_distance(vectors[t], vectors[prev])
        prev = t
    return {"reference": ref, "stepwise": step}


def contamination_rate(selected_ious: Iterable, threshold: float) -> Dict[str, float]:
    """Fraction of selected evaluable memories with GT IoU < threshold (None/NaN excluded)."""
    vals = np.array([np.nan if v is None else v for v in selected_ious], dtype=float)
    ev = vals[~np.isnan(vals)]
    n_ex = int(np.isnan(vals).sum())
    if len(ev) == 0:
        return {"rate": float("nan"), "n_low": 0, "n_evaluable": 0, "n_excluded": n_ex}
    n_low = int((ev < threshold).sum())
    return {"rate": n_low / len(ev), "n_low": n_low, "n_evaluable": int(len(ev)), "n_excluded": n_ex}


# ------------------------------------------------------------------ statistics
def bootstrap_ci(values, n_boot=10000, ci=0.95, seed=0, stat=np.mean):
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if len(v) == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    boots = stat(v[rng.integers(0, len(v), size=(n_boot, len(v)))], axis=1)
    lo, hi = np.quantile(boots, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return (float(stat(v)), float(lo), float(hi))


def paired_test(a, b, n_boot=10000, seed=0) -> Dict[str, float]:
    """Video-level paired comparison of b - a: mean diff, bootstrap CI, Wilcoxon p, win counts."""
    from scipy.stats import wilcoxon

    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = ~(np.isnan(a) | np.isnan(b))
    a, b = a[m], b[m]
    d = b - a
    out = {"n_pairs": int(len(d))}
    if len(d) == 0:
        return out
    mean, lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=seed)
    out.update({"mean_diff": mean, "ci95_lo": lo, "ci95_hi": hi,
                "n_b_better": int((d > 0).sum()), "n_a_better": int((d < 0).sum()), "n_tie": int((d == 0).sum())})
    try:
        out["wilcoxon_p"] = float(wilcoxon(d, zero_method="wilcox").pvalue) if np.any(d != 0) and len(d) >= 5 else float("nan")
    except ValueError:
        out["wilcoxon_p"] = float("nan")
    return out
