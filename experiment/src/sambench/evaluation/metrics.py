"""LaSOT One-Pass-Evaluation metrics (Success AUC, Precision, Normalized Precision).

The numerical protocol follows the python evaluation code of ``visionml/pytracking``
(``analysis/extract_results.py`` + ``analysis/plot_results.py``), which is the
evaluation lineage used for the SAMURAI paper (see SAMURAI issue #74).  It has been
cross-checked numerically against that code in ``tests/test_metrics.py`` (the test
imports the reference functions from a local pytracking checkout when one is
available; nothing from it is copied into this repository).

Protocol details that matter (all replicated here):

* Boxes are ``xywh`` with the *inclusive-pixel* convention (``w - 1`` terms) for
  both IoU and center distance.
* The first prediction is replaced by the GT of frame 0 (initialisation frame).
* Predicted boxes of zero size are replaced by the previous prediction.
* A frame counts only if the GT box is valid (all four values > 0) **and** the
  target is visible (not ``full_occlusion`` and not ``out_of_view``).  Invalid /
  absent frames are *misses* at every threshold (IoU = -1, center errors = inf)
  and stay in the denominator unless ``exclude_invalid_frames=True``.
* Success AUC  = mean of the success curve over IoU thresholds 0, 0.05, ..., 1.0.
* Precision    = center-error curve value at 20 px (threshold index 20 of 0..50).
* Norm. Precision (pytracking convention) = normalized-center-error curve value at
  index 20 of ``arange(0, 51) / 100`` i.e. threshold 0.20.  The LaSOT paper also
  describes the *area* under that curve (thresholds 0..0.5); it is reported as
  ``norm_precision_auc`` for completeness.  Which of the two a given paper table
  uses is not always stated -- compare like with like.

Sequence-level curves are averaged over sequences with equal weight.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IOU_THRESHOLDS = np.arange(0.0, 1.0 + 0.05, 0.05)            # 21 points
CENTER_THRESHOLDS = np.arange(0, 51, dtype=np.float64)       # 51 points, pixels
NORM_CENTER_THRESHOLDS = np.arange(0, 51, dtype=np.float64) / 100.0
PRECISION_INDEX = 20                                         # 20 px / 0.20


class EvaluationError(ValueError):
    pass


def center_error(pred: np.ndarray, gt: np.ndarray, normalized: bool = False) -> np.ndarray:
    pc = pred[:, :2] + 0.5 * (pred[:, 2:] - 1.0)
    gc = gt[:, :2] + 0.5 * (gt[:, 2:] - 1.0)
    if normalized:
        with np.errstate(divide="ignore", invalid="ignore"):
            pc = pc / gt[:, 2:]
            gc = gc / gt[:, 2:]
    return np.sqrt(((pc - gc) ** 2).sum(axis=1))


def iou_overlap(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    tl = np.maximum(pred[:, :2], gt[:, :2])
    br = np.minimum(pred[:, :2] + pred[:, 2:] - 1.0, gt[:, :2] + gt[:, 2:] - 1.0)
    sz = np.clip(br - tl + 1.0, 0.0, None)
    inter = sz.prod(axis=1)
    union = pred[:, 2:].prod(axis=1) + gt[:, 2:].prod(axis=1) - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return inter / union


@dataclass
class SequenceErrors:
    iou: np.ndarray
    center: np.ndarray
    norm_center: np.ndarray
    valid: np.ndarray        # GT valid AND target visible
    pred: np.ndarray         # the prediction actually evaluated (after protocol fixes)


def sequence_errors(pred, gt, target_visible=None) -> SequenceErrors:
    pred = np.array(pred, dtype=np.float64, copy=True).reshape(-1, 4)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1, 4)
    if np.isnan(pred).any() or (pred[:, 2:] < 0.0).any():
        raise EvaluationError("invalid prediction values (NaN or negative size)")
    if np.isnan(gt).any():
        raise EvaluationError("NaN in ground truth")

    # zero-size predictions inherit the previous box (pytracking behaviour)
    if (pred[:, 2:] == 0.0).any():
        for i in range(1, pred.shape[0]):
            if (pred[i, 2:] == 0.0).any():
                pred[i, :] = pred[i - 1, :]

    if pred.shape[0] != gt.shape[0]:
        if pred.shape[0] > gt.shape[0]:
            pred = pred[: gt.shape[0]]          # LaSOT: tolerate extra trailing rows
        else:
            raise EvaluationError(
                f"prediction has {pred.shape[0]} rows but GT has {gt.shape[0]}")

    pred[0, :] = gt[0, :]

    valid = (gt > 0.0).sum(axis=1) == 4
    if target_visible is not None:
        tv = np.asarray(target_visible, dtype=bool)
        if tv.shape[0] != gt.shape[0]:
            raise EvaluationError("target_visible length differs from GT length")
        valid = valid & tv
    else:
        tv = np.ones(gt.shape[0], dtype=bool)

    err_c = center_error(pred, gt)
    err_n = center_error(pred, gt, normalized=True)
    err_i = iou_overlap(pred, gt)

    err_c[~valid] = np.inf
    err_n[~valid] = -1.0
    err_i[~valid] = -1.0
    # LaSOT: absent target is always a miss for both center metrics
    err_n[~tv] = np.inf
    err_c[~tv] = np.inf
    if np.isnan(err_i).any():
        raise EvaluationError("NaN in computed overlap")
    return SequenceErrors(err_i, err_c, err_n, valid, pred)


@dataclass
class SequenceCurves:
    success: np.ndarray      # (21,)
    precision: np.ndarray    # (51,)
    norm_precision: np.ndarray  # (51,)
    mean_iou_valid: float
    n_frames: int
    n_valid: int


def sequence_curves(err: SequenceErrors, exclude_invalid_frames: bool = False) -> SequenceCurves:
    n_valid = int(err.valid.sum())
    length = n_valid if exclude_invalid_frames else err.iou.shape[0]
    if length <= 0:
        raise EvaluationError("sequence length zero")
    success = (err.iou[:, None] > IOU_THRESHOLDS[None, :]).sum(axis=0) / length
    prec = (err.center[:, None] <= CENTER_THRESHOLDS[None, :]).sum(axis=0) / length
    nprec = (err.norm_center[:, None] <= NORM_CENTER_THRESHOLDS[None, :]).sum(axis=0) / length
    miou = float(err.iou[err.valid].mean()) if n_valid else float("nan")
    return SequenceCurves(success, prec, nprec, miou, int(err.iou.shape[0]), n_valid)


def sequence_auc(curves: SequenceCurves) -> float:
    return float(curves.success.mean() * 100.0)


def aggregate(curves: list[SequenceCurves]) -> dict:
    """Dataset-level scores (equal weight per sequence), all in percent."""
    if not curves:
        raise EvaluationError("no sequences to aggregate")
    succ = np.mean([c.success for c in curves], axis=0) * 100.0
    prec = np.mean([c.precision for c in curves], axis=0) * 100.0
    nprec = np.mean([c.norm_precision for c in curves], axis=0) * 100.0
    return {
        "n_sequences": len(curves),
        "success_auc": float(succ.mean()),
        "precision": float(prec[PRECISION_INDEX]),
        "norm_precision": float(nprec[PRECISION_INDEX]),
        "norm_precision_auc": float(nprec.mean()),
        "success_curve": succ.tolist(),
        "precision_curve": prec.tolist(),
        "norm_precision_curve": nprec.tolist(),
        "iou_thresholds": IOU_THRESHOLDS.tolist(),
        "center_thresholds": CENTER_THRESHOLDS.tolist(),
        "norm_center_thresholds": NORM_CENTER_THRESHOLDS.tolist(),
    }


def zero_curves() -> SequenceCurves:
    """Curves of a sequence that produced no usable prediction (all frames missed)."""
    return SequenceCurves(np.zeros(len(IOU_THRESHOLDS)), np.zeros(len(CENTER_THRESHOLDS)),
                          np.zeros(len(NORM_CENTER_THRESHOLDS)), 0.0, 0, 0)
