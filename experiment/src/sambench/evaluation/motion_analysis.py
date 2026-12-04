"""Motion-model evaluation from ``--debug`` logs (post hoc; GT is joined only here, after tracking).

Per frame where the Kalman filter produced a prediction (``kf_predicted_xyxy_1024``, i.e. the
*predicted* state before that frame's update) and the target is annotated as visible:

* ``pred_iou``      IoU(predicted box, GT)                       -- one-step box prediction IoU
* ``center_err``    centre distance in original-frame pixels
* ``scale_err``     |log(sqrt(w_p h_p) / sqrt(w_g h_g))|           -- 0 = correct size
* occlusion recovery: the same errors in the first ``RECOVERY_WINDOW`` frames after each
  annotated re-appearance (frames without a KF prediction, e.g. after a KF reset, are counted
  separately as ``recovery_frames_without_prediction``)
* ``kf_resets``     KF (re-)initialisations after the first one (``kf_branch == "init"``)

Adaptive internals (``motion_info``): confidence, r_scale, NIS, q_scale per update.
None of these are official benchmark metrics.
"""
from __future__ import annotations

import math

import numpy as np

from ..logging.debug_hooks import load_jsonl
from .occlusion import reappearance_frames

RECOVERY_WINDOW = 10


def _xywh(box_xyxy_1024, H, W):
    x1, y1, x2, y2 = box_xyxy_1024
    sx, sy = W / 1024.0, H / 1024.0
    return np.array([x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy], float)


def _iou(a, g):
    if a[2] <= 0 or a[3] <= 0 or g[2] <= 0 or g[3] <= 0:
        return 0.0
    ix = max(0.0, min(a[0] + a[2], g[0] + g[2]) - max(a[0], g[0]))
    iy = max(0.0, min(a[1] + a[3], g[1] + g[3]) - max(a[1], g[1]))
    inter = ix * iy
    union = a[2] * a[3] + g[2] * g[3] - inter
    return inter / union if union > 0 else 0.0


def frame_rows(seq, debug_path) -> list[dict]:
    _, recs = load_jsonl(debug_path)
    H, W = seq.frame_size
    vis = seq.target_visible
    rows = []
    for r in recs:
        i = r["frame_idx"]
        if i >= seq.num_frames or r.get("is_init_cond_frame"):
            continue
        row = {"frame": i, "branch": r.get("kf_branch"), "pred_iou": np.nan, "center_err": np.nan,
               "scale_err": np.nan, "valid": False}
        kf = r.get("kf_predicted_xyxy_1024")
        g = np.asarray(seq.gt[i], float)
        if isinstance(kf, list) and vis[i] and g[2] > 0 and g[3] > 0:
            p = _xywh(kf, H, W)
            row["valid"] = True
            row["pred_iou"] = _iou(p, g)
            row["center_err"] = float(np.hypot(p[0] + p[2] / 2 - g[0] - g[2] / 2, p[1] + p[3] / 2 - g[1] - g[3] / 2))
            if p[2] > 0 and p[3] > 0:
                row["scale_err"] = abs(0.5 * math.log((p[2] * p[3]) / (g[2] * g[3])))
        row["has_pred"] = isinstance(kf, list)
        mi = r.get("motion_info")
        if isinstance(mi, dict):
            for k in ("confidence", "r_scale", "nis", "q_scale", "q_target"):
                v = mi.get(k)
                row[k] = float(v) if isinstance(v, (int, float)) else np.nan
            row["obs_valid"] = mi.get("valid")
        if "q_scale_used_in_predict" in r:
            row["q_used"] = r["q_scale_used_in_predict"]
        rows.append(row)
    return rows


def _nanmean(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if x.size and np.any(np.isfinite(x)) else None


def summarize_sequence(seq, rows: list[dict], nis_threshold: float = 9.4877) -> dict:
    valid = [r for r in rows if r["valid"]]
    by_frame = {r["frame"]: r for r in rows}
    rec_err, rec_iou, rec_missing = [], [], 0
    for f0 in reappearance_frames(seq.target_visible):
        for f in range(f0, min(f0 + RECOVERY_WINDOW, seq.num_frames)):
            r = by_frame.get(f)
            if r is None or not seq.target_visible[f]:
                continue
            if r["valid"]:
                rec_err.append(r["center_err"])
                rec_iou.append(r["pred_iou"])
            else:
                rec_missing += 1
    inits = sum(1 for r in rows if r["branch"] == "init")
    out = {
        "sequence": seq.name, "frames": len(rows), "frames_with_prediction": sum(r["has_pred"] for r in rows),
        "frames_evaluated": len(valid),
        "pred_iou": _nanmean([r["pred_iou"] for r in valid]),
        "center_err": _nanmean([r["center_err"] for r in valid]),
        "median_center_err": float(np.nanmedian([r["center_err"] for r in valid])) if valid else None,
        "scale_err": _nanmean([r["scale_err"] for r in valid]),
        "recovery_center_err": _nanmean(rec_err), "recovery_pred_iou": _nanmean(rec_iou),
        "recovery_frames_evaluated": len(rec_err), "recovery_frames_without_prediction": rec_missing,
        "kf_resets": max(0, inits - 1),
        "kf_resets_per_1000_frames": 1000.0 * max(0, inits - 1) / max(1, len(rows)),
        "frac_kf_weighted": float(np.mean([r["branch"] == "kf_weighted" for r in rows])) if rows else None,
    }
    ad = [r for r in rows if "confidence" in r]
    if ad:
        upd = [r for r in ad if r.get("obs_valid")]
        out.update({
            "adaptive_updates": len(upd),
            "adaptive_invalid_obs": sum(1 for r in ad if r.get("obs_valid") is False),
            "mean_confidence": _nanmean([r["confidence"] for r in upd]),
            "mean_r_scale": _nanmean([r["r_scale"] for r in upd]),
            "mean_nis": _nanmean([r["nis"] for r in upd]),
            "frac_nis_above_threshold": float(np.mean([r["nis"] > nis_threshold for r in upd])) if upd else None,
            "mean_q_scale": _nanmean([r["q_scale"] for r in ad]),
            "max_q_scale": float(np.nanmax([r["q_scale"] for r in ad])) if ad else None,
            "frac_q_scale_above_1_05": float(np.mean([r["q_scale"] > 1.05 for r in ad])),
        })
    return out


FRAME_KEYS = ("pred_iou", "center_err", "scale_err")


def aggregate(per_seq: list[dict], frame_sums: dict) -> dict:
    """Sequence-mean and frame-weighted aggregates."""
    if not per_seq:
        return {}
    agg = {"sequences": len(per_seq)}
    for k in ("pred_iou", "center_err", "scale_err", "recovery_center_err", "recovery_pred_iou",
              "kf_resets_per_1000_frames", "frac_kf_weighted", "mean_confidence", "mean_r_scale",
              "mean_nis", "frac_nis_above_threshold", "mean_q_scale", "frac_q_scale_above_1_05"):
        vals = [p[k] for p in per_seq if p.get(k) is not None]
        agg[f"{k}_seq_mean"] = float(np.mean(vals)) if vals else None
    for k in FRAME_KEYS + ("recovery_center_err",):
        s, n = frame_sums.get(k, (0.0, 0))
        agg[f"{k}_frame_mean"] = s / n if n else None
    agg["kf_resets_total"] = int(sum(p["kf_resets"] for p in per_seq))
    agg["frames_total"] = int(sum(p["frames"] for p in per_seq))
    agg["kf_resets_per_1000_frames"] = 1000.0 * agg["kf_resets_total"] / max(1, agg["frames_total"])
    agg["max_q_scale"] = max((p.get("max_q_scale") or 0.0) for p in per_seq) or None
    agg["adaptive_invalid_obs_total"] = int(sum(p.get("adaptive_invalid_obs", 0) for p in per_seq))
    return agg


def frame_sums_of(seq, rows: list[dict]) -> dict:
    valid = [r for r in rows if r["valid"]]
    out = {}
    for k in FRAME_KEYS:
        v = np.asarray([r[k] for r in valid], float)
        v = v[np.isfinite(v)]
        out[k] = (float(v.sum()), int(v.size))
    rec = []
    by_frame = {r["frame"]: r for r in rows}
    for f0 in reappearance_frames(seq.target_visible):
        for f in range(f0, min(f0 + RECOVERY_WINDOW, seq.num_frames)):
            r = by_frame.get(f)
            if r is not None and r["valid"]:
                rec.append(r["center_err"])
    out["recovery_center_err"] = (float(np.sum(rec)), len(rec))
    return out
