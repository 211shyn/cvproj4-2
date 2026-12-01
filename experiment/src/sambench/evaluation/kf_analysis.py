"""Post-hoc analysis of SAMURAI's Motion Modeling and Memory Selection.

Joins the ``--debug`` JSONL log with the ground truth.  This is the ONLY place where GT meets
SAMURAI's internals -- strictly after tracking has finished.

Definitions (all descriptive; none is an official metric):

* ``kf_branch == "kf_weighted"``: frames where SAMURAI actually used the Kalman prediction to
  re-rank the 3 mask candidates (after ``stable_frames_threshold`` stable frames).
* ``selection_changed``: argmax(weighted score) != argmax(predicted-IoU only), i.e. the Kalman
  term changed which mask was chosen relative to what plain SAM 2.1 logic would pick *given
  the same candidates in that frame*.
* ``helped`` / ``hurt``: GT-IoU of the chosen candidate minus GT-IoU of the plain-argmax candidate
  (> +0.02 / < -0.02).  Caveat: later frames depend on earlier choices, so this is a local,
  one-step view, not a causal estimate of the final AUC change.
* ``kf_pred_iou``: IoU between the Kalman-predicted box (before the update) and the GT.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from ..logging.debug_hooks import load_jsonl
from . import metrics as M

DELTA = 0.02


def _to_xywh(box_xyxy_1024, H, W):
    x1, y1, x2, y2 = box_xyxy_1024
    sx, sy = W / 1024.0, H / 1024.0
    return [x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy]


def _iou1(a_xywh, gt_xywh) -> float:
    a = np.asarray(a_xywh, float).reshape(1, 4)
    g = np.asarray(gt_xywh, float).reshape(1, 4)
    if a[0, 2] <= 0 or a[0, 3] <= 0:
        return 0.0
    return float(M.iou_overlap(a, g)[0])


def analyze_sequence(seq, debug_path: Path, window: int = 6) -> tuple[dict, list[dict]]:
    header, recs = load_jsonl(debug_path)
    H, W = seq.frame_size
    vis = seq.target_visible
    frames = []
    for r in recs:
        i = r["frame_idx"]
        if i >= seq.num_frames or r.get("is_init_cond_frame") or not r.get("multimask_output"):
            continue
        gt = seq.gt[i]
        valid = bool(vis[i]) and gt[2] > 0 and gt[3] > 0
        cand = [_to_xywh(b, H, W) for b in r["candidate_boxes_xyxy_1024"]]
        cand_iou = [_iou1(c, gt) if valid else float("nan") for c in cand]
        ious = r["ious"]
        plain = int(np.argmax(ious))
        sel = r["selected_idx"]
        kf = r.get("kf_predicted_xyxy_1024")
        kf_iou = _iou1(_to_xywh(kf, H, W), gt) if (valid and isinstance(kf, list)) else float("nan")
        mem = r.get("memory_frames", {}).get("mem", [])
        mem_frames = [f for _, f in mem]
        default_set = set(range(max(0, i - window), i))
        frames.append({
            "frame": i, "valid": valid, "branch": r.get("kf_branch"), "selected": sel, "plain_argmax": plain,
            "selection_changed": sel != plain,
            "gt_iou_selected": cand_iou[sel] if valid else float("nan"),
            "gt_iou_plain": cand_iou[plain] if valid else float("nan"),
            "gt_iou_best_candidate": float(np.nanmax(cand_iou)) if valid and not np.all(np.isnan(cand_iou)) else float("nan"),
            "kf_pred_iou": kf_iou, "object_score": r.get("object_score_logit"),
            "n_mem": len(mem_frames), "mem_skipped_recent": len(default_set - set(mem_frames)),
            "oldest_mem_age": (i - min(mem_frames)) if mem_frames else None,
        })

    kfw = [f for f in frames if f["branch"] == "kf_weighted"]
    kfv = [f for f in kfw if f["valid"]]
    changed = [f for f in kfv if f["selection_changed"]]
    d = np.array([f["gt_iou_selected"] - f["gt_iou_plain"] for f in changed]) if changed else np.zeros(0)
    summ = {
        "sequence": seq.name, "frames_logged": len(frames),
        "frames_kf_weighted": len(kfw), "frames_kf_weighted_valid": len(kfv),
        "selection_changed": len(changed), "helped": int((d > DELTA).sum()), "hurt": int((d < -DELTA).sum()),
        "neutral": int((np.abs(d) <= DELTA).sum()),
        "mean_gain_when_changed": float(d.mean()) if len(d) else None,
        "mean_kf_pred_iou": float(np.nanmean([f["kf_pred_iou"] for f in kfv])) if kfv else None,
        "frac_frames_memory_skipped_recent": float(np.mean([f["mem_skipped_recent"] > 0 for f in frames])) if frames else None,
        "mean_oldest_mem_age": float(np.mean([f["oldest_mem_age"] for f in frames if f["oldest_mem_age"] is not None])) if frames else None,
        "mean_oracle_regret": float(np.nanmean([f["gt_iou_best_candidate"] - f["gt_iou_selected"] for f in kfv])) if kfv else None,
    }
    return summ, frames


def write_frames_csv(frames: list[dict], path: Path):
    if not frames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(frames[0].keys()))
        w.writeheader()
        w.writerows(frames)


def aggregate(per_seq: list[dict]) -> dict:
    if not per_seq:
        return {}
    s = lambda k: int(sum(p[k] for p in per_seq))  # noqa: E731
    changed = s("selection_changed")
    gains = [p["mean_gain_when_changed"] * p["selection_changed"] for p in per_seq
             if p["mean_gain_when_changed"] is not None]
    kfp = [p["mean_kf_pred_iou"] for p in per_seq if p["mean_kf_pred_iou"] is not None]
    return {
        "sequences": len(per_seq), "frames_kf_weighted": s("frames_kf_weighted"),
        "selection_changed": changed, "helped": s("helped"), "hurt": s("hurt"), "neutral": s("neutral"),
        "mean_gain_when_changed": (sum(gains) / changed) if changed else None,
        "mean_kf_pred_iou_over_sequences": float(np.mean(kfp)) if kfp else None,
        "mean_frac_memory_skipped_recent": float(np.mean([p["frac_frames_memory_skipped_recent"] for p in per_seq
                                                         if p["frac_frames_memory_skipped_recent"] is not None])),
    }
