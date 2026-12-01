"""Evaluate saved predictions of one model tag and write metrics files.

Failed / missing sequences are **never silently dropped**: they are listed in
``summary_<tag>.json`` and two aggregates are produced --

* ``evaluated_only``     : mean over sequences that produced a prediction;
* ``failures_as_zero``   : failed sequences counted as all-miss (conservative bound),

so the reader can see how much a failure could matter.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ..dataset.lasot import DatasetError, load_sequence
from ..inference.runner import RunPaths, is_done, read_prediction
from ..repro import write_json
from . import metrics as M
from .occlusion import WINDOWS, absence_segments, reappearance_accuracy

CSV_COLUMNS = [
    "sequence", "category", "status", "n_frames", "n_valid", "n_absent_frames", "n_absence_segments",
    "n_reappearances", "auc", "precision", "norm_precision", "norm_precision_auc", "mean_iou_valid",
    *[f"reapp_w{k}_{m}" for k in WINDOWS for m in ("mean_iou", "success_50")],
    "fps", "mean_frame_ms", "first_frame_ms", "init_state_s", "propagate_s", "peak_mem_mb",
]


def _timing_row(meta: dict) -> dict:
    t = meta.get("times", {})
    return {"fps": t.get("fps"), "mean_frame_ms": t.get("mean_frame_ms"),
            "first_frame_ms": t.get("first_frame_ms"), "init_state_s": t.get("init_state_s"),
            "propagate_s": t.get("propagate_s"), "peak_mem_mb": meta.get("peak_mem_allocated_mb")}


def evaluate_sequence(seq, pred: np.ndarray, exclude_invalid_frames=False) -> tuple[dict, M.SequenceCurves, M.SequenceErrors]:
    err = M.sequence_errors(pred, seq.gt, seq.target_visible)
    cur = M.sequence_curves(err, exclude_invalid_frames)
    absent = ~seq.target_visible
    reapp = reappearance_accuracy(err.iou, seq.target_visible)
    row = {
        "sequence": seq.name, "category": seq.category, "status": "ok", "n_frames": cur.n_frames,
        "n_valid": cur.n_valid, "n_absent_frames": int(absent.sum()),
        "n_absence_segments": len(absence_segments(seq.target_visible)),
        "n_reappearances": reapp["n_events"], "auc": M.sequence_auc(cur),
        "precision": float(cur.precision[M.PRECISION_INDEX] * 100),
        "norm_precision": float(cur.norm_precision[M.PRECISION_INDEX] * 100),
        "norm_precision_auc": float(cur.norm_precision.mean() * 100),
        "mean_iou_valid": cur.mean_iou_valid,
    }
    for k in WINDOWS:
        w = reapp.get(f"w{k}")
        row[f"reapp_w{k}_mean_iou"] = None if w is None else w["mean_iou"]
        row[f"reapp_w{k}_success_50"] = None if w is None else w["success_50"]
    return row, cur, err


def evaluate_tag(run_root: Path, tag: str, dataset_root: Path, names: list[str],
                 exclude_invalid_frames: bool = False, log=print) -> dict:
    paths = RunPaths(Path(run_root), tag)
    rows, curves, failed, timing_frames, timing_s, peaks = [], [], [], 0, 0.0, []
    mean_fps_each = []
    fail_reasons = {}
    flog = paths.logs / f"failures_{tag}.jsonl"
    if flog.is_file():
        for line in flog.read_text().splitlines():
            d = json.loads(line)
            fail_reasons[d["sequence"]] = f"{d['error_type']}: {d['error']}"

    for name in names:
        try:
            seq = load_sequence(dataset_root, name)
        except DatasetError as e:
            failed.append({"sequence": name, "reason": f"dataset: {e}"})
            rows.append({"sequence": name, "status": "dataset_error"})
            continue
        if not is_done(paths, name):
            failed.append({"sequence": name, "reason": fail_reasons.get(name, "no prediction produced")})
            rows.append({"sequence": name, "category": seq.category, "status": "failed"})
            continue
        meta = json.loads(paths.meta_file(name).read_text())
        try:
            pred = read_prediction(paths.pred_file(name))
            row, cur, _ = evaluate_sequence(seq, pred, exclude_invalid_frames)
        except (M.EvaluationError, ValueError) as e:
            failed.append({"sequence": name, "reason": f"evaluation: {e}"})
            rows.append({"sequence": name, "category": seq.category, "status": "eval_error"})
            continue
        row.update(_timing_row(meta))
        rows.append(row)
        curves.append(cur)
        fm = meta["times"].get("frame_ms") or []
        if len(fm) > 1:                       # steady-state: drop the first frame
            timing_frames += len(fm) - 1
            timing_s += sum(fm[1:]) / 1e3
        if meta.get("peak_mem_allocated_mb"):
            peaks.append(meta["peak_mem_allocated_mb"])
        if meta["times"].get("fps"):
            mean_fps_each.append(meta["times"]["fps"])

    summary: dict = {
        "tag": tag, "requested_sequences": len(names), "evaluated_sequences": len(curves),
        "failed_sequences": failed, "exclude_invalid_frames": exclude_invalid_frames,
        "protocol": "LaSOT OPE, pytracking-style (see sambench/evaluation/metrics.py)",
    }
    if curves:
        summary["evaluated_only"] = M.aggregate(curves)
        z = curves + [M.zero_curves()] * len(failed)
        summary["failures_as_zero"] = {k: v for k, v in M.aggregate(z).items()
                                       if k in ("n_sequences", "success_auc", "precision",
                                                "norm_precision", "norm_precision_auc")}
    summary["speed"] = {
        "fps_frame_weighted": timing_frames / timing_s if timing_s > 0 else None,
        "fps_mean_of_sequences": float(np.mean(mean_fps_each)) if mean_fps_each else None,
        "mean_frame_ms": 1e3 * timing_s / timing_frames if timing_frames else None,
        "peak_vram_mb_max": max(peaks) if peaks else None,
        "note": "FPS = steady-state propagate_in_video, CUDA-synchronised, first frame of each video "
                "excluded; frame loading, model build and mask->box time are NOT included.",
    }

    paths.metrics.mkdir(parents=True, exist_ok=True)
    with open(paths.metrics / f"per_sequence_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    write_json(paths.metrics / f"summary_{tag}.json", summary)
    log(f"[{tag}] evaluated {len(curves)}/{len(names)} sequences"
        + (f", {len(failed)} FAILED" if failed else ""))
    return summary


def read_per_sequence(path: Path) -> dict[str, dict]:
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out[r["sequence"]] = r
    return out


def f2(x, nd=2):
    try:
        return "N/A" if x in (None, "") else f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "N/A"
