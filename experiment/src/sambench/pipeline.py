"""Glue: evaluate -> compare -> plots/overlays -> KF analysis -> report."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .dataset.lasot import load_sequence, read_split
from .evaluation import kf_analysis
from .evaluation.compare import compare_tags
from .evaluation.evaluate import evaluate_sequence, evaluate_tag
from .evaluation.reporting import build_report
from .inference.runner import RunPaths, is_done, read_prediction
from .logging.debug_hooks import load_jsonl
from .repro import write_json
from .visualization import overlay, plots


def scope_note(dataset_root: Path, names: list[str], split_file="testing_set.txt") -> str:
    try:
        full = read_split(dataset_root, split_file)
    except Exception:
        full = []
    if full and sorted(names) == sorted(full):
        return (f"all {len(full)} sequences listed in `{split_file}`"
                + ("" if len(full) == 280 else f" (NOTE: the official LaSOT test set has 280 sequences, "
                                               f"this list has {len(full)})"))
    return (f"**SUBSET** -- {len(names)} sequence(s)" + (f" of the {len(full)} in `{split_file}`" if full else "")
            + "; this is NOT the full LaSOT benchmark")


def _debug_by_frame(run_root: Path, tag: str, name: str) -> dict[int, dict]:
    p = RunPaths(run_root, tag).debug_file(name)
    if not p.is_file():
        return {}
    _, recs = load_jsonl(p)
    return {r["frame_idx"]: r for r in recs}


def analyze_run(run_root: Path, dataset_root: Path, names: list[str], tags: list[str], *,
                max_videos: int = 6, make_videos: bool = True, paper_reference: dict | None = None,
                run_info: dict | None = None, dataset_label: str = "LaSOT", log=print) -> dict:
    run_root = Path(run_root)
    summaries = {t: evaluate_tag(run_root, t, dataset_root, names, log=log) for t in tags}
    context = (f"{dataset_label}, {len(names)} sequences, " + ", ".join(plots.label_for(t) for t in tags)
               + "; same checkpoint, FP16, first-frame box only")
    vis = run_root / "visualizations"
    plots.plot_curves(summaries, vis / "plots", context)
    plots.plot_speed_memory(summaries, vis / "plots" / "speed_memory.png", context)

    comparison = kf_summary = None
    if len(tags) >= 2:
        base, new = tags[0], tags[1]
        comparison = compare_tags(run_root, base, new)
        if comparison.get("csv"):
            plots.plot_auc_diff(run_root / comparison["csv"], base, new,
                                vis / "plots" / "auc_difference_per_sequence.png", context)
            rows = [dict(r) for r in comparison["top_improved"] + comparison["top_degraded"]]
            chosen = list(dict.fromkeys(r["sequence"] for r in rows))[:max_videos] or names[:max_videos]
            _render_selected(run_root, dataset_root, chosen, tags, base, new, make_videos, log)
        kf_per_seq = []
        for name in names:
            dbg = RunPaths(run_root, new).debug_file(name)
            if not dbg.is_file():
                continue
            try:
                seq = load_sequence(dataset_root, name)
            except Exception:
                continue
            s, frames = kf_analysis.analyze_sequence(seq, dbg)
            kf_per_seq.append(s)
            kf_analysis.write_frames_csv(frames, run_root / "metrics" / "kf_frames" / f"{name}.csv")
        if kf_per_seq:
            kf_summary = kf_analysis.aggregate(kf_per_seq)
            write_json(run_root / "metrics" / f"kf_summary_{new}.json",
                       {"aggregate": kf_summary, "per_sequence": kf_per_seq})

    report = build_report(run_root, summaries, comparison, kf_summary, run_info or {"run_id": run_root.name},
                          dataset_label, scope_note(dataset_root, names), paper_reference)
    rp = run_root / "reports" / "report.md"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(report)
    write_json(run_root / "metrics" / "all_results.json", {"summaries": summaries, "comparison": comparison,
                                                           "kf": kf_summary})
    log(f"report written: {rp}")
    return {"summaries": summaries, "comparison": comparison, "kf": kf_summary, "report": str(rp)}


def _render_selected(run_root, dataset_root, chosen, tags, base, new, make_videos, log):
    vis = run_root / "visualizations"
    for name in chosen:
        try:
            seq = load_sequence(dataset_root, name)
            preds, ious, valid = {}, {}, None
            for t in tags:
                if not is_done(RunPaths(run_root, t), name):
                    continue
                pred = read_prediction(RunPaths(run_root, t).pred_file(name))
                _, _, err = evaluate_sequence(seq, pred)
                preds[t], ious[t], valid = err.pred, err.iou, err.valid
            if base not in preds or new not in preds:
                continue
            if make_videos:
                overlay.render_comparison_video(seq, preds, vis / "comparison_videos" / f"{name}.mp4", stride=1)
            overlay.render_comparison_images(seq, preds, vis / "comparison_images" / name)
            dbg = _debug_by_frame(run_root, new, name)
            for i in overlay.pick_failure_frames(ious[base], ious[new], valid):
                better = "new_better" if ious[new][i] > ious[base][i] else "base_better"
                overlay.render_failure_frame(seq, i, preds, ious, dbg.get(i),
                                             vis / "failure_cases" / f"{name}_f{i + 1:05d}_{better}.jpg")
        except Exception as e:                               # visualisation must not break the run
            log(f"[viz] skipped {name}: {type(e).__name__}: {e}")
