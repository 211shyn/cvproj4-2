"""Markdown report generator.  Numbers come only from files produced by the pipeline;
anything not measured is printed as ``N/A``."""
from __future__ import annotations

import json
from pathlib import Path

from ..visualization.plots import label_for
from .evaluate import f2


def _row(label, dataset_label, s):
    ev = s.get("evaluated_only") or {}
    sp = s.get("speed") or {}
    return (f"| {label} | {dataset_label} | {f2(ev.get('success_auc'))} | {f2(ev.get('precision'))} | "
            f"{f2(ev.get('norm_precision'))} | {f2(sp.get('fps_frame_weighted'), 1)} | "
            f"{f2(sp.get('peak_vram_mb_max'), 0) if sp.get('peak_vram_mb_max') else 'N/A'} MB |"
            ).replace("N/A MB", "N/A")


def build_report(run_root: Path, summaries: dict[str, dict], comparison: dict | None, kf: dict | None,
                 run_info: dict, dataset_label: str, scope_note: str, paper_ref: dict | None = None) -> str:
    L: list[str] = []
    L.append(f"# SAM 2.1 vs SAMURAI -- run `{run_info.get('run_id')}`\n")
    L.append(f"**Scope:** {scope_note}\n")
    L.append("> Numbers below are measured by this pipeline on the sequences listed in "
             "`metrics/`. They are **not** full-benchmark results unless the scope line says so.\n")
    L.append("## Results\n")
    L.append("| Model | Dataset | Success AUC | Precision | Norm. Precision | FPS | Peak VRAM |")
    L.append("|---|---|---|---|---|---|---|")
    for tag, s in summaries.items():
        L.append(_row(label_for(tag), dataset_label, s))
    L.append("")
    L.append("Precision = center error <= 20 px; Norm. Precision = normalized center error <= 0.20 "
             "(pytracking convention; the area-under-curve variant is in the JSON as "
             "`norm_precision_auc`). FPS: steady-state `propagate_in_video`, CUDA-synchronised, first frame "
             "of every video excluded, no frame loading / mask->box / visualisation time. Peak VRAM: "
             "max over sequences of `torch.cuda.max_memory_allocated` (includes weights).\n")

    for tag, s in summaries.items():
        n_f = len(s.get("failed_sequences", []))
        L.append(f"- `{tag}`: evaluated {s.get('evaluated_sequences')}/{s.get('requested_sequences')} "
                 f"sequences, **{n_f} failed**.")
        fz = s.get("failures_as_zero")
        if n_f and fz:
            L.append(f"  - failures counted as all-miss: AUC {f2(fz.get('success_auc'))}, "
                     f"P {f2(fz.get('precision'))}, Pnorm {f2(fz.get('norm_precision'))}")
        for fl in s.get("failed_sequences", [])[:20]:
            L.append(f"  - FAILED `{fl['sequence']}`: {fl['reason']}")
    L.append("")

    if paper_ref:
        L.append("## Paper numbers (for context only)\n")
        L.append("Values copied from the papers by the user; split/protocol may differ from this run, so "
                 "differences are **not** a like-for-like comparison unless stated.\n")
        L.append("```json\n" + json.dumps(paper_ref, indent=2, ensure_ascii=False) + "\n```\n")
    else:
        L.append("## Paper numbers\n\nN/A -- not filled in (`--paper-reference` not given). "
                 "Reproduction against the paper has therefore **not** been assessed.\n")

    if comparison and comparison.get("n_common_sequences"):
        c = comparison
        L.append(f"## {label_for(c['new'])} vs {label_for(c['base'])} (per-sequence)\n")
        L.append(f"Common sequences: {c['n_common_sequences']}. Mean AUC difference "
                 f"{f2(c['mean_auc_diff'])} (median {f2(c['median_auc_diff'])}) points; "
                 f"better on {c['better']}, worse on {c['worse']}, equal on {c['equal']}.\n")
        if c["n_common_sequences"] < 30:
            L.append("> With fewer than ~30 sequences these differences are anecdotal, not statistically "
                     "established.\n")

        def table(rows, title):
            L.append(f"**{title}**\n")
            if not rows:
                L.append("_none_\n")
                return
            L.append("| sequence | absent frames | re-appearances | AUC base | AUC new | diff |")
            L.append("|---|---|---|---|---|---|")
            for r in rows:
                L.append(f"| {r['sequence']} | {r['n_absent_frames']} | {r['n_reappearances']} | "
                         f"{f2(r['auc_' + c['base']])} | {f2(r['auc_' + c['new']])} | {f2(r['auc_diff'])} |")
            L.append("")

        table(c["top_improved"], "Largest improvements")
        table(c["top_degraded"], "Largest degradations (reported on purpose, not only the wins)")
        L.append("**Subgroups by annotation-derived absence** (`full_occlusion` / `out_of_view`):\n")
        L.append("| group | n | mean AUC diff | better | worse |")
        L.append("|---|---|---|---|---|")
        for k, name in (("with_absence", "target absent at some point"),
                        ("without_absence", "target always visible"),
                        ("with_reappearance", "has re-appearance event")):
            g = c.get(k)
            L.append(f"| {name} | {g['n']} | {f2(g['mean_auc_diff'])} | {g['better']} | {g['worse']} |"
                     if g else f"| {name} | 0 | N/A | N/A | N/A |")
        L.append("\nPartial occlusion, fast motion and camera motion are **not** derivable from the "
                 "annotation files and are not auto-classified; supply LaSOT's attribute labels "
                 "to analyse them.\n")

    if kf and kf.get("sequences"):
        L.append("## Motion modeling / memory selection (from `--debug` logs)\n")
        L.append(f"Over {kf['sequences']} sequences, {kf['frames_kf_weighted']} frames used the Kalman-weighted "
                 f"selection. The Kalman term changed the chosen mask in {kf['selection_changed']} frames; "
                 f"locally this helped in {kf['helped']}, hurt in {kf['hurt']}, was neutral in {kf['neutral']} "
                 f"(mean GT-IoU gain when changed: {f2(kf['mean_gain_when_changed'], 3)}).\n")
        L.append(f"Mean IoU of the Kalman-predicted box vs GT: {f2(kf['mean_kf_pred_iou_over_sequences'], 3)}. "
                 f"Fraction of frames where the memory bank skipped >=1 of the 6 most recent frames: "
                 f"{f2(kf['mean_frac_memory_skipped_recent'], 3)}.\n")
        L.append("These are one-step, descriptive statistics; they do not establish that the Kalman filter "
                 "or the memory policy *caused* a change in final AUC.\n")

    L.append("## Reproducibility\n")
    g = run_info.get("git", {})
    L.append(f"- git commit: `{g.get('commit')}` (dirty: {g.get('dirty')})")
    L.append(f"- command: `{run_info.get('command')}`")
    for tag, c in (run_info.get("checkpoints") or {}).items():
        L.append(f"- checkpoint `{tag}`: `{c.get('path')}` sha256 `{c.get('sha256')}`")
    gp = (run_info.get("gpu") or {}).get("logical_device_0") or {}
    L.append(f"- GPU: {gp.get('name')} ({gp.get('total_memory_mb')} MB), torch "
             f"{(run_info.get('packages') or {}).get('torch')}, CUDA {(run_info.get('gpu') or {}).get('torch_cuda_version')}")
    L.append("- precision: CUDA autocast float16, `torch.inference_mode()`; no training / fine-tuning.")
    L.append("- SAM 2.1 baseline = same code + `samurai_mode=false` + `min_obj_score_logits=0.0` "
             "(see docs/CODE_ANALYSIS.md; verified bit-identical to upstream facebookresearch/sam2 @ c2ec8e1 "
             "on two clips; evidence: `experiment/docs/baseline_equivalence_sample_clip_boy-1.json`).")
    L.append("")
    return "\n".join(L)
