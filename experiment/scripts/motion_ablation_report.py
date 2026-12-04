#!/usr/bin/env python
"""Aggregate the motion-model ablation (E0-E4), make figures, write report.md (CPU only).

    python scripts/motion_ablation_report.py --run-dir results/motion_ablation/<run_id> \
        --data-root /4T_2/GB_datasets/LaSOT --reference-run results/full_tiny --size tiny \
        [--fps-run results/motion_ablation/<fps_run_id>]

* E0 ``sam2_<size>`` and E1 ``samurai_<size>`` are taken from ``--reference-run`` (symlinked into the run
  dir, never copied/modified) when the run dir has no own copy; see the equivalence check in the report.
* Everything is restricted to the sequences finished by **all** models, so no model is compared on a
  different sequence set.
* Paired statistics: per-sequence AUC difference vs E1, Wilcoxon signed-rank test and a 10,000-draw
  sequence bootstrap 95% CI (seed 0).  They describe sampling noise over these sequences only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from sambench.dataset.lasot import load_sequence, read_split  # noqa: E402
from sambench.evaluation import metrics as M  # noqa: E402
from sambench.evaluation import motion_analysis as MA  # noqa: E402
from sambench.evaluation.evaluate import evaluate_sequence  # noqa: E402
from sambench.inference.runner import RunPaths, is_done, read_prediction  # noqa: E402

EXPS = [  # id, model preset, short label
    ("E0", "sam2", "SAM 2.1"),
    ("E1", "samurai", "SAMURAI (CV-KF)"),
    ("E2", "samurai-ca", "CA-SAMURAI"),
    ("E3", "samurai-adaptive-cv", "Adaptive-SAMURAI"),
    ("E4", "samurai-adaptive-ca", "Adaptive CA-SAMURAI"),
]
MODE_DIR = {"sam2": "sam2", "samurai": "cv", "samurai-ca": "ca", "samurai-adaptive-cv": "adaptive_cv",
            "samurai-adaptive-ca": "adaptive_ca"}
ATT = ["IV", "POC", "DEF", "MB", "CM", "ROT", "BC", "VC", "SV", "FOC", "FM", "OV", "LR", "ARC"]
FOCUS_ATT = ["FM", "CM", "FOC", "POC", "DEF", "SV"]
COLORS = {"E0": "#1f5fbf", "E1": "#d1342f", "E2": "#2a9d8f", "E3": "#e9a03b", "E4": "#6a4c93"}


# ----------------------------------------------------------------------------- data
def link_reference(run_dir: Path, ref: Path, tag: str) -> str | None:
    """Symlink predictions/debug of ``tag`` from the reference run; returns the source or None."""
    src = ref / "predictions" / tag
    if not src.is_dir():
        return None
    for sub in ("predictions", "debug"):
        s, d = ref / sub / tag, run_dir / sub / tag
        if s.is_dir() and not d.exists():
            d.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(os.path.relpath(s, d.parent), d)
    return str(src)


def load_attributes(att_dir: Path, names) -> dict[str, dict[str, int]]:
    out = {}
    for n in names:
        p = att_dir / f"{n}.txt"
        if p.is_file():
            vals = [int(float(v)) for v in p.read_text().strip().split(",")]
            out[n] = dict(zip(ATT, vals))
    return out


def _eval_one(args):
    data_root, run_dir, tag, name, want_motion = args
    seq = load_sequence(data_root, name)
    paths = RunPaths(Path(run_dir), tag)
    pred = read_prediction(paths.pred_file(name))
    row, cur, _ = evaluate_sequence(seq, pred)
    meta = json.loads(paths.meta_file(name).read_text())
    fm = meta["times"].get("frame_ms") or []
    timing = (sum(fm[1:]) / 1e3, len(fm) - 1) if len(fm) > 1 else (0.0, 0)
    motion = None
    dbg = paths.debug_file(name)
    if want_motion and dbg.is_file():
        rows = MA.frame_rows(seq, dbg)
        motion = (MA.summarize_sequence(seq, rows), MA.frame_sums_of(seq, rows))
    return tag, name, row, cur, timing, motion


def evaluate_all(run_dir, data_root, tags, names, workers):
    jobs = [(str(data_root), str(run_dir), t, n, not t.startswith("sam2_")) for t in tags for n in names]
    res = {t: {"rows": {}, "curves": {}, "timing": [0.0, 0], "motion": {}, "frame_sums": {}} for t in tags}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for tag, name, row, cur, timing, motion in ex.map(_eval_one, jobs, chunksize=4):
            r = res[tag]
            r["rows"][name], r["curves"][name] = row, cur
            r["timing"][0] += timing[0]
            r["timing"][1] += timing[1]
            if motion:
                r["motion"][name] = motion[0]
                for k, (s, n) in motion[1].items():
                    a = r["frame_sums"].setdefault(k, [0.0, 0])
                    a[0] += s
                    a[1] += n
    return res


def paired_stats(a: np.ndarray, b: np.ndarray, seed=0):
    """b - a per sequence."""
    from scipy.stats import wilcoxon
    d = b - a
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    try:
        p = float(wilcoxon(d, zero_method="wilcox").pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = 1.0
    return {"mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "wilcoxon_p": p, "n_better": int((d > 0.5).sum()), "n_worse": int((d < -0.5).sum()),
            "n_tied": int((np.abs(d) <= 0.5).sum())}


# ----------------------------------------------------------------------------- figures
def figures(out: Path, table, att_table, motion, fps, traces, bbox_case, context):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ids = [r["exp"] for r in table]
    labels = [f'{r["exp"]}\n{r["label"]}' for r in table]
    cols = [COLORS[i] for i in ids]

    def bar(vals, ylabel, title, fname, fmt="{:.2f}", ylim=None):
        fig, ax = plt.subplots(figsize=(8, 4.2))
        v = [np.nan if x is None else x for x in vals]
        b = ax.bar(range(len(v)), v, color=cols)
        for rect, x in zip(b, v):
            if np.isfinite(x):
                ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height(), fmt.format(x),
                        ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(v)), labels, fontsize=8)
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10)
        fig.text(0.01, 0.01, context, fontsize=6.5, color="#555")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(fig_dir / fname, dpi=130)
        plt.close(fig)

    auc = [r["success_auc"] for r in table]
    lo = min(auc) - 3
    bar(auc, "Success AUC [%]", "1. Tracking Success AUC by model", "01_auc.png", ylim=(lo, max(auc) + 2))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.38
    p = [r["precision"] for r in table]
    npr = [r["norm_precision"] for r in table]
    ax.bar(np.arange(len(p)) - w / 2, p, w, color=cols, label="Precision (20 px)")
    ax.bar(np.arange(len(p)) + w / 2, npr, w, color=cols, alpha=0.55, hatch="//", label="Norm. precision")
    ax.set_xticks(range(len(p)), labels, fontsize=8)
    ax.set_ylim(min(p + npr) - 3, max(p + npr) + 2)
    ax.legend(fontsize=8)
    ax.set_title("2. Precision / normalized precision by model", fontsize=10)
    fig.text(0.01, 0.01, context, fontsize=6.5, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(fig_dir / "02_precision.png", dpi=130)
    plt.close(fig)

    def att_bar(atts, fname, title):
        fig, ax = plt.subplots(figsize=(9, 4.2))
        w = 0.8 / len(ids)
        allv = []
        for k, e in enumerate(ids):
            v = [att_table.get(a, {}).get(e, {}).get("success_auc", np.nan) for a in atts]
            allv += v
            ax.bar(np.arange(len(atts)) + (k - len(ids) / 2 + 0.5) * w, v, w, color=COLORS[e], label=e)
        n = [att_table.get(a, {}).get("n", 0) for a in atts]
        ax.set_xticks(range(len(atts)), [f"{a}\n(n={c})" for a, c in zip(atts, n)])
        fin = [x for x in allv if np.isfinite(x)]
        if fin:
            ax.set_ylim(min(fin) - 3, max(fin) + 2)
        ax.set_ylabel("Success AUC [%]")
        ax.legend(fontsize=8, ncol=5)
        ax.set_title(title, fontsize=10)
        fig.text(0.01, 0.01, context + "; official LaSOT attribute labels", fontsize=6.5, color="#555")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(fig_dir / fname, dpi=130)
        plt.close(fig)

    if att_table:
        att_bar(["FM", "CM", "SV", "DEF"], "03_fast_motion.png", "3. Motion-related attributes (FM, CM, SV, DEF)")
        att_bar(["FOC", "POC", "OV"], "04_occlusion.png", "4. Occlusion attributes (FOC, POC, OV)")

    # 5. motion prediction error
    mids = [e for e in ids if e in motion and motion[e]]
    if mids:
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
        for ax, (k, t) in zip(axes, [("center_err_frame_mean", "centre error [px] (frame mean)"),
                                     ("pred_iou_frame_mean", "one-step box IoU (frame mean)"),
                                     ("scale_err_frame_mean", "|log scale ratio| (frame mean)"),
                                     ("kf_resets_per_1000_frames", "KF resets / 1000 frames")]):
            v = [motion[e].get(k) or np.nan for e in mids]
            ax.bar(range(len(v)), v, color=[COLORS[e] for e in mids])
            ax.set_xticks(range(len(v)), mids)
            ax.set_title(t, fontsize=9)
            for i, x in enumerate(v):
                ax.text(i, x, f"{x:.3g}", ha="center", va="bottom", fontsize=7)
        fig.suptitle("5. Motion prediction error (KF prediction before update vs GT)", fontsize=10)
        fig.text(0.01, 0.01, context, fontsize=6.5, color="#555")
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        fig.savefig(fig_dir / "05_motion_prediction_error.png", dpi=130)
        plt.close(fig)

    # 6. bbox prediction visualisation (centre trajectory of GT vs KF predictions)
    if bbox_case:
        name, gt, series = bbox_case
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        f = np.arange(len(gt))
        axes[0].plot(f, gt[:, 0] + gt[:, 2] / 2, color="green", lw=1.2, label="GT")
        axes[1].plot(f, gt[:, 1] + gt[:, 3] / 2, color="green", lw=1.2)
        for e, (fr, cx, cy) in series.items():
            axes[0].plot(fr, cx, ".", ms=2, color=COLORS[e], label=f"{e} KF prediction")
            axes[1].plot(fr, cy, ".", ms=2, color=COLORS[e])
        axes[0].set_ylabel("centre x [px]")
        axes[1].set_ylabel("centre y [px]")
        axes[1].set_xlabel("frame")
        axes[0].legend(fontsize=7, ncol=5)
        fig.suptitle(f"6. One-step KF box-centre prediction vs GT: {name}", fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / "06_bbox_prediction.png", dpi=130)
        plt.close(fig)

    # 7-9. adaptive traces
    if traces:
        name, tr = traces
        for fname, keys, title in [
                ("07_adaptive_q_scale.png", ["q_scale"], "7. Adaptive process-noise scale q_scale"),
                ("08_adaptive_r_scale.png", ["r_scale"], "8. Adaptive measurement-noise scale r_scale"),
                ("09_confidence_nis.png", ["confidence", "nis"], "9. Observation confidence and NIS")]:
            fig, axes = plt.subplots(len(keys), 1, figsize=(10, 2.8 * len(keys)), sharex=True, squeeze=False)
            for ax, k in zip(axes[:, 0], keys):
                for e, rows in tr.items():
                    fr = [r["frame"] for r in rows if np.isfinite(r.get(k, np.nan))]
                    v = [r[k] for r in rows if np.isfinite(r.get(k, np.nan))]
                    ax.plot(fr, v, lw=0.8, color=COLORS[e], label=e)
                if k == "nis":
                    ax.axhline(9.4877, color="grey", ls=":", lw=0.8)
                    ax.set_yscale("symlog")
                ax.set_ylabel(k)
                ax.legend(fontsize=7)
            axes[-1, 0].set_xlabel("frame")
            fig.suptitle(f"{title}: {name}", fontsize=10)
            fig.tight_layout()
            fig.savefig(fig_dir / fname, dpi=130)
            plt.close(fig)

    # 10. FPS
    fv = [fps.get(e) for e in ids]
    bar(fv, "FPS", "10. Steady-state FPS" + (" (dedicated sequential timing run)" if fps.get("_source") else ""),
        "10_fps.png", fmt="{:.1f}")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-root", default=os.environ.get("LASOT_ROOT", "/4T_2/GB_datasets/LaSOT"))
    ap.add_argument("--reference-run", default=str(HERE.parent / "results" / "full_tiny"))
    ap.add_argument("--size", default="tiny")
    ap.add_argument("--att-dir", default="/4T_2/GB_datasets/LaSOT_Evaluation_Toolkit/annos/att")
    ap.add_argument("--fps-run", default=None, help="run dir of a dedicated sequential timing run")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--trace-sequence", default=None)
    a = ap.parse_args()

    run_dir = Path(a.run_dir).resolve()
    ref = Path(a.reference_run).resolve()
    tags = {e: f"{m}_{a.size}" for e, m, _ in EXPS}
    reused = {}
    for e in ("E0", "E1"):
        if not (run_dir / "predictions" / tags[e]).exists():
            src = link_reference(run_dir, ref, tags[e])
            if src:
                reused[e] = src
    present = {e: t for e, t in tags.items() if (run_dir / "predictions" / t).is_dir()}
    split = read_split(a.data_root)
    names = [n for n in split if all(is_done(RunPaths(run_dir, t), n) for t in present.values())]
    if not names:
        sys.exit("no sequence is finished by all models")
    print(f"models: {present}\ncommon finished sequences: {len(names)}/{len(split)}")

    res = evaluate_all(run_dir, a.data_root, list(present.values()), names, a.workers)
    atts = load_attributes(Path(a.att_dir), names)

    table, per_seq_auc, motion = [], {}, {}
    for e, m, label in EXPS:
        if e not in present:
            continue
        r = res[present[e]]
        curves = [r["curves"][n] for n in names]
        agg = M.aggregate(curves)
        s, nf = r["timing"]
        per_seq_auc[e] = np.array([r["rows"][n]["auc"] for n in names])
        motion[e] = MA.aggregate([r["motion"][n] for n in names if n in r["motion"]],
                                 {k: tuple(v) for k, v in r["frame_sums"].items()}) if r["motion"] else {}
        reapp = [r["rows"][n].get("reapp_w10_mean_iou") for n in names]
        reapp = [x for x in reapp if x is not None]
        table.append({"exp": e, "model": m, "label": label, "tag": present[e],
                      "motion_model": {"sam2": "-", "samurai": "cv"}.get(m, MODE_DIR[m]),
                      "n_sequences": len(names), "success_auc": agg["success_auc"],
                      "precision": agg["precision"], "norm_precision": agg["norm_precision"],
                      "fps_concurrent_run": nf / s if s else None,
                      "reappearance_w10_mean_iou": float(np.mean(reapp)) if reapp else None,
                      **{f"motion_{k}": v for k, v in motion[e].items() if not isinstance(v, (list, dict))}})

    # FPS: prefer a dedicated sequential timing run
    fps = {}
    if a.fps_run:
        fr = Path(a.fps_run)
        for e, t in tags.items():
            pdir = fr / "predictions" / t
            if pdir.is_dir():
                s = n = 0
                for mf in pdir.glob("*.meta.json"):
                    fm = json.loads(mf.read_text())["times"].get("frame_ms") or []
                    s += sum(fm[1:]) / 1e3
                    n += max(0, len(fm) - 1)
                fps[e] = n / s if s else None
        fps["_source"] = str(fr)
    for row in table:
        row["fps"] = fps.get(row["exp"], row["fps_concurrent_run"])

    stats = {}
    if "E1" in per_seq_auc:
        for e in per_seq_auc:
            if e != "E1":
                stats[e] = paired_stats(per_seq_auc["E1"], per_seq_auc[e])
                for row in table:
                    if row["exp"] == e:
                        row["delta_auc_vs_E1"] = row["success_auc"] - next(t["success_auc"] for t in table if t["exp"] == "E1")
                        row["wilcoxon_p_vs_E1"] = stats[e]["wilcoxon_p"]

    # attribute-wise
    att_table = {}
    for att in ATT:
        subset = [n for n in names if atts.get(n, {}).get(att) == 1]
        if not subset:
            continue
        att_table[att] = {"n": len(subset)}
        for row in table:
            rr = res[row["tag"]]
            ag = M.aggregate([rr["curves"][n] for n in subset])
            att_table[att][row["exp"]] = {"success_auc": ag["success_auc"], "precision": ag["precision"],
                                          "norm_precision": ag["norm_precision"]}
            if row["exp"] != "E1" and "E1" in per_seq_auc:
                idx = [names.index(n) for n in subset]
                att_table[att][row["exp"]]["paired"] = paired_stats(per_seq_auc["E1"][idx], per_seq_auc[row["exp"]][idx])

    # traces for figures 7-9 and bbox visualisation
    traces = bbox_case = None
    adaptive = [e for e in ("E3", "E4") if e in present]
    if adaptive:
        cand = a.trace_sequence
        if cand is None:
            fm = [n for n in names if atts.get(n, {}).get("FM") == 1] or names
            # sequence with the largest |AUC change| of the first adaptive model
            e = adaptive[0]
            d = per_seq_auc[e] - per_seq_auc.get("E1", per_seq_auc[e])
            cand = max(fm, key=lambda n: abs(d[names.index(n)]))
        seq = load_sequence(a.data_root, cand)
        tr = {}
        for e in adaptive:
            dbg = RunPaths(run_dir, tags[e]).debug_file(cand)
            if dbg.is_file():
                tr[e] = [r for r in MA.frame_rows(seq, dbg) if "confidence" in r]
        traces = (cand, tr) if tr else None
        series = {}
        H, W = seq.frame_size
        for e in ("E1", "E2", "E3", "E4"):
            if e not in present:
                continue
            dbg = RunPaths(run_dir, tags[e]).debug_file(cand)
            if not dbg.is_file():
                continue
            from sambench.logging.debug_hooks import load_jsonl
            _, recs = load_jsonl(dbg)
            fr, cx, cy = [], [], []
            for r in recs:
                kf = r.get("kf_predicted_xyxy_1024")
                if isinstance(kf, list):
                    b = MA._xywh(kf, H, W)
                    fr.append(r["frame_idx"])
                    cx.append(b[0] + b[2] / 2)
                    cy.append(b[1] + b[3] / 2)
            series[e] = (fr, cx, cy)
        gt = np.asarray(seq.gt, float).copy()
        gt[~seq.target_visible] = np.nan
        bbox_case = (cand, gt, series)

    context = (f"LaSOT test, {len(names)} sequences, SAM 2.1 Hiera-{a.size}, same checkpoint/prompt/protocol; "
               f"run {run_dir.name}")
    figures(run_dir, table, att_table, motion, fps if fps else {r["exp"]: r["fps"] for r in table},
            traces, bbox_case, context)

    # files
    cols = ["exp", "label", "motion_model", "n_sequences", "success_auc", "precision", "norm_precision",
            "delta_auc_vs_E1", "wilcoxon_p_vs_E1", "fps", "fps_concurrent_run", "reappearance_w10_mean_iou",
            "motion_center_err_frame_mean", "motion_pred_iou_frame_mean", "motion_scale_err_frame_mean",
            "motion_recovery_center_err_frame_mean", "motion_kf_resets_per_1000_frames",
            "motion_mean_confidence_seq_mean", "motion_mean_r_scale_seq_mean", "motion_mean_q_scale_seq_mean",
            "motion_frac_q_scale_above_1_05_seq_mean", "motion_frac_nis_above_threshold_seq_mean", "motion_max_q_scale",
            "motion_adaptive_invalid_obs_total"]
    with open(run_dir / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(table)
    with open(run_dir / "attribute_comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["attribute", "n_sequences", "exp", "success_auc", "precision", "norm_precision",
                    "delta_auc_vs_E1", "wilcoxon_p_vs_E1"])
        for att, d in att_table.items():
            for row in table:
                v = d[row["exp"]]
                p = v.get("paired", {})
                w.writerow([att, d["n"], row["exp"], f'{v["success_auc"]:.3f}', f'{v["precision"]:.3f}',
                            f'{v["norm_precision"]:.3f}',
                            "" if row["exp"] == "E1" else f'{v["success_auc"] - d["E1"]["success_auc"]:.3f}',
                            p.get("wilcoxon_p", "")])
    # per-sequence AUC table
    with open(run_dir / "per_sequence_auc.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sequence"] + [e for e in per_seq_auc] + [a_ for a_ in FOCUS_ATT])
        for i, n in enumerate(names):
            w.writerow([n] + [f"{per_seq_auc[e][i]:.3f}" for e in per_seq_auc]
                       + [atts.get(n, {}).get(x, "") for x in FOCUS_ATT])
    comp = {"created": datetime.now().astimezone().isoformat(timespec="seconds"), "run_dir": str(run_dir),
            "sequences": names, "reused_reference": reused, "table": table, "paired_vs_E1": stats,
            "attributes": att_table, "motion": motion, "fps": {k: v for k, v in fps.items()},
            "motion_per_sequence": {e: res[present[e]]["motion"] for e in present if res[present[e]]["motion"]}}
    (run_dir / "comparison.json").write_text(json.dumps(comp, indent=2, default=float))

    # mode directories requested by the task layout: links to the predictions of each model
    for e, m, _ in EXPS:
        if e in present:
            d = run_dir / MODE_DIR[m]
            if not d.exists():
                os.symlink(os.path.relpath(run_dir / "predictions" / present[e], run_dir), d)

    from report_writer import write_report  # local module next to this script
    write_report(run_dir, comp, names, atts, per_seq_auc, a)
    print("written:", run_dir / "report.md")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
