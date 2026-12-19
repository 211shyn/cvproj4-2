#!/usr/bin/env python
"""Offline analysis of the mask-candidate choice logs (metadata/<model>/<ds>/<video>/mask_choice.csv.gz).

For each logged model and dataset:
  * how often the 3 candidates really differ (GT score spread),
  * how often the model's choice is the GT-best candidate, and its regret (best - chosen GT score),
  * per stage (SAMURAI: init / warmup / stable; SAM 2: sam2).
On the stable frames of the observed SAMURAI baseline (same trajectory, one-step counterfactual):
  * fixed weight alpha in [0, 1]: candidate picked by argmax(alpha*kf + (1-alpha)*pred), its GT score,
  * "adaptive-alpha oracle": the best candidate reachable by SOME alpha in [0, 1] on that frame
    (upper bound of any per-frame weighting of these two scores), vs the full mask oracle (any candidate).
Counterfactuals ignore the effect of a different choice on later frames; the closed-loop numbers are
the kfw_* and maskoracle_* runs.

  python experiments/memory_bank_analysis/scripts/mask_choice_analysis.py \
      --root experiments/memory_bank_analysis/results/mask_oracle_full --baseline samurai_objthr0
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

ALPHAS = np.round(np.linspace(0, 1, 21), 2)


def to_md(df):
    def f(v):
        return f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def load(root, model):
    fs = sorted(glob.glob(os.path.join(root, "metadata", model, "*", "*", "mask_choice.csv.gz")))
    if not fs:
        return None
    return pd.concat([pd.read_csv(f, dtype={"video_name": str}) for f in fs], ignore_index=True)


def arr(d, prefix):
    return d[[f"{prefix}_{k}" for k in range(3)]].to_numpy(dtype=float)


def choice_stats(d):
    g = arr(d, "gt_score")
    ok = ~np.isnan(g).any(axis=1)
    d, g = d[ok], g[ok]
    idx = np.arange(len(d))
    gc = g[idx, d.chosen_idx.to_numpy()]
    best = g.max(axis=1)
    spread = best - g.min(axis=1)
    reg = best - gc
    return {"n_frames": len(d), "share_spread_gt_0.05": float((spread > 0.05).mean()),
            "share_spread_gt_0.3": float((spread > 0.3).mean()),
            "share_chosen_is_best": float((reg <= 1e-9).mean()),
            "mean_chosen_gt": float(gc.mean()), "mean_best_gt": float(best.mean()),
            "mean_regret": float(reg.mean()), "share_regret_gt_0.1": float((reg > 0.1).mean()),
            "share_regret_gt_0.3": float((reg > 0.3).mean())}


def alpha_counterfactual(d):
    s = d[d.stage == "stable"]
    g, p, k = arr(s, "gt_score"), arr(s, "pred_iou"), arr(s, "kf_iou")
    ok = ~(np.isnan(g).any(axis=1) | np.isnan(k).any(axis=1))
    g, p, k, s = g[ok], p[ok], k[ok], s[ok]
    idx = np.arange(len(g))
    rows, reach = [], np.zeros_like(g, dtype=bool)
    for a in ALPHAS:
        pick = np.argmax(a * k + (1 - a) * p, axis=1)
        reach[idx, pick] = True
        gc = g[idx, pick]
        rows.append({"alpha": a, "mean_gt_of_pick": float(gc.mean()),
                     "share_pick_is_best": float((gc >= g.max(axis=1) - 1e-9).mean())})
    best_reach = np.where(reach, g, -np.inf).max(axis=1)
    top = {"n_stable_frames": len(g),
           "default_mean_gt": float(g[idx, s.chosen_idx.to_numpy()].mean()),
           "adaptive_alpha_oracle_mean_gt": float(best_reach.mean()),
           "full_mask_oracle_mean_gt": float(g.max(axis=1).mean()),
           "share_best_reachable_by_some_alpha": float((best_reach >= g.max(axis=1) - 1e-9).mean())}
    return pd.DataFrame(rows), top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--baseline", default="samurai_objthr0")
    args = ap.parse_args()
    models = sorted(os.listdir(os.path.join(args.root, "metadata")))
    out = os.path.join(args.root, "metrics")
    os.makedirs(out, exist_ok=True)
    stats, stage_stats = [], []
    cf_tables, cf_tops = {}, []
    for m in models:
        d = load(args.root, m)
        if d is None:
            continue
        for ds, dd in d.groupby("dataset_name"):
            stats.append({"model_name": m, "dataset_name": ds, **choice_stats(dd)})
            for st, ds_st in dd.groupby("stage"):
                stage_stats.append({"model_name": m, "dataset_name": ds, "stage": st,
                                    "share_of_frames": len(ds_st) / len(dd), **choice_stats(ds_st)})
            if m == args.baseline:
                t, top = alpha_counterfactual(dd)
                cf_tables[ds] = t
                cf_tops.append({"dataset_name": ds, **top})
    S, ST, CT = pd.DataFrame(stats), pd.DataFrame(stage_stats), pd.DataFrame(cf_tops)
    S.to_csv(os.path.join(out, "mask_choice_stats.csv"), index=False)
    ST.to_csv(os.path.join(out, "mask_choice_stage_stats.csv"), index=False)
    CT.to_csv(os.path.join(out, "mask_alpha_counterfactual_top.csv"), index=False)
    for ds, t in cf_tables.items():
        t.to_csv(os.path.join(out, f"mask_alpha_counterfactual_{ds}.csv"), index=False)
    md = ["# Mask-candidate choice analysis", "",
          "GT score = IoU with GT (object absent: 1 if the candidate is empty else 0). Regret = best - chosen.", "",
          "## Per model (all logged frames)", "", to_md(S), "",
          "## Per stage", "", to_md(ST), "",
          f"## One-step counterfactual on {args.baseline} stable frames", "",
          to_md(CT), ""]
    for ds, t in cf_tables.items():
        md += [f"### Fixed alpha, {ds}", "", to_md(t), ""]
    with open(os.path.join(out, "mask_choice_summary.md"), "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
