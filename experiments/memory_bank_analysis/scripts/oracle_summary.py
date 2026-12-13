#!/usr/bin/env python
"""Summarise the oracle memory-selection run (reads run_inference.py outputs only, no GPU).

Outputs (under <output_root>/metrics/):
  oracle_jf.csv               J / F / J&F per model x dataset (mean over objects, DAVIS protocol)
  oracle_jf_paired.csv        video-level paired J&F differences vs each baseline (bootstrap CI, Wilcoxon)
  oracle_contamination.csv    spatial-memory contamination of the memories actually used
  oracle_sanity.csv           oracle variants: share of used non-conditioning memories judged bad (must be 0)
  oracle_summary.md           the tables above in markdown

Usage:  python experiments/memory_bank_analysis/scripts/oracle_summary.py --config <oracle_*.yaml>
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(EXP))
sys.path.insert(0, EXP)

from utils.metrics import paired_test  # noqa: E402

BASELINES = ["samurai", "sam2", "samurai_objthr0"]
CONTAM_THRS = [0.1, 0.3, 0.5]


def md(df, fmt):
    """Markdown table without the optional `tabulate` dependency."""
    def cell(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else format(v, fmt)
        return str(v)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def load(root, name):
    paths = glob.glob(os.path.join(root, "metadata", "*", "*", "*", name))
    if not paths:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def main():
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--baselines", nargs="+", default=BASELINES,
                    help="paired-test baselines (those present in the run are used)")
    ap.add_argument("--prefix", default="oracle", help="prefix of the metric file names")
    args = ap.parse_args()
    pre = args.prefix
    os.chdir(REPO)
    cfg = yaml.safe_load(open(args.config))
    root = cfg["output_root"]
    order = list(cfg["model"]["variants"])
    out = os.path.join(root, "metrics")
    os.makedirs(out, exist_ok=True)

    J = load(root, "jf.csv")
    if J.empty:
        raise SystemExit(f"no jf.csv under {root}/metadata")
    # only compare videos every model finished
    done = J.groupby(["dataset_name", "video_name"]).model_name.nunique()
    n_models = J.model_name.nunique()
    complete = done[done == n_models].reset_index()[["dataset_name", "video_name"]]
    J = J.merge(complete, on=["dataset_name", "video_name"])

    jf = (J.groupby(["model_name", "dataset_name"])
          .agg(J=("J", "mean"), F=("F", "mean"), JF=("JF", "mean"),
               n_objects=("JF", "size"), n_videos=("video_name", "nunique")).reset_index())
    jf[["J", "F", "JF"]] *= 100
    jf["model_name"] = pd.Categorical(jf.model_name, order, ordered=True)
    jf = jf.sort_values(["dataset_name", "model_name"])
    jf.to_csv(os.path.join(out, f"{pre}_jf.csv"), index=False)

    V = J.groupby(["model_name", "dataset_name", "video_name"]).JF.mean().mul(100).reset_index()
    rows = []
    for ds, g in V.groupby("dataset_name"):
        P = g.pivot(index="video_name", columns="model_name", values="JF")
        for base in [b for b in args.baselines if b in P]:
            for m in [m for m in order if m in P and m != base]:
                r = paired_test(P[base].values, P[m].values)
                rows.append({"dataset_name": ds, "baseline": base, "model_name": m, **r})
    paired = pd.DataFrame(rows)
    paired.to_csv(os.path.join(out, f"{pre}_jf_paired.csv"), index=False)

    # ---- contamination of used spatial memories (non-conditioning), and oracle sanity
    S = load(root, "selection.csv.gz")
    F = load(root, "frames.csv.gz")
    S = S.merge(complete, on=["dataset_name", "video_name"])
    used = S[S.is_selected.astype(bool) & ~S.is_conditioning_frame.astype(bool)]
    crow = []
    for (m, ds), g in used.groupby(["model_name", "dataset_name"]):
        present = g[g.memory_gt_present.astype(bool)]
        iou = present.memory_ground_truth_iou.dropna()
        r = {"model_name": m, "dataset_name": ds, "n_uses": len(g),
             "share_uses_gt_absent_memory": float((~g.memory_gt_present.astype(bool)).mean())}
        for t in CONTAM_THRS:
            r[f"contam_iou_lt_{t}"] = float((iou < t).mean()) if len(iou) else np.nan
        r["mean_gt_iou_used"] = float(iou.mean()) if len(iou) else np.nan
        r["mean_memory_age"] = float(g.temporal_distance.mean())
        r["share_memory_age_gt_6"] = float((g.temporal_distance > 6).mean())
        crow.append(r)
    contam = pd.DataFrame(crow)
    # share of non-conditioning frames where the Kalman filter is stable (kf_score exists)
    Fq = F.merge(complete, on=["dataset_name", "video_name"])
    Fq = Fq[~Fq.is_conditioning_frame.astype(bool)]
    kf = (Fq.groupby(["model_name", "dataset_name"]).motion_score_available
          .apply(lambda s: float(s.astype(bool).mean())).rename("share_frames_kf_stable").reset_index())
    contam = contam.merge(kf, on=["model_name", "dataset_name"], how="left")
    contam["model_name"] = pd.Categorical(contam.model_name, order, ordered=True)
    contam = contam.sort_values(["dataset_name", "model_name"])
    contam.to_csv(os.path.join(out, f"{pre}_contamination.csv"), index=False)

    srow = []
    if "oracle_good" in F and F.model_name.str.startswith("oracle").any():
        good = F[["feature_id", "oracle_good"]].rename(columns={"feature_id": "memory_feature_id"})
        u = used[used.model_name.str.startswith("oracle")].merge(good, on="memory_feature_id", how="left")
        for (m, ds), g in u.groupby(["model_name", "dataset_name"]):
            bad = g.oracle_good.astype("boolean") == False  # noqa: E712
            srow.append({"model_name": m, "dataset_name": ds, "n_uses": len(g),
                         "n_uses_of_bad_memory": int(bad.sum()),
                         "n_uses_unjudged": int(g.oracle_good.isna().sum())})
        fo = F[F.model_name.str.startswith("oracle") & ~F.is_conditioning_frame.astype(bool)]
        rej = fo.groupby(["model_name", "dataset_name"]).oracle_good.apply(
            lambda s: float((s.astype("boolean") == False).mean())).rename("share_frames_judged_bad")  # noqa: E712
        sanity = pd.DataFrame(srow).merge(rej.reset_index(), on=["model_name", "dataset_name"], how="left")
    else:
        sanity = pd.DataFrame()
    sanity.to_csv(os.path.join(out, f"{pre}_sanity.csv"), index=False)

    with open(os.path.join(out, f"{pre}_summary.md"), "w") as f:
        f.write(f"# {pre}: {cfg['run_name']}\n\nVideos finished by every model only.\n\n")
        f.write("## J&F (mean over objects, %)\n\n" + md(jf, ".2f") + "\n\n")
        f.write("## Video-level paired J&F difference (model - baseline, J&F points)\n\n"
                + md(paired, ".3f") + "\n\n")
        f.write("## Contamination of used spatial memories (non-conditioning)\n\n"
                + md(contam, ".4f") + "\n\n")
        f.write("## Oracle sanity (uses of bad memories must be 0)\n\n"
                + (md(sanity, ".4f") if len(sanity) else "n/a") + "\n")
    print(open(os.path.join(out, f"{pre}_summary.md")).read())


if __name__ == "__main__":
    main()
