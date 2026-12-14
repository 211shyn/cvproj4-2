"""Phase 0 of feature-aware memory selection: offline signal check.

Question: can a feature signal (computed causally, without GT) flag the memory frames
that are catastrophically wrong better than the scores SAMURAI already uses?

Inputs: an existing run (frames.csv.gz + features_raw.npz per video), e.g. oracle_full.
Per non-conditioning frame with a non-empty predicted mask:
  labels  cat  = (GT present and GT IoU < 0.1) or (GT absent and prediction non-empty)
          bad  = (GT present and GT IoU < 0.5) or (GT absent and prediction non-empty)
  signals (higher = looks good), all causal (frame t uses frames <= t only):
          pred_iou, obj_score, kf_score (only where the KF is stable)
          for v in {mgap, gap, ptr}:
            anchor_v : cos(v_t, v_cond)                       conditioning-frame anchor
            proto_v  : cos(v_t, EMA of trusted earlier frames) trusted = pred_iou>0.5 & obj>0
            prev_v   : cos(v_t, v_{t-1})                      last non-empty frame
            zanchor_v: anchor_v as a z-score vs. the object's own earlier anchor values
          lr_base  : logistic regression on [pred_iou, obj_score]          (video-grouped CV)
          lr_feat  : logistic regression on base + all feature signals    (video-grouped CV)
Populations: all frames, and "pass" = frames SAMURAI's own filter accepts (pred_iou>0.5, obj>0),
i.e. the confident frames, where the remaining contamination lives.
Metrics: AUROC, AUPRC, recall of bad frames at 5% / 10% of good frames rejected,
and a video-bootstrap CI of AUROC(signal) - AUROC(pred_iou).
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from oracle_summary import md  # noqa: E402

VECS = {"mgap": "maskmem_mgap", "gap": "maskmem_gap", "ptr": "obj_ptr"}
EMA = 0.2


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan


def object_signals(d, F):
    """d: frames of one object sorted by frame_index; F: {vec: [n, dim]} aligned with d."""
    n = len(d)
    out = {f"{p}_{v}": np.full(n, np.nan) for v in VECS for p in ("anchor", "proto", "prev", "zanchor")}
    cond = np.flatnonzero(d.is_conditioning_frame.values)
    if len(cond) == 0:
        return out
    c = cond[0]
    nonempty = d.pred_area.values > 0
    trusted = (d.mask_affinity_score.fillna(0).values > 0.5) & (d.object_score.values > 0)
    for v, key in VECS.items():
        X = F[key]
        anchor, proto, prev = X[c], X[c].copy(), X[c]
        hist = []
        for i in range(n):
            if i == c or not nonempty[i]:
                continue
            a = cos(X[i], anchor)
            out[f"anchor_{v}"][i] = a
            out[f"proto_{v}"][i] = cos(X[i], proto)
            out[f"prev_{v}"][i] = cos(X[i], prev)
            if len(hist) >= 3:
                mu, sd = np.mean(hist), np.std(hist) + 1e-3
                out[f"zanchor_{v}"][i] = (a - mu) / sd
            # state updates use only this frame's own (GT-free) quantities
            prev = X[i]
            if trusted[i]:
                proto = (1 - EMA) * proto + EMA * X[i]
                hist.append(a)
    return out


def load(root, model):
    rows = []
    for fp in sorted(glob.glob(os.path.join(root, "metadata", model, "*", "*", "frames.csv.gz"))):
        d = pd.read_csv(fp, dtype={"video_name": str})
        z = np.load(fp.replace("/metadata/", "/features/").replace("frames.csv.gz", "features_raw.npz"))
        idx = {fid: i for i, fid in enumerate(z["feature_ids"])}
        feats = {k: z[k] for k in VECS.values()}
        for _, g in d.groupby("object_id"):
            g = g.sort_values("frame_index").reset_index(drop=True)
            take = np.array([idx[f] for f in g.feature_id])
            sig = object_signals(g, {k: feats[k][take] for k in feats})
            for k, v in sig.items():
                g[k] = v
            rows.append(g)
    return pd.concat(rows, ignore_index=True)


def recall_at_fpr(y, s, fpr_max):
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= fpr_max
    return float(tpr[ok].max()) if ok.any() else 0.0


def metrics(y, s):
    m = ~np.isnan(s)
    y, s = y[m], s[m]
    if y.sum() == 0 or y.sum() == len(y):
        return dict(coverage=float(m.mean()), auroc=np.nan, auprc=np.nan, rec_fpr05=np.nan, rec_fpr10=np.nan)
    return dict(coverage=float(m.mean()), auroc=roc_auc_score(y, s), auprc=average_precision_score(y, s),
                rec_fpr05=recall_at_fpr(y, s, 0.05), rec_fpr10=recall_at_fpr(y, s, 0.10))


def boot_delta(df, y, s_col, ref_col, n=300, seed=0):
    """Video-level bootstrap of AUROC(s) - AUROC(ref) on frames where both exist."""
    rng = np.random.default_rng(seed)
    d = df[[y, s_col, ref_col, "video_name"]].dropna()
    vids = d.video_name.unique()
    groups = {v: g for v, g in d.groupby("video_name")}
    deltas = []
    for _ in range(n):
        b = pd.concat([groups[v] for v in rng.choice(vids, len(vids))])
        if b[y].nunique() < 2:
            continue
        deltas.append(roc_auc_score(b[y], -b[s_col]) - roc_auc_score(b[y], -b[ref_col]))
    full = roc_auc_score(d[y], -d[s_col]) - roc_auc_score(d[y], -d[ref_col])
    return full, np.percentile(deltas, 2.5), np.percentile(deltas, 97.5)


def add_lr(df, label):
    base = ["mask_affinity_score", "object_score"]
    feat = base + [c for c in df.columns if c.split("_")[0] in ("anchor", "proto", "prev", "zanchor")]
    for name, cols in (("lr_base", base), ("lr_feat", feat),
                       ("lr_obj_anchor", ["object_score", "anchor_mgap"])):
        X = df[cols].copy()
        for c in cols:  # NaN -> column median + missing flag, so every frame gets a score
            X[c + "_nan"] = X[c].isna().astype(float)
            X[c] = X[c].fillna(X[c].median())
        X = X.values
        y = df[label].fillna(0).values.astype(int)
        s = np.full(len(df), np.nan)
        for tr, te in GroupKFold(n_splits=5).split(X, y, df.video_name):
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit((X[tr] - mu) / sd, y[tr])
            s[te] = -clf.decision_function((X[te] - mu) / sd)  # higher = looks good
        df[f"{name}_{label}"] = s
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="experiments/memory_bank_analysis/results/oracle_full")
    ap.add_argument("--models", nargs="+", default=["samurai_objthr0", "sam2", "samurai"])
    ap.add_argument("--out", default="experiments/memory_bank_analysis/results/feature_signal")
    args = ap.parse_args()
    os.chdir(REPO)
    os.makedirs(args.out, exist_ok=True)
    signals = ["mask_affinity_score", "object_score", "motion_score"] + [
        f"{p}_{v}" for v in VECS for p in ("anchor", "proto", "prev", "zanchor")]
    res, deltas, census = [], [], []
    for model in args.models:
        df = load(args.root, model)
        df = df[~df.is_conditioning_frame.astype(bool) & (df.pred_area > 0)]
        absent = ~df.gt_present.astype(bool)
        iou = df.ground_truth_iou
        df["cat"] = ((~absent) & (iou < 0.1)) | absent
        df["bad"] = ((~absent) & (iou < 0.5)) | absent
        df = df[absent | iou.notna()].copy()
        df["catp"] = np.where(df.gt_present.astype(bool), df.ground_truth_iou < 0.1, np.nan)  # DAVIS val / MOSE train are fully annotated
        df["pass"] = (df.mask_affinity_score.fillna(0) > 0.5) & (df.object_score > 0)
        for lab in ("cat", "bad"):
            df = add_lr(df, lab)
        df.to_csv(os.path.join(args.out, f"frame_signals_{model}.csv.gz"), index=False)
        for ds, g0 in df.groupby("dataset_name"):
            for pop in ("all", "pass"):
                g = g0 if pop == "all" else g0[g0["pass"]]
                census.append({"model": model, "dataset": ds, "population": pop, "n_frames": len(g),
                               "n_videos": g.video_name.nunique(), "rate_cat": g["cat"].mean(),
                               "rate_bad": g["bad"].mean(), "rate_catp": g["catp"].mean(),
                               "share_cat_gt_absent": (g["cat"] & ~g.gt_present.astype(bool)).sum()
                               / max(g["cat"].sum(), 1)})
                for lab in ("cat", "bad", "catp"):
                    gl = g[g[lab].notna()]
                    y = gl[lab].values.astype(int)
                    llab = "cat" if lab == "catp" else lab
                    for s in signals + [f"lr_base_{llab}", f"lr_feat_{llab}", f"lr_obj_anchor_{llab}"]:
                        r = metrics(y, -gl[s].values.astype(float))  # bad = low signal
                        res.append({"model": model, "dataset": ds, "population": pop, "label": lab,
                                    "signal": s.replace(f"_{llab}", "") if s.startswith("lr_") else s, **r})
                    for s in ("anchor_mgap", "proto_mgap", "anchor_ptr", f"lr_feat_{llab}",
                              f"lr_obj_anchor_{llab}"):
                        if gl[lab].nunique() == 2:
                            full, lo, hi = boot_delta(gl.assign(**{lab: gl[lab].astype(int)}), lab, s,
                                                      "mask_affinity_score")
                            deltas.append({"model": model, "dataset": ds, "population": pop, "label": lab,
                                           "signal": s.replace(f"_{llab}", "") if s.startswith("lr_") else s,
                                           "d_auroc_vs_pred_iou": full, "ci95_lo": lo, "ci95_hi": hi})
        print(f"done {model}", flush=True)
    R, Dl, C = pd.DataFrame(res), pd.DataFrame(deltas), pd.DataFrame(census)
    R.to_csv(os.path.join(args.out, "signal_metrics.csv"), index=False)
    Dl.to_csv(os.path.join(args.out, "signal_delta_vs_pred_iou.csv"), index=False)
    C.to_csv(os.path.join(args.out, "census.csv"), index=False)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("# Feature signal check (Phase 0)\n\n## Frames\n\n" + md(C, ".3f") + "\n\n")
        for lab in ("cat", "bad", "catp"):
            f.write(f"## Detection of `{lab}` frames\n\n"
                    + md(R[R.label == lab].drop(columns="label"), ".3f") + "\n\n")
        f.write("## AUROC difference vs predicted IoU (video bootstrap)\n\n" + md(Dl, ".3f") + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
