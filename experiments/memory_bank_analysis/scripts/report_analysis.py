"""Extra analyses for the final report (no GPU; reads logged results only).

Writes results/report_cache/:
  gain_concentration.csv   Lorenz curve of the per-frame mask-oracle gain (eval set, own policy)
  iou_head.json            how well the decoder's predicted IoU ranks the 3 candidates
  iou_head_calib.npz       (pred IoU, GT IoU) of every candidate, for a calibration plot
  failure_pr.npz           held-out PR curve of the "default choice is badly wrong" detector
  per_video_jf.csv         per-video J&F of every variant of every run (for paired scatter plots)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, EXP)
R = os.path.join(EXP, "results")
OUT = os.path.join(R, "report_cache")
os.makedirs(OUT, exist_ok=True)
M = 3


def load_mc(root, models):
    dfs = []
    for m in models:
        for p in glob.glob(os.path.join(R, root, "metadata", m, "*", "*", "mask_choice.csv.gz")):
            dfs.append(pd.read_csv(p))
    d = pd.concat(dfs, ignore_index=True)
    return d[(d.n_cand == M) & d[[f"gt_score_{k}" for k in range(M)]].notna().all(1)].reset_index(drop=True)


def main():
    # ---- 1. gain concentration + IoU head quality on the EVALUATION set (mask_oracle_full, own policy)
    ev = load_mc("mask_oracle_full", ["sam2", "samurai_objthr0"])
    Y = np.stack([ev[f"gt_score_{k}"] for k in range(M)], 1)
    P = np.stack([ev[f"pred_iou_{k}"] for k in range(M)], 1)
    d = ev.default_idx.values.astype(int)
    ar = np.arange(len(ev))
    gain = Y.max(1) - Y[ar, d]
    rows = []
    for (m, ds), g in ev.assign(gain=gain).groupby(["model_name", "dataset_name"]):
        s = np.sort(g.gain.values)[::-1]
        cum = np.cumsum(s) / max(s.sum(), 1e-12)
        frac = np.arange(1, len(s) + 1) / len(s)
        idx = np.unique(np.clip(np.round(np.geomspace(1, len(s), 300)).astype(int) - 1, 0, len(s) - 1))
        for i in idx:
            rows.append({"model_name": m, "dataset_name": ds, "frame_frac": frac[i], "gain_share": cum[i]})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "gain_concentration.csv"), index=False)

    present = ev.gt_present.astype(bool).values
    spread = Y.max(1) - Y.min(1)
    best = Y.argmax(1)
    top = P.argmax(1)
    res = {}
    for (m, ds), idx in ev.groupby(["model_name", "dataset_name"]).groups.items():
        idx = np.asarray(idx)
        r = {}
        for name, sel in [("all", np.ones(len(idx), bool)), ("present", present[idx]),
                          ("spread>0.05", spread[idx] > 0.05), ("spread>0.3", spread[idx] > 0.3)]:
            ii = idx[sel]
            r[name] = {"n": int(len(ii)),
                       "top1_is_best": float((top[ii] == best[ii]).mean()),
                       "mean_regret_of_top1": float((Y[ii].max(1) - Y[ii, top[ii]]).mean())}
        # how often the true best candidate is the 2nd / 3rd by predicted IoU (spread>0.3)
        ii = idx[spread[idx] > 0.3]
        rank_of_best = np.array([np.argsort(-P[i]).tolist().index(best[i]) for i in ii])
        r["rank_of_best_when_spread>0.3"] = np.bincount(rank_of_best, minlength=3).tolist()
        # predicted-IoU gap between the model's top-1 and the true best when they differ
        jj = ii[top[ii] != best[ii]]
        r["pred_gap_when_wrong_median"] = float(np.median(P[jj, top[jj]] - P[jj, best[jj]])) if len(jj) else None
        r["gt_gap_when_wrong_median"] = float(np.median(Y[jj, best[jj]] - Y[jj, top[jj]])) if len(jj) else None
        # Pearson/Spearman between pred IoU and GT IoU over candidates of present frames
        pi, gi = P[idx][present[idx]].ravel(), Y[idx][present[idx]].ravel()
        r["pearson_pred_vs_gt"] = float(np.corrcoef(pi, gi)[0, 1])
        r["spearman_pred_vs_gt"] = float(pd.Series(pi).rank().corr(pd.Series(gi).rank()))
        res[f"{m}|{ds}"] = r
    json.dump(res, open(os.path.join(OUT, "iou_head.json"), "w"), indent=1)
    sel = (ev.model_name == "samurai_objthr0").values & (ev.dataset_name == "mose").values & present
    np.savez_compressed(os.path.join(OUT, "iou_head_calib.npz"), pred=P[sel].ravel(), gt=Y[sel].ravel())
    print("iou head:", json.dumps({k: (v["all"]["top1_is_best"], v["spread>0.3"]["top1_is_best"],
                                         v["pearson_pred_vs_gt"]) for k, v in res.items()}))

    # ---- 2. held-out PR curve of the bad-default detector (same protocol as failure_detection.json)
    if not os.path.exists(os.path.join(OUT, "failure_pr.npz")):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.metrics import precision_recall_curve, roc_curve
        from scripts.train_mask_ranker import load, to_long
        from utils.mask_choice import FEATURE_NAMES
        from utils.mask_ranker import expand
        df = load([os.path.join(R, "mask_ranker_train_app")])
        vids = np.array(sorted(df.vid.unique()))
        rng = np.random.RandomState(0)
        va = df.vid.isin(set(rng.choice(vids, int(len(vids) * .2), replace=False))).values
        X, Yt = to_long(df, FEATURE_NAMES)
        dd = df.default_idx.values
        a2 = np.arange(len(df))
        g2 = Yt.max(1) - Yt[a2, dd]
        Z = expand(X, FEATURE_NAMES)
        F = np.concatenate([Z[a2, dd], Z.reshape(len(Z), -1)], 1)
        y = (g2 > 0.2).astype(int)
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(F[~va], y[~va])
        p = m.predict_proba(F[va])[:, 1]
        pr, rc, _ = precision_recall_curve(y[va], p)
        fpr, tpr, _ = roc_curve(y[va], p)
        np.savez_compressed(os.path.join(OUT, "failure_pr.npz"), precision=pr, recall=rc, fpr=fpr, tpr=tpr,
                            pos_rate=y[va].mean())

    # ---- 3. per-video J&F of every run (dedup symlinked baselines by run+model)
    rows = []
    for run in ["oracle_full", "threshold_sweep_full", "objscore_sweep_full", "gated_memsel_full",
                "gated_memsel_pr_full", "mask_oracle_full", "mask_ranker_eval"]:
        for p in glob.glob(os.path.join(R, run, "metadata", "*", "*", "*", "jf.csv")):
            j = pd.read_csv(p)
            j["run"] = run
            rows.append(j)
    J = pd.concat(rows, ignore_index=True)
    V = J.groupby(["run", "model_name", "dataset_name", "video_name"]).JF.mean().mul(100).reset_index()
    V.to_csv(os.path.join(OUT, "per_video_jf.csv"), index=False)
    print("saved", OUT)


if __name__ == "__main__":
    main()
