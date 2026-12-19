"""Train the GT-free mask-candidate ranker from logged ``mask_choice.csv.gz`` files.

Data: every tracked frame logged by ``MaskChoiceSelector`` (any mode) on TRAINING videos only
(``configs/mask_ranker_train.yaml``: DAVIS-2017 train + 300 MOSE train videos disjoint from the
150 evaluation videos).  One sample = one candidate; target = its GT IoU (absent object: 1 if the
candidate is empty else 0).  The ranker picks argmax of the predicted score among the 3 candidates.

Model selection: grouped (by video) hold-out; offline metric = mean GT IoU of the chosen candidate
on held-out frames logged under the models' OWN policy (observe), compared with the default rule
and the per-frame oracle.  The final model is refit on all training videos.

usage:
  python scripts/train_mask_ranker.py --runs results/mask_ranker_train [more run dirs ...] \
      --out results/mask_ranker_train/ranker_r0.joblib
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.mask_choice import APPEARANCE_NAMES, FEATURE_NAMES  # noqa: E402
from utils.mask_ranker import PairwiseRanker, PointwiseRanker, expanded_names  # noqa: E402

M = 3
OBSERVE = {"sam2", "samurai_objthr0"}


def load(runs):
    dfs = []
    for r in runs:
        for p in sorted(glob.glob(os.path.join(r, "metadata", "*", "*", "*", "mask_choice.csv.gz"))):
            d = pd.read_csv(p)
            d["run"] = os.path.basename(os.path.normpath(r))
            dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df = df[(df.n_cand == M) & df[[f"gt_score_{k}" for k in range(M)]].notna().all(1)].reset_index(drop=True)
    df["vid"] = df.dataset_name.astype(str) + "/" + df.video_name.astype(str)
    df["policy"] = np.where(df.model_name.isin(OBSERVE), "own", "other")
    return df


def to_long(df, feats):
    X = np.stack([np.stack([df[f"f_{n}_{k}"].values for n in feats], 1) for k in range(M)], 1)  # [N,M,F]
    Y = np.stack([df[f"gt_score_{k}"].values for k in range(M)], 1)                             # [N,M]
    return X.astype(np.float32), Y.astype(np.float32)


CANDIDATES = {
    "reg_abs": lambda f: PointwiseRanker("abs", names=f),
    "reg_rel": lambda f: PointwiseRanker("rel", names=f),
    "cls_best": lambda f: PointwiseRanker("best", names=f),
    "pairwise": lambda f: PairwiseRanker(names=f),
}


def evaluate(model, X, Y, d_idx, margins=(0.0,)):
    N = X.shape[0]
    S = model.score(X)
    ar = np.arange(N)
    dflt = Y[ar, d_idx]
    orac = Y.max(1)
    out = {}
    for mg in margins:
        k = S.argmax(1)
        sw = (k != d_idx) & (S[ar, k] - S[ar, d_idx] > mg)
        ch = np.where(sw, k, d_idx)
        g = Y[ar, ch]
        out[mg] = {"default": float(dflt.mean()), "ranker": float(g.mean()), "oracle": float(orac.mean()),
                   "gain_recovered": float((g.mean() - dflt.mean()) / max(orac.mean() - dflt.mean(), 1e-9)),
                   "switch_rate": float(sw.mean()),
                   "switch_helped": float((g > dflt + 1e-6)[sw].mean()) if sw.any() else float("nan"),
                   "switch_hurt": float((g < dflt - 1e-6)[sw].mean()) if sw.any() else float("nan")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--appearance", action="store_true", help="also use the appearance features")
    ap.add_argument("--models", nargs="*", default=None, help=f"subset of {list(CANDIDATES)}")
    ap.add_argument("--max-train-frames", type=int, default=None, help="subsample training frames (speed)")
    args = ap.parse_args()

    df = load(args.runs)
    feats = list(FEATURE_NAMES)
    if args.appearance:
        feats += APPEARANCE_NAMES
        df = df[df[[f"f_{n}_0" for n in APPEARANCE_NAMES]].notna().all(1)].reset_index(drop=True)
    print("features:", len(feats), "appearance:", args.appearance)
    vids = np.array(sorted(df.vid.unique()))
    rng = np.random.RandomState(args.seed)
    val_v = set(rng.choice(vids, int(len(vids) * args.val_frac), replace=False))
    va = df.vid.isin(val_v).values
    print(f"rows={len(df)} videos={len(vids)} train_rows={(~va).sum()} val_rows={va.sum()}")
    print(df.groupby(["run", "model_name"]).size().to_string())

    X, Y = to_long(df, feats)
    d_idx = df.default_idx.values.astype(int)
    own = (df.policy == "own").values
    margins = (0.0, 0.02, 0.05, 0.1, 0.2)
    report = {"n_rows": int(len(df)), "n_videos": int(len(vids)), "val_videos": sorted(val_v), "candidates": {}}
    best = None
    fitted = {}
    only = [c for c in (args.models or CANDIDATES)]
    for name in only:
        tr = np.flatnonzero(~va)
        if args.max_train_frames and len(tr) > args.max_train_frames:
            tr = np.sort(rng.choice(tr, args.max_train_frames, replace=False))
        m = CANDIDATES[name](feats).fit(X[tr], Y[tr])
        fitted[name] = m
        res = {}
        for sub, msk in [("val_own", va & own), ("val_own_sam2", va & own & (df.model_name == "sam2").values),
                         ("val_own_samurai", va & own & (df.model_name == "samurai_objthr0").values),
                         ("val_all", va)]:
            res[sub] = evaluate(m, X[msk], Y[msk], d_idx[msk], margins)
        report["candidates"][name] = res
        print(f"\n== {name}")
        for sub, r in res.items():
            for mg, v in r.items():
                print(f"  {sub:16s} margin={mg:<4} default={v['default']:.4f} ranker={v['ranker']:.4f} "
                      f"oracle={v['oracle']:.4f} recovered={v['gain_recovered']:+.3f} switch={v['switch_rate']:.3f} "
                      f"helped={v['switch_helped']:.2f} hurt={v['switch_hurt']:.2f}")
        score = max(v["ranker"] for v in res["val_own"].values())
        if best is None or score > best[0]:
            bm = max(res["val_own"], key=lambda g: res["val_own"][g]["ranker"])
            best = (score, name, bm)
    _, name, bm = best
    print(f"\nselected {name} (best val_own margin {bm}); refitting on all training videos")
    final = CANDIDATES[name](feats).fit(X, Y)
    joblib.dump({"model": final, "features": feats, "kind": name, "suggested_margin": bm}, args.out)
    report["selected"] = {"name": name, "margin": bm}
    # feature importance proxy: drop in val_own ranker score when a feature is permuted (selected kind)
    m = fitted[name]
    base = evaluate(m, X[va & own], Y[va & own], d_idx[va & own], (bm,))[bm]["ranker"]
    imp = {}
    for i, n in enumerate(feats):
        Xp = X[va & own].copy()
        Xp[:, :, i] = Xp[rng.permutation(len(Xp)), :, i]
        imp[n] = base - evaluate(m, Xp, Y[va & own], d_idx[va & own], (bm,))[bm]["ranker"]
    report["permutation_importance"] = dict(sorted(imp.items(), key=lambda t: -t[1]))
    print("permutation importance (val_own mean chosen GT IoU drop):")
    for n, v in list(report["permutation_importance"].items())[:12]:
        print(f"  {n:22s} {v:+.4f}")
    with open(os.path.splitext(args.out)[0] + "_report.json", "w") as f:
        json.dump(report, f, indent=1, default=str)
    print("saved", args.out)


if __name__ == "__main__":
    main()
