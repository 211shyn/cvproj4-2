#!/usr/bin/env python
"""Joint t-SNE embeddings (all models fitted together; never per-model fits compared).

Embeddings are saved and reused by visualize.py, so t-SNE parameters can change without
re-running inference.

  main        : per dataset x feature type, perplexity/seed from config (paired balanced subsample
                when above max_points_main: the same object-frames are kept for every model)
  sensitivity : perplexity x seed grid on a smaller paired subsample, + trustworthiness(k=10)
  videos      : per-video joint embeddings (all models, all objects) for trajectories / case studies
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(EXP))
FEATURES = ["maskmem_gap", "maskmem_mgap", "obj_ptr"]
KEY = ["dataset_name", "video_name", "object_id", "frame_index"]


def load(root):
    F = pd.read_csv(os.path.join(root, "metadata", "frames_all.csv.gz"))
    X = {}
    for k in FEATURES:
        z = np.load(os.path.join(root, "features", f"consolidated_{k}.npz"))
        assert list(z["feature_ids"]) == list(F["feature_id"])
        X[k] = (z["l2"], z["valid"])
    return F, X


def paired_subsample(F, rows, max_points, seed):
    """Keep the same (video, object, frame) keys for every model."""
    sub = F.iloc[rows]
    nmod = sub["model_name"].nunique()
    if len(sub) <= max_points:
        return rows
    keys = sub[KEY].drop_duplicates()
    # only keys valid for every model
    cnt = sub.groupby(KEY).size()
    keys = cnt[cnt == nmod].index.to_frame(index=False)
    n_keys = max_points // nmod
    keys = keys.sample(n=min(n_keys, len(keys)), random_state=seed)
    m = sub.reset_index().merge(keys, on=KEY)["index"].values
    return np.sort(m)


def fit(Z, perplexity, seed, tcfg):
    perplexity = min(perplexity, (len(Z) - 1) / 3.0 - 1e-6)  # sklearn requires perplexity < n_samples
    ts = TSNE(n_components=2, perplexity=perplexity, learning_rate=tcfg["learning_rate"], init=tcfg["init"],
              max_iter=tcfg["max_iter"], random_state=seed, n_jobs=16)
    Y = ts.fit_transform(Z)
    return Y, {"perplexity_used": float(perplexity), "kl_divergence": float(ts.kl_divergence_), "n_iter": int(ts.n_iter_)}


def prep(Z, tcfg):
    info = {"dim_in": int(Z.shape[1]), "pca": None}
    if Z.shape[1] > tcfg["pca_dim_if_above"]:
        p = PCA(n_components=tcfg["pca_dim_if_above"], random_state=0).fit(Z)  # joint PCA over all models
        Z = p.transform(Z)
        info["pca"] = {"n_components": int(p.n_components_), "explained_var": float(p.explained_variance_ratio_.sum())}
    return Z.astype(np.float32), info


def save(path, F, rows, Y, meta):
    np.savez_compressed(path, feature_ids=F["feature_id"].values[rows].astype(str), rows=rows, coords=Y.astype(np.float32))
    json.dump(meta, open(path.replace(".npz", ".json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--what", nargs="+", default=["main", "sensitivity", "videos"])
    ap.add_argument("--features", nargs="+", default=FEATURES)
    ap.add_argument("--videos", nargs="*", default=None, help="videos for per-video embeddings (default: pilot lists)")
    args = ap.parse_args()
    os.chdir(REPO)
    cfg = yaml.safe_load(open(args.config))
    root = args.output_root or cfg["output_root"]
    tc = cfg["tsne"]
    E = os.path.join(root, "embeddings")
    os.makedirs(E, exist_ok=True)
    F, X = load(root)
    for ds in sorted(F.dataset_name.unique()):
        for k in args.features:
            L2, valid = X[k]
            rows_all = np.where((F.dataset_name == ds).values & valid)[0]
            if "main" in args.what:
                t0 = time.time()
                rows = paired_subsample(F, rows_all, tc["max_points_main"], cfg["seed"])
                Z, info = prep(L2[rows], tc)
                Y, fi = fit(Z, tc["perplexity"], tc["random_state"], tc)
                meta = {"dataset": ds, "feature_type": k, "kind": "main", "n_points": int(len(rows)),
                        "n_available": int(len(rows_all)), "subsampled": bool(len(rows) < len(rows_all)),
                        "models": F.iloc[rows].model_name.value_counts().to_dict(), "l2_normalized": True,
                        **info, **fi, "tsne": {k2: tc[k2] for k2 in ["learning_rate", "init", "max_iter"]},
                        "perplexity": tc["perplexity"], "seed": tc["random_state"], "seconds": time.time() - t0}
                save(os.path.join(E, f"{ds}__{k}__main_p{tc['perplexity']}_s{tc['random_state']}.npz"), F, rows, Y, meta)
                print("main", ds, k, len(rows), f"{time.time() - t0:.0f}s", flush=True)
            if "sensitivity" in args.what:
                rows = paired_subsample(F, rows_all, tc["max_points_sensitivity"], cfg["seed"])
                Z, info = prep(L2[rows], tc)
                for p in tc["sensitivity_perplexities"]:
                    for s in tc["sensitivity_seeds"]:
                        out = os.path.join(E, f"{ds}__{k}__sens_p{p}_s{s}.npz")
                        if os.path.exists(out):
                            continue
                        t0 = time.time()
                        Y, fi = fit(Z, p, s, tc)
                        tw = float(trustworthiness(Z, Y, n_neighbors=10))
                        save(out, F, rows, Y, {"dataset": ds, "feature_type": k, "kind": "sensitivity", "perplexity": p,
                                               "seed": s, "n_points": int(len(rows)), **info, **fi,
                                               "trustworthiness_k10": tw, "seconds": time.time() - t0})
                        print("sens", ds, k, p, s, f"tw={tw:.3f}", flush=True)
            if "videos" in args.what:
                vids = args.videos
                if vids is None:
                    vids = []
                    for dk, dcfg in cfg["datasets"].items():
                        if dk == ds:
                            vf = dcfg.get("videos_file") or ""
                            vf = vf.replace("_full.txt", ".txt")  # case-study videos = the pilot lists
                            if vf and os.path.exists(vf):
                                vids = [l.strip() for l in open(vf) if l.strip()]
                for v in vids:
                    rows = np.where((F.dataset_name == ds).values & (F.video_name.astype(str) == v).values & valid)[0]
                    if len(rows) < 10:
                        continue
                    Z, info = prep(L2[rows], tc)
                    Y, fi = fit(Z, tc["perplexity"], tc["random_state"], tc)
                    save(os.path.join(E, f"{ds}__{k}__video_{v}.npz"), F, rows, Y,
                         {"dataset": ds, "feature_type": k, "kind": "video", "video": v, "n_points": int(len(rows)),
                          **info, **fi, "seed": tc["random_state"]})
                    print("video", ds, k, v, len(rows), flush=True)


if __name__ == "__main__":
    main()
