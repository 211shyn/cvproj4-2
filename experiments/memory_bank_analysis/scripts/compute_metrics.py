#!/usr/bin/env python
"""Quantitative evaluation in the ORIGINAL feature space (t-SNE is never used for numbers).

Reads the consolidated tables from extract_features.py and writes CSV/JSON to <root>/metrics.
Statistical unit for model comparisons = video (frames of one video are not independent):
video-level paired differences with bootstrap 95% CIs and Wilcoxon signed-rank p-values.
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import yaml
from scipy.stats import pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(EXP))
sys.path.insert(0, EXP)
from utils.metrics import bootstrap_ci, paired_test, drift_curves, cosine_distance  # noqa

FEATURES = ["maskmem_gap", "maskmem_mgap", "obj_ptr"]
PAIRS = [("sam2", "samurai"), ("sam2", "samurai_motion_only"), ("samurai_motion_only", "samurai"),
         ("sam2", "sam2_objthr_m1"), ("sam2_objthr_m1", "samurai_motion_only")]
OBJ = ["model_name", "dataset_name", "video_name", "object_id"]


def corr(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = ~(np.isnan(x) | np.isnan(y))
    if m.sum() < 3 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
        return {"n": int(m.sum()), "pearson_r": np.nan, "pearson_p": np.nan, "spearman_rho": np.nan, "spearman_p": np.nan}
    pr = pearsonr(x[m], y[m])
    sr = spearmanr(x[m], y[m])
    return {"n": int(m.sum()), "pearson_r": float(pr[0]), "pearson_p": float(pr[1]),
            "spearman_rho": float(sr[0]), "spearman_p": float(sr[1])}


def load(root):
    F = pd.read_csv(os.path.join(root, "metadata", "frames_all.csv.gz"))
    S = pd.read_csv(os.path.join(root, "metadata", "selection_all.csv.gz"))
    J = pd.read_csv(os.path.join(root, "metrics", "jf_all.csv"))
    feats = {}
    for k in FEATURES:
        z = np.load(os.path.join(root, "features", f"consolidated_{k}.npz"))
        assert list(z["feature_ids"]) == list(F["feature_id"]), "feature/metadata misalignment"
        feats[k] = {"l2": z["l2"], "valid": z["valid"]}
    return F, S, J, feats


def paired_by_video(df, value, models_pairs=PAIRS):
    out = {}
    for ds, g in df.groupby("dataset_name"):
        piv = g.pivot_table(index="video_name", columns="model_name", values=value, aggfunc="mean")
        for a, b in models_pairs:
            if a in piv and b in piv:
                out[f"{ds}:{b}_minus_{a}"] = paired_test(piv[a].values, piv[b].values)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output-root", default=None)
    args = ap.parse_args()
    os.chdir(REPO)
    cfg = yaml.safe_load(open(args.config))
    root = args.output_root or cfg["output_root"]
    L = cfg["labels"]
    M = os.path.join(root, "metrics")
    os.makedirs(M, exist_ok=True)
    F, S, J, feats = load(root)
    rng = np.random.default_rng(cfg["seed"])
    res = {}

    # =========================================================== 1. J&F
    jf = J.groupby(["model_name", "dataset_name"]).agg(J=("J", "mean"), F=("F", "mean"), JF=("JF", "mean"),
                                                      J_raw_per_object=("J_raw_per_object", "mean"),
                                                      n_objects=("JF", "size"), n_videos=("video_name", "nunique")).reset_index()
    jf["JandF_mean"] = (jf["J"] + jf["F"]) / 2
    jf.to_csv(os.path.join(M, "jf_summary.csv"), index=False)
    res["jf_paired_video_level"] = paired_by_video(J, "JF")

    # =========================================================== 2. memory contamination
    S["sel_type_spatial"] = S["is_selected"].astype(bool)
    S["sel_type_obj_ptr"] = S["is_selected_obj_ptr"].astype(bool)
    S["memory_ground_truth_iou"] = S["memory_ground_truth_iou"].astype(float)
    S["memory_gt_present"] = S["memory_gt_present"].astype(bool)
    subsets = {
        "all": lambda d: d,
        "excl_conditioning": lambda d: d[~d.is_conditioning_frame.astype(bool)],
        "excl_conditioning_and_forced": lambda d: d[~d.is_conditioning_frame.astype(bool) & ~d.is_recent_frame.astype(bool)],
    }
    rows, per_video = [], []
    for stype in ["spatial", "obj_ptr"]:
        sel = S[S[f"sel_type_{stype}"]]
        for sname, fsub in subsets.items():
            d0 = fsub(sel)
            for (m, ds), d in d0.groupby(["model_name", "dataset_name"]):
                present = d[d.memory_gt_present]
                ev = present[present.memory_ground_truth_iou.notna()]
                absent = d[~d.memory_gt_present]
                uniq = d.drop_duplicates(["video_name", "object_id", "memory_frame_index"])
                uev = uniq[uniq.memory_gt_present & uniq.memory_ground_truth_iou.notna()]
                for thr in L["contamination_sensitivity"]:
                    rows.append({"model_name": m, "dataset_name": ds, "selection_type": stype, "subset": sname,
                                 "threshold": thr, "n_selected_uses": len(d), "n_evaluable": len(ev),
                                 "n_low": int((ev.memory_ground_truth_iou < thr).sum()),
                                 "contamination_rate": float((ev.memory_ground_truth_iou < thr).mean()) if len(ev) else np.nan,
                                 "n_excluded_gt_absent": len(absent),
                                 "n_excluded_other": len(d) - len(ev) - len(absent),
                                 "absent_object_memory_use_rate": len(absent) / len(d) if len(d) else np.nan,
                                 "absent_object_memory_use_pred_nonempty": int((absent.memory_ground_truth_iou.isna()).sum()),
                                 "unique_selected_memories": len(uniq), "unique_evaluable": len(uev),
                                 "contamination_rate_unique": float((uev.memory_ground_truth_iou < thr).mean()) if len(uev) else np.nan,
                                 "selected_mean_gt_iou": float(ev.memory_ground_truth_iou.mean()) if len(ev) else np.nan})
                for thr in L["contamination_sensitivity"]:
                    for v, dv in ev.groupby("video_name"):
                        per_video.append({"model_name": m, "dataset_name": ds, "selection_type": stype, "subset": sname,
                                          "threshold": thr, "video_name": v,
                                          "contamination_rate": float((dv.memory_ground_truth_iou < thr).mean()),
                                          "selected_mean_gt_iou": float(dv.memory_ground_truth_iou.mean())})
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(M, "memory_contamination.csv"), index=False)
    CV = pd.DataFrame(per_video)
    CV.to_csv(os.path.join(M, "memory_contamination_per_video.csv"), index=False)
    res["contamination_paired_video_level"] = {}
    for (stype, sname, thr), g in CV.groupby(["selection_type", "subset", "threshold"]):
        for k, v in paired_by_video(g, "contamination_rate").items():
            res["contamination_paired_video_level"][f"{stype}|{sname}|thr{thr}|{k}"] = v

    # =========================================================== 2b. contamination persistence
    # how long a low-quality (GT IoU < thr) memory keeps being used once it is in the bank:
    # number of queries that selected it, and its max temporal distance when used.
    per = []
    selnc = S[S.sel_type_spatial & ~S.is_conditioning_frame.astype(bool) & S.memory_gt_present]
    for thr in L["contamination_sensitivity"]:
        low = selnc[selnc.memory_ground_truth_iou < thr]
        hi = selnc[selnc.memory_ground_truth_iou >= thr]
        for (m, ds), d in low.groupby(["model_name", "dataset_name"]):
            g = d.groupby(["video_name", "object_id", "memory_frame_index"]).agg(n_uses=("query_frame_index", "size"),
                                                                                max_age=("temporal_distance", "max"))
            h = hi[(hi.model_name == m) & (hi.dataset_name == ds)].groupby(
                ["video_name", "object_id", "memory_frame_index"]).agg(n_uses=("query_frame_index", "size"))
            pv = g.groupby("video_name").n_uses.mean()
            per.append({"model_name": m, "dataset_name": ds, "threshold": thr,
                        "n_unique_low_quality_memories_used": len(g),
                        "mean_uses_per_low_quality_memory": float(g.n_uses.mean()),
                        "max_uses_per_low_quality_memory": int(g.n_uses.max()),
                        "frac_low_quality_used_beyond_6_frames": float((g.max_age > 6).mean()),
                        "mean_uses_per_good_memory": float(h.n_uses.mean()) if len(h) else np.nan,
                        "video_mean_uses_low_quality": float(pv.mean()), "n_videos": int(len(pv))})
    pd.DataFrame(per).to_csv(os.path.join(M, "contamination_persistence.csv"), index=False)

    # =========================================================== 3. selection quality gain
    # per query: mean IoU(selected evaluable) - mean IoU(candidate evaluable); averaged per video
    gains = []
    Sv = S[S.memory_gt_present & S.memory_ground_truth_iou.notna()]
    for sname, fsub in subsets.items():
        d = fsub(Sv)
        q = d.groupby(OBJ + ["query_frame_index"])
        cand = q["memory_ground_truth_iou"].mean().rename("cand")
        selm = d[d.sel_type_spatial].groupby(OBJ + ["query_frame_index"])["memory_ground_truth_iou"].mean().rename("sel")
        qq = pd.concat([cand, selm], axis=1).dropna().reset_index()
        qq["gain"] = qq["sel"] - qq["cand"]
        pv = qq.groupby(["model_name", "dataset_name", "video_name"])[["sel", "cand", "gain"]].mean().reset_index()
        pv["subset"] = sname
        gains.append(pv)
    G = pd.concat(gains)
    G.to_csv(os.path.join(M, "selection_quality_gain_per_video.csv"), index=False)
    gs = []
    for (m, ds, sname), g in G.groupby(["model_name", "dataset_name", "subset"]):
        mu, lo, hi = bootstrap_ci(g["gain"].values, seed=cfg["seed"])
        gs.append({"model_name": m, "dataset_name": ds, "subset": sname, "n_videos": len(g),
                   "selected_mean_gt_iou": g["sel"].mean(), "candidate_mean_gt_iou": g["cand"].mean(),
                   "selection_quality_gain": mu, "gain_ci95_lo": lo, "gain_ci95_hi": hi})
    pd.DataFrame(gs).to_csv(os.path.join(M, "selection_quality_gain.csv"), index=False)

    # =========================================================== 4. contamination around failure / recovery
    st_col = "tracking_state"
    Fi = F.set_index(OBJ + ["frame_index"])
    fr_rows = []
    for thr in L["failure_iou_sensitivity"]:
        col = f"tracking_state_fail{thr}"
        state = Fi[col]
        onset = []
        for key, g in F.groupby(OBJ):
            g = g.sort_values("frame_index")
            s = g[col].values
            fidx = g["frame_index"].values
            for i in range(1, len(s)):
                if s[i] == "tracking_failure" and s[i - 1] != "tracking_failure":
                    onset.append((*key, fidx[i]))
        on = pd.DataFrame(onset, columns=OBJ + ["onset"])
        sel = S[S.sel_type_spatial & ~S.is_conditioning_frame.astype(bool)]
        sel = sel.merge(state.rename("query_state").reset_index().rename(columns={"frame_index": "query_frame_index"}),
                        on=OBJ + ["query_frame_index"], how="left")
        windows = {}
        if len(on):
            x = sel.merge(on, on=OBJ, how="inner")
            x["rel"] = x["query_frame_index"] - x["onset"]
            windows["pre_failure_q-5..q-1"] = x[(x.rel >= -5) & (x.rel <= -1)]
            windows["failure_onset_query"] = x[x.rel == 0]
        windows["during_failure"] = sel[sel.query_state == "tracking_failure"]
        windows["recovery"] = sel[sel.query_state.isin(["tracking_recovery", "partial_recovery"])]
        windows["normal_tracking"] = sel[sel.query_state == "normal_tracking"]
        for wname, w in windows.items():
            w = w.drop_duplicates(OBJ + ["query_frame_index", "memory_frame_index"])
            for (m, ds), d in w.groupby(["model_name", "dataset_name"]):
                ev = d[d.memory_gt_present & d.memory_ground_truth_iou.notna()]
                fr_rows.append({"failure_threshold": thr, "window": wname, "model_name": m, "dataset_name": ds,
                                "n_selected_uses": len(d), "n_evaluable": len(ev),
                                "n_queries": d.groupby(OBJ + ["query_frame_index"]).ngroups,
                                "n_objects": d.groupby(OBJ).ngroups,
                                "contamination_rate@0.3": float((ev.memory_ground_truth_iou < L["contamination_iou"]).mean()) if len(ev) else np.nan,
                                "selected_mean_gt_iou": float(ev.memory_ground_truth_iou.mean()) if len(ev) else np.nan})
    pd.DataFrame(fr_rows).to_csv(os.path.join(M, "contamination_failure_recovery.csv"), index=False)

    # =========================================================== 5. feature-space metrics & drift
    F["_row"] = np.arange(len(F))
    drift_rows = []
    fm_rows = []
    for k in FEATURES:
        X, valid = feats[k]["l2"], feats[k]["valid"]
        ref = np.full(len(F), np.nan)
        ref1 = np.full(len(F), np.nan)
        step = np.full(len(F), np.nan)
        for key, g in F.groupby(OBJ):
            g = g.sort_values("frame_index")
            r = g["_row"].values
            dc = drift_curves(X[r], valid[r])
            ref[r] = dc["reference"]
            step[r] = dc["stepwise"]
            # alternative reference: first valid *tracked* (non-conditioning) frame. The conditioning
            # frame's memory/pointer comes from the mask-input path and can sit far from tracked frames.
            nc_ = ~g["is_conditioning_frame"].astype(bool).values
            ref1[r] = drift_curves(X[r], valid[r] & nc_)["reference"]
        F[f"ref_drift_{k}"] = ref
        F[f"ref1_drift_{k}"] = ref1
        F[f"step_drift_{k}"] = step
    # selected-memory drift: mean cosine distance (selected non-cond spatial memories -> object's reference)
    rowmap = pd.Series(F["_row"].values, index=F["feature_id"]).to_dict()
    selS = S[S.sel_type_spatial & ~S.is_conditioning_frame.astype(bool)].copy()
    selS["mem_row"] = selS["memory_feature_id"].map(rowmap)
    for k in FEATURES:
        selS[f"mem_ref_drift_{k}"] = F[f"ref_drift_{k}"].values[selS["mem_row"].values.astype(int)]
    smd = selS.groupby(OBJ + ["query_frame_index"])[[f"mem_ref_drift_{k}" for k in FEATURES]].mean().reset_index()
    smd = smd.rename(columns={"query_frame_index": "frame_index", **{f"mem_ref_drift_{k}": f"selected_memory_drift_{k}" for k in FEATURES}})
    F = F.merge(smd, on=OBJ + ["frame_index"], how="left")
    keep = OBJ + ["frame_index", "ground_truth_iou", "gt_present", "is_conditioning_frame", "tracking_state",
                  "occlusion_proxy_label", "occlusion_phase_proxy"] + \
        [c for c in F.columns if c.startswith(("ref_drift_", "ref1_drift_", "step_drift_", "selected_memory_drift_"))]
    F[keep].to_csv(os.path.join(M, "drift_per_frame.csv.gz"), index=False)

    from sklearn.metrics import silhouette_score
    for k in FEATURES:
        X, valid = feats[k]["l2"], feats[k]["valid"]
        for (m, ds), g in F.groupby(["model_name", "dataset_name"]):
            g = g[valid[g["_row"].values]]
            r = g["_row"].values
            obj = (g["video_name"].astype(str) + "/" + g["object_id"].astype(str)).values
            # intra-object: mean cosine distance to the object's centroid-free pairwise mean
            intra, inter = [], []
            for (v,), gv in g.groupby(["video_name"]):
                cents = {}
                for o, go in gv.groupby("object_id"):
                    Z = X[go["_row"].values].astype(np.float64)
                    if len(Z) > 1:
                        sim = Z @ Z.T
                        n = len(Z)
                        intra.append(1 - (sim.sum() - n) / (n * (n - 1)))
                    cents[o] = Z
                ks = list(cents)
                for i in range(len(ks)):
                    for j in range(i + 1, len(ks)):
                        inter.append(1 - float((cents[ks[i]] @ cents[ks[j]].T).mean()))
            sil = np.nan
            if len(np.unique(obj)) > 1:
                n = min(len(r), 8000)
                idx = rng.choice(len(r), n, replace=False)
                if len(np.unique(obj[idx])) > 1:
                    sil = float(silhouette_score(X[r][idx], obj[idx], metric="cosine", random_state=cfg["seed"]))
            nc = ~g["is_conditioning_frame"].astype(bool)
            fm_rows.append({"model_name": m, "dataset_name": ds, "feature_type": k, "n_vectors": len(r),
                            "reference_cosine_similarity": float(1 - g.loc[nc, f"ref_drift_{k}"].mean()),
                            "reference_drift": float(g.loc[nc, f"ref_drift_{k}"].mean()),
                            "reference_drift_first_tracked_frame": float(g.loc[nc, f"ref1_drift_{k}"].mean()),
                            "stepwise_drift": float(g[f"step_drift_{k}"].mean()),
                            "selected_memory_drift": float(g[f"selected_memory_drift_{k}"].mean()),
                            "intra_object_distance": float(np.mean(intra)) if intra else np.nan,
                            "inter_object_distance_within_video": float(np.mean(inter)) if inter else np.nan,
                            "silhouette_object_identity_cosine": sil})
    FM = pd.DataFrame(fm_rows)
    FM.to_csv(os.path.join(M, "feature_metrics.csv"), index=False)
    # video-level paired drift comparisons
    res["drift_paired_video_level"] = {}
    for k in FEATURES:
        for metric in ["ref_drift", "ref1_drift", "step_drift", "selected_memory_drift"]:
            col = f"{metric}_{k}"
            d = F[~F.is_conditioning_frame.astype(bool)]
            for kk, v in paired_by_video(d, col).items():
                res["drift_paired_video_level"][f"{col}|{kk}"] = v

    # =========================================================== 6. drift vs GT IoU
    dr = []
    Fe = F[F.gt_present.astype(bool) & ~F.is_conditioning_frame.astype(bool)]
    for k in FEATURES:
        for (m, ds), g in Fe.groupby(["model_name", "dataset_name"]):
            for metric in ["ref_drift", "ref1_drift", "step_drift", "selected_memory_drift"]:
                c = corr(g[f"{metric}_{k}"], g["ground_truth_iou"])
                per_obj = []
                for _, go in g.groupby(OBJ):
                    cc = corr(go[f"{metric}_{k}"], go["ground_truth_iou"])["spearman_rho"]
                    if not np.isnan(cc):
                        per_obj.append(cc)
                pv = g.groupby("video_name")[[f"{metric}_{k}", "ground_truth_iou"]].mean()
                cv = corr(pv[f"{metric}_{k}"], pv["ground_truth_iou"])
                fail = g[g.tracking_state == "tracking_failure"][f"{metric}_{k}"]
                norm = g[g.tracking_state == "normal_tracking"][f"{metric}_{k}"]
                dr.append({"model_name": m, "dataset_name": ds, "feature_type": k, "drift": metric,
                           **{f"pooled_{a}": b for a, b in c.items()},
                           "per_object_spearman_median": float(np.median(per_obj)) if per_obj else np.nan,
                           "n_objects_with_corr": len(per_obj),
                           "video_level_spearman": cv["spearman_rho"], "video_level_n": cv["n"],
                           "mean_drift_failure_frames": float(fail.mean()) if len(fail) else np.nan,
                           "mean_drift_normal_frames": float(norm.mean()) if len(norm) else np.nan,
                           "n_failure_frames": len(fail)})
    pd.DataFrame(dr).to_csv(os.path.join(M, "drift_vs_gt_iou.csv"), index=False)

    # =========================================================== 7. score vs GT IoU
    sc = []
    cm = {}
    scores = ["mask_affinity_score", "object_score", "motion_score"]
    for (m, ds), g in Fe.groupby(["model_name", "dataset_name"]):
        for s in scores:
            c = corr(g[s], g["ground_truth_iou"])
            per_obj = [corr(go[s], go["ground_truth_iou"])["spearman_rho"] for _, go in g.groupby(OBJ)]
            per_obj = [p for p in per_obj if not np.isnan(p)]
            sc.append({"model_name": m, "dataset_name": ds, "score": s, **c,
                       "n_missing_score": int(g[s].isna().sum()),
                       "per_object_spearman_median": float(np.median(per_obj)) if per_obj else np.nan,
                       "n_objects_with_corr": len(per_obj)})
        cols = scores + ["ground_truth_iou"]
        cm[f"{m}|{ds}"] = {"pearson": g[cols].astype(float).corr("pearson").round(4).to_dict(),
                           "spearman": g[cols].astype(float).corr("spearman").round(4).to_dict(),
                           "n_pairwise": {a: {b: int((g[a].notna() & g[b].notna()).sum()) for b in cols} for a in cols}}
    pd.DataFrame(sc).to_csv(os.path.join(M, "score_vs_gt_iou.csv"), index=False)
    json.dump(cm, open(os.path.join(M, "score_correlation_matrix.json"), "w"), indent=1)

    # =========================================================== 8. selected vs non-selected candidates
    rows = []
    S["mem_row"] = S["memory_feature_id"].map(rowmap)
    qid = S["model_name"] + "|" + S["dataset_name"] + "|" + S["video_name"].astype(str) + "|" + S["object_id"].astype(str) + "|" + S["query_frame_index"].astype(str)
    S["query_row"] = qid.map(rowmap)
    nc = S[~S.is_conditioning_frame.astype(bool) & S.query_row.notna()]
    for k in ["maskmem_gap", "obj_ptr"]:
        X = feats[k]["l2"]
        a = X[nc["mem_row"].values.astype(int)]
        b = X[nc["query_row"].values.astype(int)]
        nc = nc.assign(**{f"cos_to_query_{k}": 1 - cosine_distance(a, b)})
    for (m, ds), g in nc.groupby(["model_name", "dataset_name"]):
        for flag, gg in g.groupby(g.is_selected.astype(bool)):
            ev = gg[gg.memory_gt_present & gg.memory_ground_truth_iou.notna()]
            rows.append({"model_name": m, "dataset_name": ds, "group": "selected" if flag else "non_selected",
                         "n_query_memory_pairs": len(gg), "n_evaluable": len(ev),
                         "mean_gt_iou": float(ev.memory_ground_truth_iou.mean()) if len(ev) else np.nan,
                         "median_gt_iou": float(ev.memory_ground_truth_iou.median()) if len(ev) else np.nan,
                         "frac_gt_iou_below_0.3": float((ev.memory_ground_truth_iou < 0.3).mean()) if len(ev) else np.nan,
                         "mean_cos_to_query_maskmem_gap": float(gg["cos_to_query_maskmem_gap"].mean()),
                         "mean_cos_to_query_obj_ptr": float(gg["cos_to_query_obj_ptr"].mean()),
                         "mean_temporal_distance": float(gg.temporal_distance.mean())})
    pd.DataFrame(rows).to_csv(os.path.join(M, "selected_vs_nonselected.csv"), index=False)
    # a compact sample of pair-level values for distribution plots
    samp = nc.sample(n=min(len(nc), 300000), random_state=cfg["seed"])
    samp[["model_name", "dataset_name", "video_name", "object_id", "query_frame_index", "memory_frame_index",
          "is_selected", "is_recent_frame", "temporal_distance", "memory_ground_truth_iou", "memory_gt_present",
          "cos_to_query_maskmem_gap", "cos_to_query_obj_ptr", "selection_reason"]].to_csv(
        os.path.join(M, "selected_vs_nonselected_pairs_sample.csv.gz"), index=False)

    # =========================================================== 9. SAMURAI score filter behaviour
    sam = S[(S.model_name == "samurai") & ~S.is_conditioning_frame.astype(bool) & S.sel_type_spatial]
    res["samurai_selection_reasons"] = {ds: g.selection_reason.value_counts().to_dict() for ds, g in sam.groupby("dataset_name")}
    allsam = S[(S.model_name == "samurai") & ~S.is_conditioning_frame.astype(bool)]
    res["samurai_filter_pass_rate_of_generated_memories"] = {
        ds: float(g.drop_duplicates(["video_name", "object_id", "memory_frame_index"]).score_filter_pass.astype(float).mean())
        for ds, g in allsam.groupby("dataset_name")}
    # does SAMURAI ever use a different spatial memory set than SAM2's recency window?
    diff = []
    for (ds,), g in S[S.sel_type_spatial].groupby(["dataset_name"]):
        sets = g.groupby(["model_name", "video_name", "object_id", "query_frame_index"])["memory_frame_index"].apply(lambda x: tuple(sorted(x)))
        sets = sets.unstack(0)
        if "samurai" in sets and "samurai_motion_only" in sets:
            both = sets[["samurai", "samurai_motion_only"]].dropna()
            diff.append({"dataset_name": ds, "n_queries": len(both),
                         "frac_queries_spatial_set_differs_samurai_vs_motion_only": float((both.samurai != both.samurai_motion_only).mean())})
        # SAMURAI vs its own counterfactual SAM2 window (same trajectory): non-recency memories used
        s2 = g[g.model_name == "samurai"]
        qn = s2.groupby(["video_name", "object_id", "query_frame_index"])
        nonwin = qn.apply(lambda x: bool((x.temporal_distance[~x.is_conditioning_frame.astype(bool)] > 6).any()))
        res.setdefault("samurai_queries_using_memory_older_than_6_frames", {})[ds] = float(nonwin.mean()) if len(nonwin) else np.nan
    res["memory_set_difference"] = diff

    # =========================================================== 10. empty masks & states
    em = F.groupby(["model_name", "dataset_name"]).agg(n=("is_empty_mask", "size"), n_empty=("is_empty_mask", "sum")).reset_index()
    em["empty_rate"] = em["n_empty"] / em["n"]
    em_gt = F.groupby(["model_name", "dataset_name", "gt_present"])["is_empty_mask"].mean().unstack().reset_index()
    em = em.merge(em_gt.rename(columns={False: "empty_rate_gt_absent", True: "empty_rate_gt_present"}), on=["model_name", "dataset_name"])
    em.to_csv(os.path.join(M, "empty_mask_frequency.csv"), index=False)
    stc = F.groupby(["model_name", "dataset_name"] + []).apply(
        lambda g: pd.Series({f"{c}:{s}": int(n) for c in [f"tracking_state_fail{t}" for t in L["failure_iou_sensitivity"]]
                             for s, n in g[c].value_counts().items()})).reset_index()
    stc.to_csv(os.path.join(M, "tracking_state_counts.csv"), index=False)
    occ = F.groupby(["model_name", "dataset_name", "occlusion_phase_proxy"]).size().unstack(fill_value=0).reset_index()
    occ.to_csv(os.path.join(M, "occlusion_phase_counts.csv"), index=False)

    json.dump(res, open(os.path.join(M, "summary_stats.json"), "w"), indent=1, default=float)
    print(jf.to_string())
    print(C[(C.threshold == 0.3) & (C.selection_type == "spatial")][["model_name", "dataset_name", "subset", "contamination_rate", "n_evaluable", "selected_mean_gt_iou"]].to_string())
    print(pd.DataFrame(gs).to_string())


if __name__ == "__main__":
    main()
