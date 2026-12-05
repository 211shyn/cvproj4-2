#!/usr/bin/env python
"""Paper figures from saved embeddings / metadata / metrics (no inference, no t-SNE fitting).

Every figure uses measured data only.  A figure that cannot be produced (missing data) is skipped
and the reason is written to figures/figure_status.json.
"""
import argparse, json, os, sys, traceback
import numpy as np
import pandas as pd
import yaml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(EXP))
sys.path.insert(0, EXP)
from utils.metrics import bootstrap_ci  # noqa: E402

# Okabe-Ito (colour-blind safe); model colours are fixed everywhere
MODEL_COLORS = {"sam2": "#0072B2", "sam2_objthr_m1": "#CC79A7", "samurai_motion_only": "#009E73", "samurai": "#D55E00"}
MODEL_LABEL = {"sam2": "SAM 2.1", "sam2_objthr_m1": "SAM 2.1 + obj-thr -1", "samurai": "SAMURAI",
               "samurai_motion_only": "SAMURAI motion-only"}
MODEL_MARK = {"sam2": "o", "sam2_objthr_m1": "v", "samurai": "^", "samurai_motion_only": "s"}
STATE_COLORS = {"normal_tracking": "#BBBBBB", "tracking_failure": "#E69F00", "partial_recovery": "#F0E442",
                "tracking_recovery": "#56B4E9", "gt_absent": "#CC79A7"}
PHASE_COLORS = {"normal": "#BBBBBB", "before_occlusion": "#56B4E9", "during_occlusion": "#E69F00",
                "after_occlusion": "#CC79A7"}
OBJ_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
FT_LABEL = {"maskmem_gap": "maskmem_features (GAP)", "maskmem_mgap": "maskmem_features (mask-guided)",
            "obj_ptr": "obj_ptr"}
DS_LABEL = {"davis2017": "DAVIS-2017 val", "mose": "MOSE train subset"}
OBJ = ["model_name", "dataset_name", "video_name", "object_id"]

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                     "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False})
STATUS = {}


def savefig(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(outdir, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    STATUS[name] = STATUS.get(name, "ok")


def emb_path(root, ds, ft, kind):
    E = os.path.join(root, "embeddings")
    c = [f for f in os.listdir(E) if f.startswith(f"{ds}__{ft}__{kind}") and f.endswith(".npz")]
    return os.path.join(E, sorted(c)[0]) if c else None


def load_emb(path, F):
    z = np.load(path)
    meta = json.load(open(path.replace(".npz", ".json")))
    sub = F.iloc[z["rows"]].copy()
    assert list(sub.feature_id) == list(z["feature_ids"])
    sub["x"], sub["y"] = z["coords"][:, 0], z["coords"][:, 1]
    return sub, meta


def lims(sub, pad=0.04):
    x0, x1 = sub.x.min(), sub.x.max()
    y0, y1 = sub.y.min(), sub.y.max()
    dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
    return (x0 - dx, x1 + dx), (y0 - dy, y1 + dy)


def tsne_axes(ax, xl, yl, title):
    ax.set_xlim(*xl); ax.set_ylim(*yl)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    ax.set_title(title)
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)


def models_in(df):
    return [m for m in MODEL_COLORS if m in set(df.model_name)]


def selection_stats(S):
    """Per memory feature: spatial selection frequency and selection rate within the 16-frame horizon."""
    nc = S[~S.is_conditioning_frame.astype(bool)]
    freq = nc[nc.is_selected.astype(bool)].groupby("memory_feature_id").size().rename("selection_frequency")
    hor = nc[nc.temporal_distance <= 16]
    rate = hor.groupby("memory_feature_id")["is_selected"].mean().rename("selection_rate")
    return pd.concat([freq, rate], axis=1).fillna({"selection_frequency": 0})


# =================================================================== figures
def fig01(root, F, S, out, ds, video_pref):
    ft = "maskmem_gap"
    p = None
    for v in video_pref:
        p = os.path.join(root, "embeddings", f"{ds}__{ft}__video_{v}.npz")
        if os.path.exists(p):
            break
        p = None
    if p is None:
        STATUS[f"01_selected_vs_nonselected_tsne_{ds}"] = "no per-video embedding"; return
    sub, meta = load_emb(p, F)
    v = meta["video"]
    sam = S[(S.model_name == "samurai") & (S.dataset_name == ds) & (S.video_name.astype(str) == v)]
    # query frame where SAMURAI deviates most from the recency window (largest max temporal distance)
    nc = sam[sam.is_selected.astype(bool) & ~sam.is_conditioning_frame.astype(bool)]
    if len(nc) == 0:
        STATUS[f"01_selected_vs_nonselected_tsne_{ds}"] = "no SAMURAI selections"; return
    td = nc.groupby(["object_id", "query_frame_index"]).temporal_distance.max()
    (oid, q) = td.idxmax() if td.max() > 6 else td.index[len(td) // 2]
    cand = sam[(sam.object_id == oid) & (sam.query_frame_index == q)]
    sub_s = sub[(sub.model_name == "samurai") & (sub.object_id == oid)]
    st = selection_stats(S[(S.dataset_name == ds)])
    fig, axs = plt.subplots(1, 5, figsize=(21, 4.2), gridspec_kw={"width_ratios": [1.15, 1, 1, 0.9, 0.9]})
    fig.subplots_adjust(wspace=0.5)
    xl, yl = lims(sub)
    ax = axs[0]
    ax.scatter(sub.x, sub.y, s=4, c="#E5E5E5", lw=0, label="other memories (all models)")
    c = sub_s.drop(columns=["is_conditioning_frame"]).merge(cand[["memory_feature_id", "is_selected", "is_conditioning_frame", "is_recent_frame", "selection_reason"]],
                    left_on="feature_id", right_on="memory_feature_id")
    nsel = c[~c.is_selected.astype(bool)]
    sel = c[c.is_selected.astype(bool) & ~c.is_conditioning_frame.astype(bool) & (c.selection_reason != "forced_recent")]
    forced = c[c.selection_reason == "forced_recent"]
    cond = c[c.is_conditioning_frame.astype(bool)]
    ax.scatter(nsel.x, nsel.y, s=16, c="#999999", marker="o", lw=0, label=f"non-selected candidate (n={len(nsel)})")
    ax.scatter(sel.x, sel.y, s=26, c=MODEL_COLORS["samurai"], marker="o", ec="white", lw=0.5, label=f"selected (score) (n={len(sel)})")
    ax.scatter(forced.x, forced.y, s=60, c=MODEL_COLORS["samurai"], marker="D", ec="black", lw=0.6, label="forced recent (t-1, failed filter)")
    ax.scatter(cond.x, cond.y, s=140, c="#F0E442", marker="*", ec="black", lw=0.6, label="conditioning frame")
    qq = sub_s[sub_s.frame_index == q]
    ax.scatter(qq.x, qq.y, s=90, c="black", marker="X", label=f"query frame {q}")
    tsne_axes(ax, xl, yl, f"(a) {v} obj {oid}: candidates of query {q}")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=2, frameon=False, fontsize=7)
    # (b),(c) dataset-level embedding, SAMURAI memories, coloured by selection frequency / rate
    pm = emb_path(root, ds, ft, "main")
    if pm:
        subm, _ = load_emb(pm, F)
        xlm, ylm = lims(subm)
        sm = subm[subm.model_name == "samurai"].merge(st, left_on="feature_id", right_index=True, how="left")
        for ax, col, ttl, cmap in [(axs[1], "selection_frequency", "(b) SAMURAI selection frequency", "viridis"),
                                   (axs[2], "selection_rate", "(c) SAMURAI selection rate (16-frame horizon)", "viridis")]:
            ax.scatter(subm.x, subm.y, s=2, c="#EEEEEE", lw=0)
            ok = sm[col].notna()
            o = np.argsort(sm[col].fillna(-1).values)
            scp = ax.scatter(sm.x.values[o], sm.y.values[o], s=3, c=sm[col].values[o], cmap=cmap, lw=0)
            plt.colorbar(scp, ax=ax, fraction=0.046, pad=0.02, label=col.replace("_", " "))
            tsne_axes(ax, xlm, ylm, ttl)
    # (d),(e) distributions over all SAMURAI query-memory pairs of the dataset
    pairs_p = os.path.join(root, "metrics", "selected_vs_nonselected_pairs_sample.csv.gz")
    if os.path.exists(pairs_p):
        P = pd.read_csv(pairs_p)
        P = P[(P.dataset_name == ds) & (P.model_name == "samurai") & (P.temporal_distance <= 16)]
        bins = np.linspace(0, 1, 26)
        for ax, col, ttl, b in [(axs[3], "memory_ground_truth_iou", "(d) GT IoU of candidates (Δt≤16)", bins),
                                (axs[4], "cos_to_query_maskmem_gap", "(e) cos sim. to query memory", 30)]:
            for flag, colr, lab in [(False, "#999999", "non-selected"), (True, MODEL_COLORS["samurai"], "selected")]:
                vals = P[P.is_selected.astype(bool) == flag][col].dropna()
                ax.hist(vals, bins=b, density=True, histtype="step", lw=2, color=colr, label=f"{lab} (n={len(vals)})")
            ax.set_title(ttl); ax.set_xlabel(col.replace("_", " ")); ax.set_ylabel("density"); ax.legend(frameon=False)
    fig.suptitle(f"Selected vs non-selected memories — SAMURAI, {DS_LABEL.get(ds, ds)}, {FT_LABEL[ft]}", y=1.03)
    savefig(fig, out, f"01_selected_vs_nonselected_tsne_{ds}")


def fig02(root, F, S, out, ds, ft):
    p = emb_path(root, ds, ft, "main")
    if not p:
        STATUS[f"02_sam2_vs_samurai_joint_tsne_{ds}_{ft}"] = "no embedding"; return
    sub, meta = load_emb(p, F)
    ms = models_in(sub)
    xl, yl = lims(sub)
    fig, axs = plt.subplots(1, 1 + len(ms), figsize=(4.2 * (1 + len(ms)), 4.2))
    ax = axs[0]
    rng = np.random.default_rng(0)
    o = rng.permutation(len(sub))
    ax.scatter(sub.x.values[o], sub.y.values[o], s=2, c=[MODEL_COLORS[m] for m in sub.model_name.values[o]], lw=0, alpha=0.6)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=MODEL_COLORS[m], label=MODEL_LABEL[m]) for m in ms], frameon=False, loc="best")
    tsne_axes(ax, xl, yl, "joint embedding (all models)")
    for ax, m in zip(axs[1:], ms):
        ax.scatter(sub.x, sub.y, s=1.5, c="#EEEEEE", lw=0)
        g = sub[sub.model_name == m]
        g = g.sort_values("ground_truth_iou", na_position="first")
        scp = ax.scatter(g.x, g.y, s=2.5, c=g.ground_truth_iou, cmap="viridis", vmin=0, vmax=1, lw=0)
        na = g[g.ground_truth_iou.isna()]
        ax.scatter(na.x, na.y, s=3, c="#CC79A7", lw=0, label="GT absent / undefined")
        tsne_axes(ax, xl, yl, f"{MODEL_LABEL[m]} (n={len(g)})")
    plt.colorbar(scp, ax=axs[-1], fraction=0.046, pad=0.02, label="GT IoU of memory frame")
    axs[-1].legend(frameon=False, loc="lower right", fontsize=7)
    fig.suptitle(f"Joint t-SNE, {DS_LABEL.get(ds, ds)}, {FT_LABEL[ft]} (perplexity {meta.get('perplexity_used', 30):.0f}, seed {meta.get('seed')}, "
                 f"{'paired subsample' if meta.get('subsampled') else 'all points'}; same axes in every panel)", y=1.03)
    savefig(fig, out, f"02_sam2_vs_samurai_joint_tsne_{ds}_{ft}")


def fig03(root, F, out, ds, video_pref, ft="maskmem_gap"):
    cand = [v for v in video_pref if os.path.exists(os.path.join(root, "embeddings", f"{ds}__{ft}__video_{v}.npz"))]
    if not cand:
        STATUS[f"03_object_identity_tsne_{ds}"] = "no per-video embedding"; return
    nobj = {v: F[(F.dataset_name == ds) & (F.video_name.astype(str) == v)].object_id.nunique() for v in cand}
    v = max(cand, key=lambda x: (min(nobj[x], 8), -cand.index(x)))
    sub, meta = load_emb(os.path.join(root, "embeddings", f"{ds}__{ft}__video_{v}.npz"), F)
    ms = models_in(sub)
    xl, yl = lims(sub)
    objs = sorted(sub.object_id.unique())[:8]
    fig, axs = plt.subplots(1, len(ms), figsize=(4.3 * len(ms), 4.2))
    for ax, m in zip(np.atleast_1d(axs), ms):
        ax.scatter(sub.x, sub.y, s=3, c="#EEEEEE", lw=0)
        for i, o in enumerate(objs):
            g = sub[(sub.model_name == m) & (sub.object_id == o)]
            ax.scatter(g.x, g.y, s=9, c=OBJ_COLORS[i], marker=MODEL_MARK[m], lw=0, label=f"object {o}")
        tsne_axes(ax, xl, yl, MODEL_LABEL[m])
    np.atleast_1d(axs)[-1].legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.suptitle(f"Object identity, {DS_LABEL.get(ds, ds)} / {v}, {FT_LABEL[ft]} (joint per-video t-SNE)", y=1.03)
    savefig(fig, out, f"03_object_identity_tsne_{ds}")


def pick_case(F, ds, video_pref):
    """Object (in preferred videos) with the largest |SAM2 - SAMURAI| mean GT IoU gap; else min IoU."""
    g = F[(F.dataset_name == ds) & F.video_name.astype(str).isin(video_pref) & ~F.is_conditioning_frame.astype(bool)]
    if g.empty:
        return None
    piv = g.groupby(["video_name", "object_id", "model_name"]).ground_truth_iou.mean().unstack()
    if "sam2" in piv and "samurai" in piv:
        d = (piv["sam2"] - piv["samurai"]).abs().dropna()
        if len(d) and d.max() > 0.02:
            return d.idxmax()
    return piv.min(axis=1).idxmin()


def fig04(root, F, out, ds, video_pref, ft="maskmem_gap"):
    case = pick_case(F, ds, video_pref)
    if case is None:
        STATUS[f"04_temporal_feature_trajectory_{ds}"] = "no case"; return
    v, oid = case
    p = os.path.join(root, "embeddings", f"{ds}__{ft}__video_{v}.npz")
    if not os.path.exists(p):
        STATUS[f"04_temporal_feature_trajectory_{ds}"] = "no per-video embedding"; return
    sub, _ = load_emb(p, F)
    ms = models_in(sub)
    xl, yl = lims(sub)
    fig, axs = plt.subplots(1, len(ms), figsize=(4.4 * len(ms), 4.2))
    for ax, m in zip(axs, ms):
        ax.scatter(sub.x, sub.y, s=3, c="#EEEEEE", lw=0)
        g = sub[(sub.model_name == m) & (sub.object_id == oid)].sort_values("frame_index")
        ax.plot(g.x, g.y, "-", c="#777777", lw=0.6, zorder=1)
        scp = ax.scatter(g.x, g.y, s=14, c=g.frame_index, cmap="viridis", marker=MODEL_MARK[m], lw=0, zorder=2)
        fl = g[g.tracking_state == "tracking_failure"]
        ax.scatter(fl.x, fl.y, s=40, facecolors="none", edgecolors="#E69F00", lw=1.0, zorder=3, label="tracking failure (IoU<0.3)")
        g0 = g.iloc[:1]
        ax.scatter(g0.x, g0.y, s=140, c="#F0E442", marker="*", ec="black", lw=0.6, zorder=4, label="frame 0 (reference)")
        tsne_axes(ax, xl, yl, MODEL_LABEL[m])
    plt.colorbar(scp, ax=axs[-1], fraction=0.046, pad=0.02, label="frame index")
    axs[0].legend(frameon=False, loc="best", fontsize=7)
    fig.suptitle(f"Temporal trajectory, {DS_LABEL.get(ds, ds)} / {v} / object {oid}, {FT_LABEL[ft]}", y=1.03)
    savefig(fig, out, f"04_temporal_feature_trajectory_{ds}")


def fig_state(root, F, out, ds, ft, col, palette, name, title):
    p = emb_path(root, ds, ft, "main")
    if not p:
        STATUS[name] = "no embedding"; return
    sub, _ = load_emb(p, F)
    ms = models_in(sub)
    xl, yl = lims(sub)
    fig, axs = plt.subplots(1, len(ms), figsize=(4.3 * len(ms), 4.2))
    counts = {}
    for ax, m in zip(axs, ms):
        ax.scatter(sub.x, sub.y, s=1.5, c="#F2F2F2", lw=0)
        g = sub[sub.model_name == m]
        for st, c in palette.items():
            h = g[g[col] == st]
            counts[(m, st)] = len(h)
            ax.scatter(h.x, h.y, s=2.5 if st.startswith("normal") else 6, c=c, lw=0, label=f"{st} ({len(h)})")
        tsne_axes(ax, xl, yl, MODEL_LABEL[m])
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.02), ncol=2, fontsize=6.5, markerscale=2)
    fig.suptitle(f"{title}, {DS_LABEL.get(ds, ds)}, {FT_LABEL[ft]}", y=1.03)
    savefig(fig, out, name)


def fig07(root, F, S, out, ds, ft, model):
    p = emb_path(root, ds, ft, "main")
    if not p:
        STATUS[f"07_memory_quality_score_tsne_{ds}_{model}"] = "no embedding"; return
    sub, _ = load_emb(p, F)
    st = selection_stats(S[S.dataset_name == ds])
    g = sub[sub.model_name == model].merge(st, left_on="feature_id", right_index=True, how="left")
    xl, yl = lims(sub)
    cols = [("mask_affinity_score", "mask affinity (pred. IoU)", "viridis"), ("object_score", "object score (logit)", "viridis"),
            ("motion_score", "motion score (KF IoU)", "viridis"), ("ground_truth_iou", "GT IoU (post hoc)", "viridis"),
            ("selection_frequency", "selection frequency", "viridis"), ("selection_rate", "selection rate (16-frame horizon)", "viridis")]
    fig, axs = plt.subplots(2, 3, figsize=(13.5, 8.4))
    for ax, (c, lab, cmap) in zip(axs.ravel(), cols):
        ax.scatter(sub.x, sub.y, s=1.5, c="#EEEEEE", lw=0)
        h = g[g[c].notna()].sort_values(c)
        if len(h) == 0:
            ax.text(0.5, 0.5, f"{lab}:\nnot provided by {MODEL_LABEL[model]}", ha="center", va="center", transform=ax.transAxes)
            tsne_axes(ax, xl, yl, lab); continue
        vmin, vmax = np.nanpercentile(h[c], [1, 99])
        scp = ax.scatter(h.x, h.y, s=2.5, c=h[c], cmap=cmap, vmin=vmin, vmax=vmax, lw=0)
        plt.colorbar(scp, ax=ax, fraction=0.046, pad=0.02)
        tsne_axes(ax, xl, yl, f"{lab} (n={len(h)}, missing={g[c].isna().sum()})")
    fig.suptitle(f"Memory quality scores on the joint embedding — {MODEL_LABEL[model]}, {DS_LABEL.get(ds, ds)}, {FT_LABEL[ft]}", y=1.0)
    savefig(fig, out, f"07_memory_quality_score_tsne_{ds}_{model}")


def event_aligned(D, F, col, event_col, kind, window=10):
    """Mean of `col` aligned to event onsets (relative frame -window..+window), per model."""
    rows = []
    for key, g in D.groupby(OBJ):
        g = g.sort_values("frame_index")
        ev = g[event_col].values
        fr = g.frame_index.values
        vals = g[col].values
        onsets = [i for i in range(1, len(ev)) if kind(ev[i]) and not kind(ev[i - 1])]
        for i in onsets:
            for j in range(max(0, i - window), min(len(ev), i + window + 1)):
                rows.append({"model_name": key[0], "video_name": key[2], "rel": fr[j] - fr[i], "val": vals[j]})
    return pd.DataFrame(rows)


def fig08(root, F, out, ds, video_pref, ft="maskmem_gap"):
    Dp = os.path.join(root, "metrics", "drift_per_frame.csv.gz")
    if not os.path.exists(Dp):
        STATUS[f"08_feature_drift_vs_gt_iou_{ds}"] = "no drift table"; return
    D = pd.read_csv(Dp)
    D = D[D.dataset_name == ds]
    case = pick_case(F, ds, video_pref)
    fig, axs = plt.subplots(2, 3, figsize=(14, 7.6))
    if case is not None:
        v, oid = case
        g = D[(D.video_name.astype(str) == str(v)) & (D.object_id == oid)]
        for ax, c, lab in [(axs[0, 0], f"ref_drift_{ft}", "reference drift 1-cos(z0,zt)"),
                           (axs[0, 1], f"step_drift_{ft}", "step-wise drift 1-cos(z(t-1),zt)"),
                           (axs[0, 2], f"selected_memory_drift_{ft}", "selected-memory drift (mean to z0)")]:
            for m in models_in(g):
                h = g[g.model_name == m].sort_values("frame_index")
                ax.plot(h.frame_index, h[c], c=MODEL_COLORS[m], lw=1.6, label=MODEL_LABEL[m])
            ax2 = ax.twinx() if False else None  # no dual axes; GT IoU is shown in its own panel
            ax.set_xlabel("frame index"); ax.set_ylabel(lab); ax.set_title(f"{v} / obj {oid}: {lab.split(' ')[0]} drift")
        h = g
        ax = axs[1, 0]
        for m in models_in(h):
            hh = h[h.model_name == m].sort_values("frame_index")
            ax.plot(hh.frame_index, hh.ground_truth_iou, c=MODEL_COLORS[m], lw=1.6, label=MODEL_LABEL[m])
        ax.axhline(0.3, c="#777777", ls=":", lw=1)
        ax.set_ylim(-0.02, 1.02); ax.set_xlabel("frame index"); ax.set_ylabel("GT IoU"); ax.set_title(f"{v} / obj {oid}: GT IoU (same time axis)")
        axs[0, 0].legend(frameon=False)
    # pooled scatter (hexbin-like) for SAMURAI vs SAM2
    ax = axs[1, 1]
    De = D[D.gt_present.astype(bool) & ~D.is_conditioning_frame.astype(bool)]
    from scipy.stats import spearmanr
    for m in models_in(De):
        h = De[De.model_name == m][[f"ref_drift_{ft}", "ground_truth_iou"]].dropna()
        if len(h) > 3000:
            h = h.sample(3000, random_state=0)
        rho = spearmanr(De[De.model_name == m][f"ref_drift_{ft}"], De[De.model_name == m]["ground_truth_iou"], nan_policy="omit")[0]
        ax.scatter(h[f"ref_drift_{ft}"], h.ground_truth_iou, s=3, c=MODEL_COLORS[m], alpha=0.35, lw=0, label=f"{MODEL_LABEL[m]} (ρ={rho:.2f})")
    ax.set_xlabel("reference drift"); ax.set_ylabel("GT IoU"); ax.set_title("drift vs GT IoU (all object-frames; ρ = Spearman, pooled)")
    ax.legend(frameon=False, markerscale=3)
    # failure-onset aligned drift
    ax = axs[1, 2]
    Fx = F[F.dataset_name == ds][OBJ + ["frame_index", "tracking_state"]]
    A = event_aligned(D.merge(Fx, on=OBJ + ["frame_index"], suffixes=("_d", "")), F, f"ref_drift_{ft}", "tracking_state",
                      lambda s: s == "tracking_failure")
    if len(A):
        for m in models_in(A):
            a = A[A.model_name == m].groupby("rel").val.agg(["mean", "sem", "size"])
            ax.plot(a.index, a["mean"], c=MODEL_COLORS[m], lw=1.6, label=f"{MODEL_LABEL[m]} (onsets={int(a.loc[0, 'size']) if 0 in a.index else 0})")
            ax.fill_between(a.index, a["mean"] - 1.96 * a["sem"], a["mean"] + 1.96 * a["sem"], color=MODEL_COLORS[m], alpha=0.15, lw=0)
        ax.axvline(0, c="#777777", ls=":")
        ax.legend(frameon=False)
    else:
        ax.text(0.5, 0.5, "no failure onsets", ha="center", transform=ax.transAxes)
    ax.set_xlabel("frames relative to failure onset (IoU<0.3)"); ax.set_ylabel("reference drift (mean ± 95% CI)")
    ax.set_title("failure-event-aligned drift")
    fig.suptitle(f"Feature drift and GT IoU, {DS_LABEL.get(ds, ds)}, {FT_LABEL[ft]}", y=1.0)
    fig.tight_layout()
    savefig(fig, out, f"08_feature_drift_vs_gt_iou_{ds}")
    # occlusion-aligned drift (separate figure, proxy labels)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (col, lab) in zip(axs, [(f"ref_drift_{ft}", "reference drift"), ("ground_truth_iou", "GT IoU")]):
        A = event_aligned(D, F, col, "occlusion_proxy_label", lambda s: s >= 1)
        if len(A):
            for m in models_in(A):
                a = A[A.model_name == m].groupby("rel").val.agg(["mean", "sem"])
                ax.plot(a.index, a["mean"], c=MODEL_COLORS[m], lw=1.6, label=MODEL_LABEL[m])
                ax.fill_between(a.index, a["mean"] - 1.96 * a["sem"], a["mean"] + 1.96 * a["sem"], color=MODEL_COLORS[m], alpha=0.15, lw=0)
            ax.axvline(0, c="#777777", ls=":")
        ax.set_xlabel("frames relative to occlusion-proxy onset"); ax.set_ylabel(lab + " (mean ± 95% CI)")
    axs[0].legend(frameon=False)
    fig.suptitle(f"Occlusion-event-aligned (PROXY label: GT-area drop / absence), {DS_LABEL.get(ds, ds)}, {FT_LABEL[ft]}", y=1.02)
    fig.tight_layout()
    savefig(fig, out, f"08b_occlusion_event_aligned_drift_{ds}")


def fig09(root, out, S):
    s = S[S.is_selected.astype(bool) & ~S.is_conditioning_frame.astype(bool) & S.memory_gt_present.astype(bool)]
    dss = sorted(s.dataset_name.unique())
    fig, axs = plt.subplots(1, len(dss), figsize=(5.2 * len(dss), 3.8), squeeze=False)
    for ax, ds in zip(axs[0], dss):
        g = s[s.dataset_name == ds]
        ms = models_in(g)
        data = [g[g.model_name == m].memory_ground_truth_iou.dropna().values for m in ms]
        parts = ax.violinplot(data, showmeans=False, showmedians=True, widths=0.8)
        for b, m in zip(parts["bodies"], ms):
            b.set_facecolor(MODEL_COLORS[m]); b.set_alpha(0.55); b.set_edgecolor("none")
        for k in ("cmedians", "cbars", "cmins", "cmaxes"):
            parts[k].set_color("#444444"); parts[k].set_linewidth(1)
        for i, (m, d) in enumerate(zip(ms, data), 1):
            ax.text(i, -0.12, f"mean {d.mean():.3f}\n<0.3: {np.mean(d < 0.3) * 100:.2f}%", ha="center", va="top", fontsize=7)
        ax.set_xticks(range(1, len(ms) + 1)); ax.set_xticklabels([MODEL_LABEL[m] for m in ms])
        ax.set_ylim(-0.3, 1.02); ax.set_ylabel("GT IoU of selected spatial memory")
        ax.set_title(f"{DS_LABEL.get(ds, ds)}: selected memories (excl. cond. frame; usage-weighted)")
    savefig(fig, out, "09_selected_memory_iou_distribution")


def fig10(root, out):
    C = pd.read_csv(os.path.join(root, "metrics", "memory_contamination_per_video.csv"))
    C = C[C.selection_type == "spatial"]
    dss = sorted(C.dataset_name.unique())
    subs = ["all", "excl_conditioning", "excl_conditioning_and_forced"]
    fig, axs = plt.subplots(len(dss), len(subs), figsize=(4.6 * len(subs), 3.4 * len(dss)), squeeze=False)
    for i, ds in enumerate(dss):
        for j, sb in enumerate(subs):
            ax = axs[i, j]
            g = C[(C.dataset_name == ds) & (C.subset == sb)]
            thrs = sorted(g.threshold.unique())
            ms = models_in(g)
            w = 0.8 / len(ms)
            for k, m in enumerate(ms):
                mu, lo, hi = [], [], []
                for t in thrs:
                    a, l, h = bootstrap_ci(g[(g.model_name == m) & (g.threshold == t)].contamination_rate.values)
                    mu.append(a * 100); lo.append((a - l) * 100); hi.append((h - a) * 100)
                x = np.arange(len(thrs)) + (k - (len(ms) - 1) / 2) * w
                ax.bar(x, mu, w * 0.9, color=MODEL_COLORS[m], label=MODEL_LABEL[m], yerr=[lo, hi], capsize=2, error_kw={"lw": 0.8})
            ax.set_xticks(range(len(thrs))); ax.set_xticklabels([f"IoU<{t}" for t in thrs])
            ax.set_ylabel("contamination rate (%)\nmean over videos ± 95% bootstrap CI")
            ax.set_title(f"{DS_LABEL.get(ds, ds)} — {sb.replace('_', ' ')}")
    axs[0, 0].legend(frameon=False)
    fig.tight_layout()
    savefig(fig, out, "10_memory_contamination_comparison")


def fig11(root, out, F):
    cmj = json.load(open(os.path.join(root, "metrics", "score_correlation_matrix.json")))
    keys = sorted(cmj)
    cols = ["mask_affinity_score", "object_score", "motion_score", "ground_truth_iou"]
    short = ["mask aff.", "obj. score", "motion", "GT IoU"]
    fig, axs = plt.subplots(2, len(keys), figsize=(3.6 * len(keys), 7), squeeze=False)
    for j, k in enumerate(keys):
        M = pd.DataFrame(cmj[k]["spearman"]).reindex(index=cols, columns=cols).astype(float)
        ax = axs[0, j]
        im = ax.imshow(M.values, cmap="RdBu_r", vmin=-1, vmax=1)
        for a in range(4):
            for b in range(4):
                v = M.values[a, b]
                ax.text(b, a, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if (not np.isnan(v) and abs(v) > 0.6) else "black")
        ax.set_xticks(range(4)); ax.set_xticklabels(short, rotation=45, ha="right"); ax.set_yticks(range(4)); ax.set_yticklabels(short)
        m, ds = k.split("|")
        ax.set_title(f"{MODEL_LABEL[m]}\n{DS_LABEL.get(ds, ds)} (Spearman)", fontsize=8)
        ax = axs[1, j]
        g = F[(F.model_name == m) & (F.dataset_name == ds) & F.gt_present.astype(bool) & ~F.is_conditioning_frame.astype(bool)]
        h = g[["mask_affinity_score", "ground_truth_iou"]].dropna()
        ax.hexbin(h.mask_affinity_score, h.ground_truth_iou, gridsize=30, cmap="Greys", bins="log", mincnt=1)
        ax.set_xlabel("mask affinity score (predicted IoU)"); ax.set_ylabel("GT IoU")
        ax.set_title(f"n={len(h)}", fontsize=8)
    plt.colorbar(im, ax=axs[0, -1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    savefig(fig, out, "11_score_correlation_matrix")
    # extra: each score vs GT IoU, SAMURAI only
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    g = F[(F.model_name == "samurai") & F.gt_present.astype(bool) & ~F.is_conditioning_frame.astype(bool)]
    for ax, c in zip(axs, ["mask_affinity_score", "object_score", "motion_score"]):
        h = g[[c, "ground_truth_iou"]].dropna()
        if len(h):
            ax.hexbin(h[c], h.ground_truth_iou, gridsize=30, cmap="Greys", bins="log", mincnt=1)
        ax.set_xlabel(c.replace("_", " ")); ax.set_ylabel("GT IoU"); ax.set_title(f"SAMURAI, all datasets (n={len(h)})")
    fig.tight_layout()
    savefig(fig, out, "11b_score_vs_gt_iou_scatter_samurai")


def fig12(root, F, out, ds, ds_cfg, video_pref, ft="maskmem_gap"):
    case = pick_case(F, ds, video_pref)
    if case is None:
        STATUS[f"12_tracking_failure_case_study_{ds}"] = "no case"; return
    v, oid = case
    g = F[(F.dataset_name == ds) & (F.video_name.astype(str) == str(v)) & (F.object_id == oid)]
    piv = g.pivot_table(index="frame_index", columns="model_name", values="ground_truth_iou")
    if "sam2" not in piv or "samurai" not in piv:
        STATUS[f"12_tracking_failure_case_study_{ds}"] = "missing model"; return
    d = (piv["sam2"] - piv["samurai"]).abs().fillna(0)
    t_star = int(d.idxmax())
    T = int(g.frame_index.max()) + 1
    frames = sorted(set([max(1, t_star - 8), t_star, min(T - 1, t_star + 8), min(T - 1, max(t_star + 1, T - 2))]))
    img_dir = os.path.join(ds_cfg["root"], ds_cfg["img_sub"], str(v))
    ann_dir = os.path.join(ds_cfg["root"], ds_cfg["ann_sub"], str(v))
    names = sorted(os.path.splitext(p)[0] for p in os.listdir(img_dir) if p.endswith(".jpg") and not p.startswith("."))
    cols = ["image", "GT", "sam2", "samurai"]
    fig, axs = plt.subplots(len(frames), 5, figsize=(17, 2.6 * len(frames)), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.05]})
    p = os.path.join(root, "embeddings", f"{ds}__{ft}__video_{v}.npz")
    sub = load_emb(p, F)[0] if os.path.exists(p) else None
    # crop to the union box of GT + both predictions over the shown frames (small objects stay visible)
    boxes = []
    for t in frames:
        ms_ = [np.array(Image.open(os.path.join(ann_dir, names[t] + ".png"))) == oid]
        for c in ("sam2", "samurai"):
            ms_.append(np.array(Image.open(os.path.join(root, "predictions", c, ds, str(v), names[t] + ".png"))) == oid)
        for mk in ms_:
            ys, xs = np.nonzero(mk)
            if len(ys):
                boxes.append((ys.min(), ys.max(), xs.min(), xs.max()))
    crop = None
    if boxes:
        b = np.array(boxes)
        y0, y1, x0, x1 = b[:, 0].min(), b[:, 1].max(), b[:, 2].min(), b[:, 3].max()
        cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
        half = max(y1 - y0, x1 - x0, 120) * 0.75
        crop = (cx - half * 16 / 9, cx + half * 16 / 9, cy + half, cy - half)
    for i, t in enumerate(frames):
        im = np.array(Image.open(os.path.join(img_dir, names[t] + ".jpg")).convert("RGB"))
        gt = np.array(Image.open(os.path.join(ann_dir, names[t] + ".png"))) == oid
        for j, c in enumerate(cols):
            ax = axs[i, j]
            ax.imshow(im)
            if c != "image":
                if c == "GT":
                    mk, col = gt, "#F0E442"
                else:
                    pr = np.array(Image.open(os.path.join(root, "predictions", c, ds, str(v), names[t] + ".png")))
                    mk, col = pr == oid, MODEL_COLORS[c]
                ov = np.zeros((*mk.shape, 4))
                rgb = matplotlib.colors.to_rgb(col)
                ov[mk] = (*rgb, 0.45)
                ax.imshow(ov)
                if mk.any():
                    ax.contour(mk.astype(float), levels=[0.5], colors=[col], linewidths=1.2)
                if c in ("sam2", "samurai"):
                    iou = piv.loc[t, c] if t in piv.index else np.nan
                    ax.set_title(f"{MODEL_LABEL[c]}  IoU={iou:.2f}", fontsize=8)
                else:
                    ax.set_title("GT", fontsize=8)
            else:
                ax.set_title(f"frame {t}", fontsize=8)
            if crop is not None:
                H_, W_ = im.shape[:2]
                ax.set_xlim(max(0, crop[0]), min(W_, crop[1])); ax.set_ylim(min(H_, crop[2]), max(0, crop[3]))
            ax.axis("off")
        ax = axs[i, 4]
        if sub is not None:
            xl, yl = lims(sub)
            ax.scatter(sub.x, sub.y, s=2, c="#EEEEEE", lw=0)
            for m in ("sam2", "samurai"):
                h = sub[(sub.model_name == m) & (sub.object_id == oid)].sort_values("frame_index")
                ax.plot(h.x, h.y, "-", c=MODEL_COLORS[m], lw=0.5, alpha=0.5)
                ht = h[h.frame_index == t]
                ax.scatter(ht.x, ht.y, s=80, c=MODEL_COLORS[m], marker=MODEL_MARK[m], ec="black", lw=0.6, label=MODEL_LABEL[m])
            tsne_axes(ax, xl, yl, f"feature position at frame {t}")
            ax.title.set_fontsize(8)
            if i == 0:
                ax.legend(frameon=False, fontsize=7)
    fig.suptitle(f"Failure case: {DS_LABEL.get(ds, ds)} / {v} / object {oid} (largest SAM2–SAMURAI IoU gap at frame {t_star}); images cropped to the object region; {FT_LABEL[ft]}", y=1.0)
    fig.tight_layout()
    savefig(fig, out, f"12_tracking_failure_case_study_{ds}")


def fig13(root, out):
    J = pd.read_csv(os.path.join(root, "metrics", "jf_all.csv"))
    C = pd.read_csv(os.path.join(root, "metrics", "memory_contamination_per_video.csv"))
    G = pd.read_csv(os.path.join(root, "metrics", "selection_quality_gain_per_video.csv"))
    dss = sorted(J.dataset_name.unique())
    panels = [("J&F (per-video mean)", lambda ds: J[J.dataset_name == ds].groupby(["model_name", "video_name"]).JF.mean().reset_index().rename(columns={"JF": "v"})),
              ("contamination @IoU<0.3, excl. cond. (%)", lambda ds: C[(C.dataset_name == ds) & (C.selection_type == "spatial") & (C.subset == "excl_conditioning") & (C.threshold == 0.3)].assign(v=lambda d: d.contamination_rate * 100)),
              ("selected-memory mean GT IoU, excl. cond.", lambda ds: G[(G.dataset_name == ds) & (G.subset == "excl_conditioning")].rename(columns={"sel": "v"})),
              ("selection quality gain, excl. cond.", lambda ds: G[(G.dataset_name == ds) & (G.subset == "excl_conditioning")].rename(columns={"gain": "v"}))]
    fig, axs = plt.subplots(len(dss), len(panels), figsize=(4.2 * len(panels), 3.4 * len(dss)), squeeze=False)
    for i, ds in enumerate(dss):
        for j, (lab, fn) in enumerate(panels):
            ax = axs[i, j]
            d = fn(ds)
            ms = models_in(d)
            for k, m in enumerate(ms):
                a, l, h = bootstrap_ci(d[d.model_name == m].v.values)
                ax.bar(k, a, 0.7, color=MODEL_COLORS[m], yerr=[[a - l], [h - a]], capsize=3)
                ax.text(k, a, f"{a:.3f}", ha="center", va="bottom", fontsize=7)
            ax.set_xticks(range(len(ms))); ax.set_xticklabels([MODEL_LABEL[m].replace("SAMURAI ", "SAMURAI\n") for m in ms], fontsize=7)
            ax.set_title(f"{DS_LABEL.get(ds, ds)}: {lab}", fontsize=8)
            if "J&F" in lab:
                lo = d.groupby("model_name").v.mean().min()
                ax.set_ylim(max(0, lo - 0.1), 1)
    fig.suptitle("Ablation: SAM 2.1 → + SAMURAI obj-score threshold (−1) → + Kalman mask selection (= SAMURAI motion-only) → + motion-aware memory selection (= SAMURAI); "
                 "error bars = 95% bootstrap CI over videos", y=1.01, fontsize=9)
    fig.tight_layout()
    savefig(fig, out, "13_ablation_comparison")


def fig_sensitivity(root, F, out, ds, ft):
    E = os.path.join(root, "embeddings")
    fs = sorted(f for f in os.listdir(E) if f.startswith(f"{ds}__{ft}__sens_") and f.endswith(".npz"))
    if not fs:
        STATUS[f"S1_tsne_sensitivity_{ds}_{ft}"] = "no sensitivity embeddings"; return
    metas = {f: json.load(open(os.path.join(E, f.replace(".npz", ".json")))) for f in fs}
    ps = sorted({m["perplexity"] for m in metas.values()})
    ss = sorted({m["seed"] for m in metas.values()})
    fig, axs = plt.subplots(len(ss), len(ps), figsize=(3.3 * len(ps), 3.3 * len(ss)), squeeze=False)
    for f, m in metas.items():
        i, j = ss.index(m["seed"]), ps.index(m["perplexity"])
        sub, _ = load_emb(os.path.join(E, f), F)
        o = np.random.default_rng(0).permutation(len(sub))
        ax = axs[i, j]
        ax.scatter(sub.x.values[o], sub.y.values[o], s=1.5, c=[MODEL_COLORS[x] for x in sub.model_name.values[o]], lw=0, alpha=0.6)
        xl, yl = lims(sub)
        tsne_axes(ax, xl, yl, f"perp {m['perplexity']}, seed {m['seed']}\ntrust.={m['trustworthiness_k10']:.3f}, KL={m['kl_divergence']:.2f}")
        ax.title.set_fontsize(7)
    axs[0, -1].legend(handles=[Line2D([], [], marker="o", ls="", color=MODEL_COLORS[m], label=MODEL_LABEL[m]) for m in MODEL_COLORS],
                      frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    fig.suptitle(f"t-SNE sensitivity, {DS_LABEL.get(ds, ds)}, {FT_LABEL[ft]} (paired subsample n={metas[fs[0]]['n_points']})", y=1.0)
    fig.tight_layout()
    savefig(fig, out, f"S1_tsne_sensitivity_{ds}_{ft}")


def fig10b(root, out, S, thr=0.3):
    """How many queries re-use each low-quality memory (GT IoU < thr), per model."""
    d = S[S.is_selected.astype(bool) & ~S.is_conditioning_frame.astype(bool) & S.memory_gt_present.astype(bool)]
    d = d[d.memory_ground_truth_iou < thr]
    dss = sorted(d.dataset_name.unique())
    fig, axs = plt.subplots(1, len(dss), figsize=(5.2 * len(dss), 3.6), squeeze=False)
    for ax, ds in zip(axs[0], dss):
        g = d[d.dataset_name == ds]
        mx = 1
        for m in models_in(g):
            u = g[g.model_name == m].groupby(["video_name", "object_id", "memory_frame_index"]).size()
            if len(u) == 0:
                continue
            mx = max(mx, u.max())
            vals, cnt = np.unique(u.values, return_counts=True)
            ax.step(vals, 1 - np.cumsum(cnt) / cnt.sum() + cnt / cnt.sum(), where="post", c=MODEL_COLORS[m], lw=1.8,
                    label=f"{MODEL_LABEL[m]} (n={len(u)}, max={u.max()})")
        ax.axvline(6, c="#777777", ls=":", lw=1)
        ax.set_yscale("log"); ax.set_xlabel("number of queries re-using the memory"); ax.set_ylabel("fraction of low-quality memories ≥ x")
        ax.set_title(f"{DS_LABEL.get(ds, ds)}: persistence of memories with GT IoU<{thr}")
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    savefig(fig, out, "10b_low_quality_memory_persistence")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output-root", default=None)
    args = ap.parse_args()
    os.chdir(REPO)
    cfg = yaml.safe_load(open(args.config))
    root = args.output_root or cfg["output_root"]
    out = os.path.join(root, "figures")
    F = pd.read_csv(os.path.join(root, "metadata", "frames_all.csv.gz"))
    S = pd.read_csv(os.path.join(root, "metadata", "selection_all.csv.gz"))
    S["memory_gt_present"] = S["memory_gt_present"].astype(bool)
    jobs = []
    for ds in sorted(F.dataset_name.unique()):
        dcfg = cfg["datasets"][ds]
        vf = dcfg.get("case_study_videos_file") or ""
        pref = [l.strip() for l in open(vf)] if vf and os.path.exists(vf) else sorted(F[F.dataset_name == ds].video_name.astype(str).unique())[:5]
        jobs += [(f"01_{ds}", lambda ds=ds, pref=pref: fig01(root, F, S, out, ds, pref))]
        for ft in ["maskmem_gap", "maskmem_mgap", "obj_ptr"]:
            jobs += [(f"02_{ds}_{ft}", lambda ds=ds, ft=ft: fig02(root, F, S, out, ds, ft)),
                     (f"S1_{ds}_{ft}", lambda ds=ds, ft=ft: fig_sensitivity(root, F, out, ds, ft))]
        jobs += [(f"03_{ds}", lambda ds=ds, pref=pref: fig03(root, F, out, ds, pref)),
                 (f"04_{ds}", lambda ds=ds, pref=pref: fig04(root, F, out, ds, pref)),
                 (f"05_{ds}", lambda ds=ds: fig_state(root, F, out, ds, "maskmem_gap", "tracking_state", STATE_COLORS,
                                                      f"05_tracking_failure_tsne_{ds}", "Tracking state (failure: GT IoU<0.3)")),
                 (f"05o_{ds}", lambda ds=ds: fig_state(root, F, out, ds, "obj_ptr", "tracking_state", STATE_COLORS,
                                                       f"05b_tracking_failure_tsne_objptr_{ds}", "Tracking state (failure: GT IoU<0.3)")),
                 (f"06_{ds}", lambda ds=ds: fig_state(root, F, out, ds, "maskmem_gap", "occlusion_phase_proxy", PHASE_COLORS,
                                                      f"06_occlusion_tsne_{ds}", "Occlusion phase (PROXY from GT area)")),
                 (f"07_{ds}", lambda ds=ds: fig07(root, F, S, out, ds, "maskmem_gap", "samurai")),
                 (f"07s_{ds}", lambda ds=ds: fig07(root, F, S, out, ds, "maskmem_gap", "sam2")),
                 (f"08_{ds}", lambda ds=ds, pref=pref: fig08(root, F, out, ds, pref)),
                 (f"12_{ds}", lambda ds=ds, pref=pref, dcfg=dcfg: fig12(root, F, out, ds, dcfg, pref))]
    jobs += [("09", lambda: fig09(root, out, S)), ("10", lambda: fig10(root, out)), ("10b", lambda: fig10b(root, out, S)), ("11", lambda: fig11(root, out, F)),
             ("13", lambda: fig13(root, out))]
    for name, fn in jobs:
        try:
            fn()
            print("ok", name, flush=True)
        except Exception as e:
            STATUS[name] = f"FAILED: {e!r}"
            print("FAIL", name, e)
            traceback.print_exc()
    json.dump(STATUS, open(os.path.join(out, "figure_status.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
