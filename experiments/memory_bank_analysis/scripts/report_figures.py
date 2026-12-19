"""Figures of the final report (static PNG, light mode).  Reads results/*/metrics and
results/report_cache (run report_analysis.py and report_qualitative.py first).

usage:  python scripts/report_figures.py --out /home/user/Desktop/GB_workspace/SAMURAI/docs/figures
"""
import argparse
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
R = os.path.join(EXP, "results")
C = os.path.join(R, "report_cache")

# ---- palette (reference categorical slots, light mode) and text inks
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
GRAY, LIGHT, TXT, TXT2, GRID = "#9a9a9a", "#d9d9d9", "#191919", "#666666", "#ececec"

for f in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "Noto Sans CJK JP", "font.size": 10, "axes.unicode_minus": False,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "bold",
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6,
})
OUT = None


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), facecolor="white")
    plt.close(fig)
    print("saved", name)


def metric(run, name):
    return pd.read_csv(os.path.join(R, run, "metrics", name))


def jf(run, pre):
    d = metric(run, f"{pre}_jf.csv")
    return {(r.model_name, r.dataset_name): r.JF for r in d.itertuples()}


def paired(run, pre):
    return metric(run, f"{pre}_jf_paired.csv")


def hbars(ax, labels, vals, colors, fmt="{:+.2f}", xlabel="", ref=0.0, pad=0.08):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=colors, height=0.62, edgecolor="white", linewidth=2)
    span = (max(max(vals), ref) - min(min(vals), ref)) or 1
    for yi, v in zip(y, vals):
        ax.text(v + (pad * span / 4 if v >= ref else -pad * span / 4), yi, fmt.format(v), va="center",
                ha="left" if v >= ref else "right", color=TXT, fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.axvline(ref, color="#7a7a7a", lw=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    lo, hi = min(min(vals), ref), max(max(vals), ref)
    ax.set_xlim(lo - 0.18 * span, hi + 0.22 * span)


# ======================================================================= diagrams
def box(ax, x, y, w, h, text, fc="#f4f7fb", ec="#9fb3c8", fs=9.5, bold=False, tc=TXT):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, p, q, color="#7a8a9a", style="-|>", lw=1.4, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.01, 0.42, 0.12, 0.16, "프레임 t\n이미지")
    box(ax, 0.17, 0.42, 0.13, 0.16, "이미지 인코더\n(Hiera-B+)")
    box(ax, 0.34, 0.42, 0.14, 0.16, "메모리 어텐션\n(메모리가 반영된\n이미지 feature)")
    box(ax, 0.52, 0.42, 0.13, 0.16, "마스크 디코더\n후보 3개 +\npredicted IoU 3개")
    box(ax, 0.69, 0.40, 0.14, 0.20, "② 마스크 후보 선택\nSAM 2: argmax IoU\nSAMURAI: α·KF IoU\n+ (1−α)·IoU", fc="#fff1e8", ec=ORANGE, bold=False)
    box(ax, 0.87, 0.42, 0.12, 0.16, "출력 마스크 t\n(평가 대상)")
    box(ax, 0.69, 0.08, 0.14, 0.16, "메모리 인코더\n(마스크 → 메모리,\nobj pointer)")
    box(ax, 0.325, 0.07, 0.17, 0.20, "① 메모리 선택\nSAM 2: 최근 6프레임\nSAMURAI: IoU·obj·KF\n필터 통과 6개", fc="#e9f2fc", ec=BLUE)
    box(ax, 0.52, 0.76, 0.13, 0.14, "Kalman filter\n(SAMURAI)\n박스 예측 → KF IoU", fc="#f2f2f2", ec="#b5b5b5")
    for p, q in [((0.13, 0.50), (0.17, 0.50)), ((0.30, 0.50), (0.34, 0.50)), ((0.48, 0.50), (0.52, 0.50)),
                 ((0.65, 0.50), (0.69, 0.50)), ((0.83, 0.50), (0.87, 0.50))]:
        arrow(ax, p, q)
    arrow(ax, (0.76, 0.40), (0.76, 0.24))
    arrow(ax, (0.69, 0.16), (0.48, 0.16))
    arrow(ax, (0.41, 0.26), (0.41, 0.42))
    arrow(ax, (0.65, 0.83), (0.74, 0.60), rad=-0.2)
    arrow(ax, (0.76, 0.60), (0.62, 0.76), rad=-0.2, ls="--", color="#b0b0b0")
    ax.text(0.41, 0.03, "다음 프레임 t+1이 쓸 메모리를 고름", ha="center", fontsize=8.5, color=TXT2)
    ax.text(0.76, 0.03, "고른 마스크가 메모리로 저장됨", ha="center", fontsize=8.5, color=TXT2)
    ax.text(0.80, 0.70, "고른 후보의 박스로\nKF 업데이트", ha="left", fontsize=8.5, color=TXT2)
    ax.text(0.5, 0.98, "SAM 2 / SAMURAI 한 프레임의 추적 루프와 이 연구가 건드린 두 결정 지점",
            ha="center", va="top", fontsize=12, fontweight="bold")
    save(fig, "fig01_pipeline.png")


def fig_roadmap():
    fig, ax = plt.subplots(figsize=(12, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.22, 0.95, "① 메모리 선택 갈래", ha="center", fontsize=12, fontweight="bold", color=BLUE)
    ax.text(0.78, 0.95, "② 마스크 후보 선택 갈래", ha="center", fontsize=12, fontweight="bold", color=ORANGE)
    L = [("1. 메모리 Oracle (GT로 거르기)", "상한 +1.4~2.4 J&F (MOSE)", "상한"),
         ("2. SAMURAI 임계값 sweep", "변화 없음 / 0.9 이상은 하락", "규칙"),
         ("3. Phase 0 신호 분석 (오프라인)", "object score가 최선, AUROC 0.78", "신호"),
         ("4. Object score 게이트 sweep", "최대 +0.3, 유의하지 않음", "규칙"),
         ("5. GT 없는 gate 1차", "−0.8 ~ −6.5 (q-1 제거가 원인)", "규칙"),
         ("6. gate 2차 (q-1 보호)", "상한 +0.56 중 +0.53, 유의하지 않음", "규칙")]
    Rr = [("7. 마스크 Oracle", "상한 +4.6~5.5 J&F (MOSE)", "상한"),
          ("7. 고정 α sweep", "0~0.25 동일, 그 이상 하락", "규칙"),
          ("7. 적응형 α 반사실", "상한의 29% (한 단계 기준)", "신호"),
          ("8. 학습 랭커 (25개 특징)", "검증 3% 회복, J&F 차이 없음", "학습"),
          ("8. 학습 랭커 + 외형 특징", "검증 2.6% 회복", "학습"),
          ("8. 실패 탐지 진단", "AUROC 0.91, precision 약 20%", "신호")]
    kind_c = {"상한": "#e9f2fc", "규칙": "#f4f4f4", "신호": "#eaf8f4", "학습": "#fff1e8"}
    for col, items, x0 in [(BLUE, L, 0.03), (ORANGE, Rr, 0.53)]:
        for i, (t, r, k) in enumerate(items):
            y = 0.80 - i * 0.135
            box(ax, x0, y, 0.44, 0.10, "", fc=kind_c[k], ec=col)
            ax.text(x0 + 0.015, y + 0.066, t, fontsize=10, fontweight="bold", va="center")
            ax.text(x0 + 0.015, y + 0.030, r, fontsize=9.2, color=TXT2, va="center")
            ax.text(x0 + 0.425, y + 0.05, k, fontsize=8.5, color=TXT2, va="center", ha="right")
            if i:
                arrow(ax, (x0 + 0.22, y + 0.135), (x0 + 0.22, y + 0.10), color=col)
    arrow(ax, (0.44, 0.945), (0.56, 0.945), color="#7a7a7a")
    ax.text(0.50, 0.985, "메모리 쪽 상한이 작다 → 마스크 쪽으로 전환", ha="center", fontsize=8.8, color=TXT2)
    for i, (k, c) in enumerate(kind_c.items()):
        ax.add_patch(FancyBboxPatch((0.18 + i * 0.17, 0.005), 0.02, 0.025, boxstyle="round,pad=0.002", fc=c, ec="#aaa"))
        ax.text(0.205 + i * 0.17, 0.017, {"상한": "상한 측정(GT 사용)", "규칙": "규칙·임계값", "신호": "신호 분석",
                                          "학습": "학습 기반"}[k], fontsize=8.5, va="center")
    save(fig, "fig02_roadmap.png")


# ======================================================================= headline
def fig_headroom():
    mo = jf("mask_oracle_full", "maskoracle")
    orc = jf("oracle_full", "oracle")
    g2 = jf("gated_memsel_pr_full", "gatedpr")
    og = jf("objscore_sweep_full", "objgate")
    rk = jf("mask_ranker_eval", "ranker")
    s, so = mo[("sam2", "mose")], mo[("samurai_objthr0", "mose")]
    items = [
        ("메모리 Oracle (sam2, τ=0.5, backfill)", orc[("oracle_sam2_t05", "mose")] - s, "ub", "mem"),
        ("메모리 Oracle (sam2, no-backfill)", jf("gated_memsel_full", "gated")[("oracle_sam2_t05_nobf", "mose")] - s, "ub", "mem"),
        ("메모리 Oracle + q-1 보호", g2[("oracle_sam2_t05_nobf_pr", "mose")] - s, "ub", "mem"),
        ("최선 GT-free 게이트 (obj4+backfill, q-1 보호)", g2[("gate_sam2_obj4_bf_pr", "mose")] - s, "ach", "mem"),
        ("Object score 게이트 4 (SAMURAI 대비)", og[("objgate_4", "mose")] - so, "ach", "mem"),
        ("마스크 Oracle (sam2)", mo[("maskoracle_sam2", "mose")] - s, "ub", "mask"),
        ("마스크 Oracle (SAMURAI)", mo[("maskoracle_samurai", "mose")] - so, "ub", "mask"),
        ("최선 고정 α (α=0.1, SAMURAI 대비)", mo[("kfw_010", "mose")] - so, "ach", "mask"),
        ("학습 랭커 r0 (sam2 대비)", rk[("ranker_sam2_r0", "mose")] - s, "ach", "mask"),
        ("학습 랭커 r0 (SAMURAI 대비)", rk[("ranker_samurai_r0", "mose")] - so, "ach", "mask"),
    ]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    cols = [(BLUE if g == "mem" else ORANGE) if k == "ub" else ("#a9c9ee" if g == "mem" else "#f8bf9f") for _, _, k, g in items]
    hbars(ax, [i[0] for i in items], [i[1] for i in items], cols, xlabel="MOSE J&F 변화 (점, 객체 평균, 해당 기준선 대비)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="메모리 선택: GT 상한"), Patch(color="#a9c9ee", label="메모리 선택: GT 없이 얻은 것"),
                       Patch(color=ORANGE, label="마스크 선택: GT 상한"), Patch(color="#f8bf9f", label="마스크 선택: GT 없이 얻은 것")],
              loc="lower right", fontsize=8.5)
    ax.set_title("상한(진한 색) 대비 GT 없이 실제로 얻은 개선(연한 색) — MOSE 150개 비디오")
    save(fig, "fig03_headroom_summary.png")


# ======================================================================= memory side
def fig_memory_oracle():
    o = jf("oracle_full", "oracle")
    g = jf("gated_memsel_full", "gated")
    g2 = jf("gated_memsel_pr_full", "gatedpr")
    rows = [("sam2 (기준)", "sam2", o, GRAY), ("samurai 원본 (obj thr −1)", "samurai", o, GRAY),
            ("samurai_objthr0 (기준)", "samurai_objthr0", o, GRAY),
            ("Oracle sam2 τ=0.1", "oracle_sam2_t01", o, BLUE), ("Oracle sam2 τ=0.3", "oracle_sam2_t03", o, BLUE),
            ("Oracle sam2 τ=0.5", "oracle_sam2_t05", o, BLUE), ("Oracle sam2 τ=0.5 no-backfill", "oracle_sam2_t05_nobf", g, BLUE),
            ("Oracle sam2 no-bf + q-1 보호", "oracle_sam2_t05_nobf_pr", g2, BLUE),
            ("Oracle samurai τ=0.5", "oracle_samurai_t05", o, AQUA), ("Oracle samurai_objthr0 τ=0.5", "oracle_samurai_objthr0_t05", o, AQUA),
            ("Oracle samurai τ=0.5 + obj_ptr", "oracle_samurai_t05_ptr", o, AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, ds, name in zip(axes, ["mose", "davis2017"], ["MOSE (150 비디오)", "DAVIS 2017 val (30 비디오)"]):
        vals = [d[(m, ds)] for _, m, d, _ in rows]
        y = np.arange(len(rows))[::-1]
        ax.barh(y, vals, color=[c for *_, c in rows], height=0.62, edgecolor="white", linewidth=2)
        lo = min(vals) - 1.5
        for yi, v in zip(y, vals):
            ax.text(v + 0.1, yi, f"{v:.2f}", va="center", fontsize=8.5)
        ax.set_xlim(lo, max(vals) + 1.2)
        ax.axvline(d0 := o[("sam2", ds)], color="#7a7a7a", lw=1, ls="--")
        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows])
        ax.grid(axis="y", visible=False)
        ax.set_title(name)
        ax.set_xlabel("J&F (%)")
    save(fig, "fig04_memory_oracle.png")


def fig_threshold():
    d = jf("threshold_sweep_full", "sweep")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, pre, xs, lab, dflt in [(axes[0], "memiou", [0, .3, .5, .7, .8, .9, .95], "memory_bank_iou_threshold", .5),
                                   (axes[1], "stable", [0, .1, .3, .5, .7, .8, .9], "stable_ious_threshold", .3)]:
        for ds, c, nm in [("mose", BLUE, "MOSE"), ("davis2017", ORANGE, "DAVIS")]:
            base = d[("samurai", ds)]
            ys = []
            for x in xs:
                if x == dflt:
                    ys.append(0.0)
                else:
                    key = f"{pre}_{str(x).replace('.', '').replace('00', '00') if x != 0 else '00'}"
                    key = {0: f"{pre}_00", .1: f"{pre}_01", .3: f"{pre}_03", .5: f"{pre}_05", .7: f"{pre}_07",
                           .8: f"{pre}_08", .9: f"{pre}_09", .95: f"{pre}_095"}[x]
                    ys.append(d[(key, ds)] - base)
            ax.plot(xs, ys, "-o", color=c, label=nm, markeredgecolor="white", markeredgewidth=1.5)
            ax.annotate(nm, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
        ax.axvline(dflt, color="#b0b0b0", ls="--", lw=1)
        ax.text(dflt, ax.get_ylim()[1] if False else 1.1, " 기본값", fontsize=8.5, color=TXT2)
        ax.axhline(0, color="#7a7a7a", lw=1)
        ax.set_xlabel(lab)
        ax.set_title(f"{lab} 변경")
    axes[0].set_ylabel("SAMURAI 원본 대비 J&F 변화 (점)")
    axes[0].set_ylim(-2.8, 1.4)
    save(fig, "fig05_threshold_sweep.png")


def fig_phase0():
    s = pd.read_csv(os.path.join(R, "feature_signal", "signal_metrics.csv"))
    s = s[(s.model == "samurai_objthr0") & (s.dataset == "mose") & (s.population == "pass") & (s.label == "cat")]
    names = {"mask_affinity_score": "predicted IoU (SAMURAI 필터 신호)", "object_score": "object score",
             "motion_score": "KF score (motion)", "anchor_mgap": "anchor MGAP (조건 프레임과 유사도)",
             "proto_mgap": "proto MGAP (신뢰 프레임 EMA)", "prev_mgap": "prev MGAP (직전 프레임)",
             "anchor_ptr": "anchor obj_ptr", "lr_base": "로지스틱: 점수 3개",
             "lr_feat": "로지스틱: 점수 + feature", "lr_obj_anchor": "로지스틱: obj + anchor"}
    s = s[s.signal.isin(names)].set_index("signal").loc[list(names)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    cols = [ORANGE if k in ("mask_affinity_score",) else (BLUE if k.startswith("lr") else AQUA) for k in s.index]
    hbars(axes[0], [names[k] for k in s.index], s.auroc.values, cols, fmt="{:.2f}", xlabel="AUROC", ref=0.5)
    axes[0].set_xlim(0.35, 0.95)
    axes[0].set_title("치명적 메모리(GT IoU<0.1 등) 구별력")
    y = np.arange(len(s))[::-1]
    axes[1].barh(y, s.rec_fpr05.values * 100, color=cols, height=0.62, edgecolor="white", linewidth=2)
    for yi, v in zip(y, s.rec_fpr05.values * 100):
        axes[1].text(v + 0.8, yi, f"{v:.0f}%", va="center", fontsize=9)
    axes[1].set_xlim(0, 50)
    axes[1].grid(axis="y", visible=False)
    axes[1].set_xlabel("좋은 프레임 5%를 잘못 버릴 때 잡아내는 치명적 프레임 비율 (%)")
    axes[1].set_title("실전 운영점에서의 회수율")
    save(fig, "fig06_phase0_signals.png")


def fig_objgate():
    d = jf("objscore_sweep_full", "objgate")
    c = metric("objscore_sweep_full", "objgate_contamination.csv")
    c = c[c.dataset_name == "mose"].set_index("model_name")
    xs = [0, 1, 2, 3, 4, 5, 6]
    keys = ["samurai_objthr0"] + [f"objgate_{i}" for i in xs[1:]]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(xs, [d[(k, "mose")] - d[("samurai_objthr0", "mose")] for k in keys], "-o", color=BLUE, label="MOSE",
                 markeredgecolor="white", markeredgewidth=1.5)
    axes[0].plot(xs, [d[(k, "davis2017")] - d[("samurai_objthr0", "davis2017")] for k in keys], "-o", color=ORANGE,
                 label="DAVIS", markeredgecolor="white", markeredgewidth=1.5)
    axes[0].axhline(0, color="#7a7a7a", lw=1)
    axes[0].set_title("J&F 변화 (objthr0 대비, 점)")
    axes[0].legend(fontsize=9)
    axes[1].plot(xs, [c.loc[k, "contam_iou_lt_0.1"] * 100 for k in keys], "-o", color=AQUA, markeredgecolor="white", markeredgewidth=1.5)
    axes[1].set_title("치명적 오염: 사용 메모리 중 GT IoU<0.1 (%)")
    axes[2].plot(xs, [c.loc[k, "mean_memory_age"] for k in keys], "-o", color=VIOLET, markeredgecolor="white", markeredgewidth=1.5)
    axes[2].set_title("사용 메모리의 평균 나이 (프레임)")
    for ax in axes:
        ax.set_xlabel("memory_bank_obj_score_threshold")
        ax.set_xticks(xs)
    fig.suptitle("Object score 문턱을 올리면: 오염은 줄지만 메모리가 오래돼 J&F는 그대로 (MOSE)", y=1.03, fontweight="bold")
    save(fig, "fig07_objgate_sweep.png")


def fig_gated():
    p1 = paired("gated_memsel_full", "gated")
    p2 = paired("gated_memsel_pr_full", "gatedpr")
    pairs = [("obj 2", "gate_sam2_obj2", "gate_sam2_obj2_pr"), ("obj 4", "gate_sam2_obj4", "gate_sam2_obj4_pr"),
             ("obj 4 + backfill", "gate_sam2_obj4_bf", "gate_sam2_obj4_bf_pr"),
             ("anchor 0.4", "gate_sam2_anchor04", "gate_sam2_anchor04_pr"),
             ("SAMURAI 규칙 + obj 4", "gate_samurai_obj4", "gate_samurai_obj4_pr"),
             ("SAMURAI 규칙 + obj 4 + bf", "gate_samurai_obj4_bf", "gate_samurai_obj4_bf_pr"),
             ("Oracle (no-backfill)", "oracle_sam2_t05_nobf", "oracle_sam2_t05_nobf_pr")]

    def get(p, m):
        r = p[(p.dataset_name == "mose") & (p.baseline == "sam2") & (p.model_name == m)]
        return float(r.mean_diff.iloc[0]), float(r.ci95_lo.iloc[0]), float(r.ci95_hi.iloc[0])

    fig, ax = plt.subplots(figsize=(10.5, 5))
    y = np.arange(len(pairs))[::-1] * 1.0
    for off, p, col, lab in [(0.18, p1, "#f8bf9f", "1차: q-1도 제거 가능"), (-0.18, p2, BLUE, "2차: q-1 항상 유지")]:
        v = [get(p, a if p is p1 else b) for _, a, b in pairs]
        m = np.array([t[0] for t in v])
        ax.barh(y + off, m, height=0.34, color=col, edgecolor="white", linewidth=1.5, label=lab)
        ax.errorbar(m, y + off, xerr=[m - np.array([t[1] for t in v]), np.array([t[2] for t in v]) - m],
                    fmt="none", ecolor="#555", elinewidth=1, capsize=2)
        lo_, hi_ = np.array([t[1] for t in v]), np.array([t[2] for t in v])
        for yi, mi, l_, h_ in zip(y + off, m, lo_, hi_):
            ax.text(h_ + 0.15 if mi >= 0 else l_ - 0.15, yi, f"{mi:+.2f}", va="center", ha="left" if mi >= 0 else "right", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels([p[0] for p in pairs])
    ax.axvline(0, color="#7a7a7a", lw=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("sam2 대비 비디오 단위 J&F 차이 (점), 오차막대 = bootstrap 95% CI")
    ax.legend(loc="lower left", fontsize=9)
    ax.set_xlim(-9.5, 4)
    ax.set_title("GT 없는 gate: q-1을 지키느냐가 결과를 뒤집음 (MOSE)")
    save(fig, "fig08_gated_r1_r2.png")


# ======================================================================= mask side
def fig_alpha():
    d = jf("mask_oracle_full", "maskoracle")
    xs = [0, .1, .25, .5, .75, 1.0]
    keys = {0: "kfw_000", .1: "kfw_010", .25: "samurai_objthr0", .5: "kfw_050", .75: "kfw_075", 1.0: "kfw_100"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, ds, nm in [(axes[0], "mose", "MOSE"), (axes[1], "davis2017", "DAVIS 2017 val")]:
        ys = [d[(keys[x], ds)] for x in xs]
        ax.plot(xs, ys, "-o", color=BLUE, markeredgecolor="white", markeredgewidth=1.5)
        for x, yv in zip(xs, ys):
            ax.annotate(f"{yv:.2f}", (x, yv), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.5)
        for k, c, lab in [("maskoracle_samurai", ORANGE, "마스크 Oracle (SAMURAI)"), ("sam2", GRAY, "sam2 (α 없음)")]:
            ax.axhline(d[(k, ds)], color=c, ls="--", lw=1.5)
            ax.text(1.02, d[(k, ds)], f"{lab} {d[(k, ds)]:.2f}", va="center", fontsize=8.5, color=TXT,
                    transform=ax.get_yaxis_transform())
        ax.axvline(0.25, color="#c8c8c8", lw=1)
        ax.text(0.26, min(ys) + 0.2, "b+ 기본 α=0.25", fontsize=8.5, color=TXT2)
        ax.set_xlabel("kf_score_weight α  (0 = predicted IoU만, 1 = KF 모션만)")
        ax.set_ylabel("J&F (%)")
        ax.set_title(nm)
    fig.subplots_adjust(wspace=0.55)
    save(fig, "fig09_mask_alpha_sweep.png")


def fig_stage():
    s = metric("mask_oracle_full", "mask_choice_stage_stats.csv")
    s = s[(s.model_name == "samurai_objthr0") & (s.dataset_name == "mose")].set_index("stage").loc[["init", "warmup", "stable"]]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    lab = ["init\n(KF 초기화)", "warmup\n(KF 불안정)", "stable\n(α 가중합 사용)"]
    for ax, col, title, scale, fmt in [(axes[0], "share_of_frames", "프레임 비율 (%)", 100, "{:.0f}%"),
                                       (axes[1], "share_spread_gt_0.3", "후보 간 GT IoU 차이 > 0.3인 프레임 (%)", 100, "{:.0f}%"),
                                       (axes[2], "mean_regret", "평균 regret (최선 GT IoU − 고른 후보 GT IoU)", 1, "{:.3f}")]:
        v = s[col].values * scale
        ax.bar(lab, v, color=[GRAY, ORANGE, BLUE], width=0.6, edgecolor="white", linewidth=2)
        for i, vi in enumerate(v):
            ax.text(i, vi, fmt.format(vi), ha="center", va="bottom", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", visible=False)
    fig.suptitle("SAMURAI(objthr0) 마스크 선택 단계별 통계 — MOSE", y=1.03, fontweight="bold")
    save(fig, "fig10_mask_stage_stats.png")


def fig_counterfactual():
    t = metric("mask_oracle_full", "mask_alpha_counterfactual_top.csv").set_index("dataset_name")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, ds, nm in [(axes[0], "mose", "MOSE (KF 안정 프레임 13,435개)"), (axes[1], "davis2017", "DAVIS (2,853개)")]:
        r = t.loc[ds]
        v = [r.default_mean_gt, r.adaptive_alpha_oracle_mean_gt, r.full_mask_oracle_mean_gt]
        labs = ["기본 α=0.25", "프레임마다 최적 α\n(적응형 α 상한)", "아무 후보나\n(마스크 Oracle)"]
        ax.bar(labs, v, color=[GRAY, AQUA, ORANGE], width=0.6, edgecolor="white", linewidth=2)
        for i, vi in enumerate(v):
            ax.text(i, vi, f"{vi:.4f}", ha="center", va="bottom", fontsize=9)
        share = (v[1] - v[0]) / (v[2] - v[0])
        ax.set_ylim(v[0] - 0.02, v[2] + 0.012)
        ax.set_title(f"{nm}\n적응형 α가 얻는 몫 = Oracle 이득의 {share * 100:.0f}%", fontsize=10)
        ax.set_ylabel("고른 후보의 평균 GT IoU")
        ax.grid(axis="x", visible=False)
    save(fig, "fig11_alpha_counterfactual.png")


def fig_per_video():
    V = pd.read_csv(os.path.join(C, "per_video_jf.csv"))
    V = V[V.dataset_name == "mose"]

    def piv(run):
        return V[V.run == run].pivot(index="video_name", columns="model_name", values="JF")

    a = piv("mask_oracle_full")
    b = piv("mask_ranker_eval")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharex=True, sharey=True)
    for ax, P, base, m, title in [(axes[0], a, "samurai_objthr0", "maskoracle_samurai", "마스크 Oracle (SAMURAI)"),
                                  (axes[1], b, "samurai_objthr0", "ranker_samurai_r0", "학습 랭커 r0 (SAMURAI)"),
                                  (axes[2], b, "sam2", "ranker_sam2_r0", "학습 랭커 r0 (sam2)")]:
        x, y = P[base].values, P[m].values
        up, dn = (y > x + 1e-6).sum(), (y < x - 1e-6).sum()
        ax.scatter(x, y, s=16, color=np.where(y >= x, BLUE, ORANGE), alpha=0.75, edgecolor="white", linewidth=0.5)
        ax.plot([0, 100], [0, 100], color="#7a7a7a", lw=1)
        ax.set_title(f"{title}\n좋아짐 {up} / 나빠짐 {dn} 비디오, 평균 {np.mean(y - x):+.2f}점", fontsize=10)
        ax.set_xlabel(f"{base} J&F (비디오별)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("변형 J&F (비디오별)")
    for ax in axes:
        ax.set_xlim(0, 101)
        ax.set_ylim(0, 101)
    save(fig, "fig12_per_video_scatter.png")


def fig_gain_concentration():
    g = pd.read_csv(os.path.join(C, "gain_concentration.csv"))
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for (m, ds), c, nm in [(("samurai_objthr0", "mose"), BLUE, "SAMURAI · MOSE"), (("sam2", "mose"), AQUA, "sam2 · MOSE"),
                           (("samurai_objthr0", "davis2017"), ORANGE, "SAMURAI · DAVIS")]:
        d = g[(g.model_name == m) & (g.dataset_name == ds)]
        ax.plot(d.frame_frac * 100, d.gain_share * 100, color=c, label=nm)
    u = np.geomspace(0.1, 100, 200)
    ax.plot(u, u, color="#b0b0b0", lw=1.2, ls="--")
    ax.text(30, 22, "이득이 모든 프레임에\n고르게 퍼져 있다면", fontsize=8.5, color=TXT2)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 100)
    ax.set_xticks([0.1, 0.3, 1, 3, 10, 30, 100])
    ax.set_xticklabels(["0.1", "0.3", "1", "3", "10", "30", "100"])
    d = g[(g.model_name == "samurai_objthr0") & (g.dataset_name == "mose")]
    for f in [1, 5, 10]:
        v = np.interp(f, d.frame_frac * 100, d.gain_share * 100)
        ax.scatter([f], [v], color=BLUE, zorder=5, s=30, edgecolor="white")
        ax.annotate(f"상위 {f}% 프레임 → 이득의 {v:.0f}%", (f, v), xytext=(8, -12), textcoords="offset points", fontsize=8.5)
    ax.set_xlabel("이득이 큰 순서로 정렬한 프레임 비율 (%, 로그 축)")
    ax.set_ylabel("마스크 Oracle 이득의 누적 비율 (%)")
    ax.legend(loc="upper left", fontsize=9, bbox_to_anchor=(0.0, 0.93))
    ax.set_title("마스크 선택 이득은 소수 프레임에 몰려 있음 (평가셋, 한 단계 기준)")
    save(fig, "fig13_gain_concentration.png")


def fig_iou_head():
    r = json.load(open(os.path.join(C, "iou_head.json")))
    z = np.load(os.path.join(C, "iou_head_calib.npz"))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    groups = ["spread>0.05", "spread>0.3"]
    keys = [("sam2|mose", "sam2 · MOSE", AQUA), ("samurai_objthr0|mose", "SAMURAI · MOSE", BLUE),
            ("samurai_objthr0|davis2017", "SAMURAI · DAVIS", ORANGE)]
    x = np.arange(len(groups))
    for i, (k, nm, c) in enumerate(keys):
        v = [r[k][g]["top1_is_best"] * 100 for g in groups]
        axes[0].bar(x + (i - 1) * 0.26, v, width=0.24, color=c, label=nm, edgecolor="white", linewidth=1.5)
        for xi, vi in zip(x + (i - 1) * 0.26, v):
            axes[0].text(xi, vi + 1, f"{vi:.0f}", ha="center", fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["후보 간 GT 차이 > 0.05", "후보 간 GT 차이 > 0.3"])
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("predicted IoU 1위가 실제 최선인 비율 (%)")
    axes[0].legend(fontsize=8.5, loc="upper left")
    axes[0].grid(axis="x", visible=False)
    axes[0].set_title("IoU head의 후보 순위 정확도")
    k = "samurai_objthr0|mose"
    rb = np.array(r[k]["rank_of_best_when_spread>0.3"])
    axes[1].bar(["1위", "2위", "3위"], rb / rb.sum() * 100, color=[BLUE, ORANGE, ORANGE], width=0.6, edgecolor="white", linewidth=2)
    for i, v in enumerate(rb / rb.sum() * 100):
        axes[1].text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=9)
    axes[1].set_ylabel("비율 (%)")
    axes[1].set_title("GT 최선 후보의 predicted IoU 순위\n(SAMURAI · MOSE, 차이 > 0.3인 프레임)", fontsize=10)
    axes[1].grid(axis="x", visible=False)
    hb = axes[2].hexbin(z["pred"], z["gt"], gridsize=40, bins="log", cmap="Blues", mincnt=1, linewidths=0.2)
    axes[2].plot([0, 1], [0, 1], color="#7a7a7a", lw=1, ls="--")
    axes[2].set_xlabel("후보의 predicted IoU")
    axes[2].set_ylabel("후보의 실제 GT IoU")
    axes[2].set_title(f"보정(calibration): 후보 단위, 물체 있는 프레임\nPearson r = {r[k]['pearson_pred_vs_gt']:.2f}", fontsize=10)
    axes[2].grid(False)
    fig.colorbar(hb, ax=axes[2], label="후보 수 (로그)")
    save(fig, "fig14_iou_head_diagnosis.png")


def parse_train_log(path):
    txt = open(path).read()
    out = {}
    for block in re.split(r"\n== ", txt)[1:]:
        name = block.split("\n")[0].strip()
        rows = re.findall(r"val_own\s+margin=([\d.]+)\s+default=([\d.]+) ranker=([\d.]+) oracle=([\d.]+) recovered=([+-][\d.]+)", block)
        out[name] = {float(m): float(rc) for m, _, _, _, rc in rows}
    return out


def fig_ranker():
    r0 = parse_train_log(os.path.join(R, "mask_ranker_train", "logs", "train_r0.log"))
    app = parse_train_log(os.path.join(R, "mask_ranker_train_app", "logs", "train_app.log"))
    names = {"reg_abs": "GT IoU 회귀 (절대)", "reg_rel": "GT IoU 회귀 (프레임 평균 대비)", "cls_best": "최선 후보 분류",
             "pairwise": "pairwise (IoU 차이 가중)"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    y = np.arange(len(names))[::-1]
    best0 = [max(r0[k].values()) * 100 for k in names]
    m0 = [r0[k][0.0] * 100 for k in names]
    axes[0].barh(y + 0.18, best0, height=0.34, color=BLUE, label="margin을 검증셋에서 고른 최선", edgecolor="white", linewidth=1.5)
    axes[0].barh(y - 0.18, m0, height=0.34, color="#f8bf9f", label="margin 0 (항상 argmax)", edgecolor="white", linewidth=1.5)
    for yi, v in list(zip(y + 0.18, best0)) + list(zip(y - 0.18, m0)):
        axes[0].text(v + (0.8 if v >= 0 else -0.8), yi, f"{v:+.1f}%", va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(list(names.values()))
    axes[0].axvline(0, color="#7a7a7a", lw=1)
    axes[0].grid(axis="y", visible=False)
    axes[0].set_xlim(-16, 10)
    axes[0].set_xlabel("검증 비디오에서 회복한 Oracle 격차 비율 (%)")
    axes[0].legend(fontsize=8.5, loc="lower left")
    axes[0].set_title("랭커 종류별 오프라인 성능 (기본 특징 25개, 1차 데이터)")
    labs = ["학습 데이터 안\n(reg_rel)", "학습 데이터 안\n(pairwise)", "검증 비디오\n기본 특징", "검증 비디오\n+ 외형 특징"]
    vals = [55.4, 46.0, max(parse_train_log(os.path.join(R, "mask_ranker_train_app", "logs", "train_base.log"))["pairwise"].values()) * 100,
            max(app["pairwise"].values()) * 100]
    axes[1].bar(labs, vals, color=[LIGHT, LIGHT, BLUE, AQUA], width=0.6, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        axes[1].text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
    axes[1].set_ylabel("회복한 Oracle 격차 비율 (%)")
    axes[1].set_ylim(0, 65)
    axes[1].grid(axis="x", visible=False)
    axes[1].set_title("외운 것과 일반화된 것 (pairwise 기준)")
    save(fig, "fig15_ranker_offline.png")


def fig_failure():
    z = np.load(os.path.join(C, "failure_pr.npz"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(z["fpr"], z["tpr"], color=BLUE)
    axes[0].plot([0, 1], [0, 1], color="#b0b0b0", ls="--", lw=1)
    auc = np.trapz(z["tpr"], z["fpr"])
    axes[0].set_title(f"ROC — AUROC {auc:.2f} (좋아 보임)")
    axes[0].set_xlabel("오탐률 (멀쩡한 프레임을 '틀림'으로 판정)")
    axes[0].set_ylabel("재현율 (실제로 틀린 프레임을 잡은 비율)")
    axes[1].plot(z["recall"], z["precision"], color=ORANGE)
    axes[1].axhline(float(z["pos_rate"]), color="#b0b0b0", ls="--", lw=1)
    axes[1].text(0.62, float(z["pos_rate"]) + 0.02, f"무작위 기준 = 양성 비율 {float(z['pos_rate']) * 100:.1f}%", fontsize=8.5, color=TXT2)
    i = np.argmin(np.abs(z["recall"] - 0.35))
    axes[1].scatter([z["recall"][i]], [z["precision"][i]], color=ORANGE, s=30, zorder=5, edgecolor="white")
    axes[1].annotate(f"재현율 {z['recall'][i] * 100:.0f}%일 때\nprecision {z['precision'][i] * 100:.0f}%", (z["recall"][i], z["precision"][i]),
                     xytext=(20, 30), textcoords="offset points", fontsize=8.5, arrowprops=dict(arrowstyle="-", color="#999"))
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Precision–Recall — 실제로는 대부분 오탐")
    axes[1].set_xlabel("재현율")
    axes[1].set_ylabel("precision ('틀림' 판정 중 실제로 틀린 비율)")
    fig.suptitle("'기본 선택이 0.2 IoU 이상 틀린 프레임' 탐지기 (검증 비디오)", y=1.02, fontweight="bold")
    save(fig, "fig16_failure_detection.png")


def fig_importance():
    imp = json.load(open(os.path.join(R, "mask_ranker_train_app", "ranker_app_report.json")))["permutation_importance"]
    items = list(imp.items())[:14]
    app = {"emb_cos_prev", "emb_cos_ema", "ptr_cos_prev", "ptr_cos_ema", "fg_bg_cos", "feat_norm"}
    fig, ax = plt.subplots(figsize=(8, 5))
    hbars(ax, [k for k, _ in items], [v * 1000 for _, v in items], [AQUA if k in app else BLUE for k, _ in items],
          fmt="{:.2f}", xlabel="특징을 섞었을 때 고른 후보 평균 GT IoU 감소 (×0.001)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="기본 특징"), Patch(color=AQUA, label="외형 특징")], loc="lower right", fontsize=9)
    ax.set_title("pairwise 랭커(외형 포함)의 permutation importance 상위 14개")
    save(fig, "fig18_feature_importance.png")


def fig_qualitative():
    files = sorted(glob.glob(os.path.join(C, "qualitative", "*.npz")))
    order = ["b0d09e6a_4_66", "e2160f17_1_11", "15e7e4d1_2_38"]
    files = [os.path.join(C, "qualitative", o + ".npz") for o in order if os.path.join(C, "qualitative", o + ".npz") in files]
    fig, axes = plt.subplots(len(files), 5, figsize=(17, 2.95 * len(files)))

    def overlay(ax, img, m, color, title, edge=None):
        ax.imshow(img)
        rgba = np.zeros(m.shape + (4,))
        rgba[m] = matplotlib.colors.to_rgba(color, 0.55)
        ax.imshow(rgba)
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(edge is not None)
            if edge:
                s.set_color(edge)
                s.set_linewidth(3)

    for row, f in zip(np.atleast_2d(axes), files):
        z = np.load(f, allow_pickle=True)
        vid = os.path.basename(f)[:-4]
        ch = int(z["chosen"])
        best = int(np.argmax(z["gt_score"]))
        overlay(row[0], z["image0"], z["gt0"], AQUA, f"{vid.split('_')[0]} 프레임 0: 프롬프트(GT)")
        overlay(row[1], z["image"], z["gt"], AQUA, f"프레임 {vid.split('_')[2]} GT  (단계: {z['stage']})")
        for k in range(3):
            tag = []
            if k == ch:
                tag.append("모델 선택")
            if k == best:
                tag.append("GT 최선")
            kf = z["kf_iou"][k]
            t = f"후보 {k}: 예측 IoU {z['pred_iou'][k]:.3f}" + (f", KF {kf:.2f}" if np.isfinite(kf) else "") + \
                f"\nGT IoU {z['gt_score'][k]:.3f}" + (f"  [{', '.join(tag)}]" if tag else "")
            overlay(row[2 + k], z["image"], z["cand"][k], ORANGE if k == ch else (BLUE if k == best else GRAY), t,
                    edge=ORANGE if k == ch else (BLUE if k == best else None))
    fig.suptitle("모델이 고른 후보(주황 테두리)와 GT 최선 후보(파랑 테두리) — MOSE, SAMURAI objthr0", y=1.01, fontweight="bold")
    plt.tight_layout()
    save(fig, "fig17_qualitative.png")


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    figs = [fig_pipeline, fig_roadmap, fig_headroom, fig_memory_oracle, fig_threshold, fig_phase0, fig_objgate, fig_gated,
            fig_alpha, fig_stage, fig_counterfactual, fig_per_video, fig_gain_concentration, fig_iou_head, fig_ranker,
            fig_failure, fig_qualitative, fig_importance]
    for f in figs:
        if a.only and f.__name__ not in a.only:
            continue
        f()


if __name__ == "__main__":
    main()
