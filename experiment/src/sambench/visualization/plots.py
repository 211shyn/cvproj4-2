"""Matplotlib figures.  Every figure states dataset, models, metric and protocol in its title/footer."""
from __future__ import annotations

import csv
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# colour-blind-safe pair; GT in overlays is green, here only model colours matter
COLORS = {"sam2": "#1f5fbf", "samurai": "#d1342f", "samurai-ca": "#2a9d8f",
          "samurai-adaptive-cv": "#e9a03b", "samurai-adaptive-ca": "#6a4c93"}
LABELS = {"sam2": "SAM 2.1", "samurai": "SAMURAI", "samurai-ca": "CA-SAMURAI",
          "samurai-adaptive-cv": "Adaptive-SAMURAI", "samurai-adaptive-ca": "Adaptive CA-SAMURAI"}
FALLBACK = ["#2a9d8f", "#e9c46a", "#6a4c93", "#8d99ae"]


def color_for(tag: str, i: int = 0) -> str:
    return COLORS.get(tag.split("_")[0], FALLBACK[i % len(FALLBACK)])


def label_for(tag: str) -> str:
    m, _, size = tag.partition("_")
    return LABELS.get(m, m) + " " + size.replace("_", "+").title()


def _wrap(text: str, width: int = 70) -> str:
    return "\n".join(textwrap.fill(line, width) for line in text.split("\n"))


def _footer(fig, text: str):
    fig.text(0.01, 0.005, text, fontsize=7, color="#555555", ha="left", va="bottom")


def plot_curves(summaries: dict[str, dict], out_dir: Path, context: str) -> list[Path]:
    """Success / Precision / Normalized-precision plots (one file each)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = [
        ("success", "success_curve", "iou_thresholds", "Overlap threshold", "Success rate [%]",
         "success_auc", "AUC", "Success plot (OPE)"),
        ("precision", "precision_curve", "center_thresholds", "Location error threshold [px]",
         "Precision [%]", "precision", "P@20px", "Precision plot (OPE)"),
        ("norm_precision", "norm_precision_curve", "norm_center_thresholds",
         "Normalized location error threshold", "Normalized precision [%]", "norm_precision",
         "P_norm@0.20", "Normalized precision plot (OPE)"),
    ]
    paths = []
    for fname, ck, tk, xl, yl, sk, sname, title in spec:
        fig, ax = plt.subplots(figsize=(6.2, 4.8), dpi=140)
        for i, (tag, s) in enumerate(summaries.items()):
            ev = s.get("evaluated_only")
            if not ev:
                continue
            ax.plot(ev[tk], ev[ck], color=color_for(tag, i), lw=2,
                    label=f"{label_for(tag)} [{sname} {ev[sk]:.1f}]")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower left" if fname == "success" else "lower right", fontsize=8)
        ax.set_title(_wrap(f"{title}\n{context}"), fontsize=9)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        _footer(fig, "Protocol: LaSOT OPE, first-frame box only, no re-initialisation")
        p = out_dir / f"{fname}_plot.png"
        fig.savefig(p)
        plt.close(fig)
        paths.append(p)
    return paths


def plot_auc_diff(csv_path: Path, base: str, new: str, out_path: Path, context: str) -> Path | None:
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    rows.sort(key=lambda r: float(r["auc_diff"]))
    d = np.array([float(r["auc_diff"]) for r in rows])
    names = [r["sequence"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, max(3.2, 0.28 * len(rows) + 1.4)), dpi=140)
    ax.barh(range(len(d)), d, color=[color_for(new) if v >= 0 else color_for(base) for v in d])
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(names, fontsize=7)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel(f"Success AUC difference  ({label_for(new)} - {label_for(base)})  [points]")
    ax.set_title(_wrap(f"Per-sequence Success AUC difference\n{context}", 90), fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _footer(fig, "right/red = new model better, left/blue = baseline better; every sequence shown")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_speed_memory(summaries: dict[str, dict], out_path: Path, context: str) -> Path | None:
    tags = [t for t, s in summaries.items() if s.get("speed", {}).get("fps_frame_weighted")]
    if not tags:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), dpi=140)
    for ax, key, yl, fmt in ((axes[0], "fps_frame_weighted", "FPS (steady state)", "{:.1f}"),
                             (axes[1], "peak_vram_mb_max", "Peak GPU memory [MB]", "{:.0f}")):
        vals = [summaries[t]["speed"][key] or 0 for t in tags]
        bars = ax.bar([label_for(t) for t in tags], vals, color=[color_for(t, i) for i, t in enumerate(tags)])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
        ax.set_ylabel(yl)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(_wrap(f"Speed and GPU memory\n{context}", 90), fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    _footer(fig, "FPS: CUDA-synchronised propagate_in_video, first frame excluded. "
                 "VRAM: torch max_memory_allocated (includes weights)")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
