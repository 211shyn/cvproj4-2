#!/usr/bin/env python
"""Synthetic comparison of the four motion models (CPU only, no tracking).

Writes ``<out>/synthetic_motion.json`` and figures to ``<out>/figures/``.  The scenarios mirror
``tests/test_motion_models.py``; all errors are one-step-ahead *prediction* errors (before update),
in pixels of a 1024-px frame, averaged over seeds.  Synthetic results do NOT replace tracking
benchmarks.

    python scripts/synthetic_motion_eval.py --out results/motion_ablation/synthetic
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tests"))

from test_motion_models import make_track, run_filter  # noqa: E402

from sam2.utils.motion_models import MOTION_MODELS, build_motion_model  # noqa: E402

SEEDS = range(20)


def scenario(kind, mode, sl, conf=0.95, obj=10.0, missing=(), outliers=False, **kw):
    errs = []
    for s in SEEDS:
        truth, obs = make_track(kind=kind, seed=s, **kw)
        T = len(truth)
        c = np.full(T, conf)
        if outliers:
            idx = np.arange(30, T, 10)
            obs[idx, :2] += 80.0
            c[idx] = 0.1
        e, *_ = run_filter(build_motion_model(mode), truth, obs, conf=c, obj=np.full(T, obj), missing=missing)
        errs.append(e[sl] if not isinstance(sl, np.ndarray) else e[sl])
    return float(np.mean([x.mean() for x in errs]))


def trace_adaptive(mode, kind="abrupt", jump=40.0, conf=1.0):
    truth, obs = make_track(kind=kind, seed=0, jump=jump)
    kf = build_motion_model(mode)
    m, c = kf.initiate(obs[0])
    rows = []
    for t in range(1, len(truth)):
        m, c = kf.predict(m, c)
        err = float(np.linalg.norm(m[:2] - truth[t, :2]))
        m, c = kf.update(m, c, obs[t], mask_score=conf, object_score_logit=20.0)
        info = kf.last_info or {}
        rows.append({"t": t, "pred_err": err, "q_scale": kf.q_scale, "nis": info.get("nis"),
                     "r_scale": info.get("r_scale"), "confidence": info.get("confidence")})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parent / "results" / "motion_ablation" / "synthetic"))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    outlier_after = np.arange(30, 120, 10)[:-1]          # error index t-1 -> prediction for frame t
    rows = {}
    for mode in MOTION_MODELS:
        rows[mode] = {
            "S1_constant_velocity_late": scenario("cv", mode, slice(20, None)),
            "S2_constant_acceleration_late": scenario("ca", mode, slice(40, None)),
            "S3_abrupt_jump10_post": scenario("abrupt", mode, slice(59, 79), jump=10.0),
            "S3_abrupt_jump40_post": scenario("abrupt", mode, slice(59, 79), jump=40.0),
            "S3_abrupt_jump40_post_conf1": scenario("abrupt", mode, slice(59, 79), conf=1.0, jump=40.0),
            "S4_outliers_lowconf_after_outlier": scenario("cv", mode, outlier_after, outliers=True),
            "S5_occlusion_first_after": scenario("cv", mode, slice(64, 65), missing=set(range(50, 65))),
            "S5_occlusion_recovered": scenario("cv", mode, slice(75, None), missing=set(range(50, 65))),
        }
    traces = {m: trace_adaptive(m) for m in ("adaptive_cv", "adaptive_ca")}
    res = {"description": "one-step prediction centre error [px], mean over 20 seeds; see module docstring",
           "seeds": len(SEEDS), "table": rows, "adaptive_traces_jump40": traces}
    (out / "synthetic_motion.json").write_text(json.dumps(res, indent=2))

    # markdown table
    keys = list(next(iter(rows.values())).keys())
    lines = ["| scenario | " + " | ".join(MOTION_MODELS) + " |", "|---|" + "---:|" * len(MOTION_MODELS)]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(f"{rows[m][k]:.2f}" for m in MOTION_MODELS) + " |")
    (out / "synthetic_motion.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for m, tr in traces.items():
        t = [r["t"] for r in tr]
        axes[0].plot(t, [r["pred_err"] for r in tr], label=m)
        axes[1].plot(t, [r["nis"] for r in tr], label=m)
        axes[2].plot(t, [r["q_scale"] for r in tr], label=m)
    for m in ("cv", "ca"):
        truth, obs = make_track(kind="abrupt", seed=0, jump=40.0)
        e, *_ = run_filter(build_motion_model(m), truth, obs)
        axes[0].plot(range(1, len(truth)), e, "--", label=m)
    axes[1].axhline(9.4877, color="grey", lw=0.8, ls=":")
    axes[0].set_ylabel("pred. error [px]")
    axes[1].set_ylabel("NIS")
    axes[2].set_ylabel("q_scale")
    axes[2].set_xlabel("frame (velocity change at t=60)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Synthetic abrupt motion change (40 px/frame), confidence = 1")
    fig.tight_layout()
    fig.savefig(out / "figures" / "synthetic_adaptive_trace.png", dpi=120)
    print("written:", out)


if __name__ == "__main__":
    main()
