#!/usr/bin/env python
"""Summarise the SAMURAI component ablation (no GPU needed; safe to run while the ablation is going).

    python scripts/ablation_report.py --data-root /4T_2/GB_datasets/LaSOT \
        [--reference-run results/full_tiny] [--ablation-run results/ablation_tiny]

Reads the reference presets (``sam2_tiny`` / ``samurai_tiny``) from the reference run and every finished
ablation tag from the ablation run, restricts everything to the sequences finished by *all* variants, and
writes ``<ablation-run>/reports/ablation_report.md`` + ``ablation_summary.csv``.

Paired statistics are over sequences (each sequence's AUC difference to the reference); the bootstrap
95% interval resamples sequences (10,000 draws, seed 0).  It describes sampling noise over the 280 LaSOT test
sequences only; it is not a significance test across datasets / runs.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sambench.dataset.lasot import read_split  # noqa: E402
from sambench.evaluation.evaluate import evaluate_tag, read_per_sequence  # noqa: E402

# tag -> (samurai_mode, min_obj_score_logits, Kalman selection, memory bank) for the table
FACTORS = {
    "sam2_tiny": ("off", "0", "off", "off"),
    "sam2_tiny-thr": ("off", "-1", "off", "off"),
    "samurai_tiny-bank": ("on", "0", "off", "on"),
    "samurai_tiny-kf0": ("on", "-1", "off", "on"),
    "samurai_tiny-nothr": ("on", "0", "on", "on"),
    "samurai_tiny": ("on", "-1", "on", "on"),
}
ORDER = list(FACTORS)
NOTES = {
    "sam2_tiny": "baseline (SAM 2.1)",
    "sam2_tiny-thr": "baseline + threshold -1 only",
    "samurai_tiny-bank": "memory bank only",
    "samurai_tiny-kf0": "memory bank + threshold, no Kalman selection",
    "samurai_tiny-nothr": "Kalman + memory bank, threshold 0",
    "samurai_tiny": "full SAMURAI preset",
}


def finished_tags(run: Path) -> list[str]:
    pred = run / "predictions"
    return sorted(p.name for p in pred.iterdir() if p.is_dir() and any(p.glob("*.meta.json"))) if pred.is_dir() else []


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def paired(a: np.ndarray, b: np.ndarray, rng) -> dict:
    d = b - a
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    return {"mean": float(d.mean()), "median": float(np.median(d)), "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)), "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
            "equal": int((d == 0).sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--reference-run", default="results/full_tiny")
    ap.add_argument("--ablation-run", default="results/ablation_tiny")
    a = ap.parse_args()
    ref, abl = Path(a.reference_run), Path(a.ablation_run)
    names = read_split(a.data_root, "testing_set.txt")

    per = {}
    for run in (ref, abl):
        for tag in finished_tags(run):
            if tag not in FACTORS:
                continue
            if run == abl:                                   # (re)evaluate whatever is finished so far
                evaluate_tag(run, tag, Path(a.data_root), names, log=lambda *_: None)
            f = run / "metrics" / f"per_sequence_{tag}.csv"
            if f.is_file():
                per[tag] = read_per_sequence(f)
    tags = [t for t in ORDER if t in per]
    if "sam2_tiny" not in per or "samurai_tiny" not in per:
        sys.exit("reference presets sam2_tiny / samurai_tiny not found in --reference-run")
    ok = [n for n in names if all(per[t].get(n, {}).get("status") == "ok" for t in tags)]
    n_total = len(names)
    rng = np.random.default_rng(0)
    arr = {t: {k: np.array([num(per[t][n][k]) for n in ok]) for k in ("auc", "precision", "norm_precision")} for t in tags}
    absent = np.array([num(per["sam2_tiny"][n]["n_absent_frames"]) > 0 for n in ok])

    rows = []
    for t in tags:
        r = {"tag": t, "note": NOTES[t], "samurai_mode": FACTORS[t][0], "min_obj_score_logits": FACTORS[t][1],
             "kalman_selection": FACTORS[t][2], "memory_bank": FACTORS[t][3], "n_sequences": len(ok),
             "auc": arr[t]["auc"].mean(), "precision": arr[t]["precision"].mean(),
             "norm_precision": arr[t]["norm_precision"].mean()}
        for ref_tag, key in (("sam2_tiny", "vs_sam2"), ("samurai_tiny", "vs_samurai")):
            if t != ref_tag:
                p = paired(arr[ref_tag]["auc"], arr[t]["auc"], rng)
                r.update({f"{key}_mean": p["mean"], f"{key}_lo": p["lo"], f"{key}_hi": p["hi"],
                          f"{key}_median": p["median"], f"{key}_better": p["better"], f"{key}_worse": p["worse"]})
        r["auc_absent_group"] = arr[t]["auc"][absent].mean() if absent.any() else float("nan")
        r["auc_visible_group"] = arr[t]["auc"][~absent].mean() if (~absent).any() else float("nan")
        rows.append(r)

    out = abl / "reports"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "ablation_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k)
                                                if k in rows[-1] else 999))
        w.writeheader()
        w.writerows(rows)

    def fmt(r, key):
        if f"{key}_mean" not in r:
            return "-"
        return f"{r[f'{key}_mean']:+.2f} [{r[f'{key}_lo']:+.2f}, {r[f'{key}_hi']:+.2f}]"

    md = ["# SAMURAI component ablation (Tiny, LaSOT test)", "",
          f"Sequences finished by every listed variant: **{len(ok)} / {n_total}**"
          + ("" if len(ok) == n_total else " -- INCOMPLETE: partial run, numbers are not the full benchmark."),
          f"({int(absent.sum())} with annotated target absence, {int((~absent).sum())} always visible.)", "",
          "| variant | mode | thr | Kalman sel. | mem. bank | AUC | Precision | Norm. P | dAUC vs SAM 2.1 [95% CI] | dAUC vs SAMURAI [95% CI] |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| `{r['tag']}` ({r['note']}) | {r['samurai_mode']} | {r['min_obj_score_logits']} | "
                  f"{r['kalman_selection']} | {r['memory_bank']} | {r['auc']:.2f} | {r['precision']:.2f} | "
                  f"{r['norm_precision']:.2f} | {fmt(r, 'vs_sam2')} | {fmt(r, 'vs_samurai')} |")
    md += ["", "dAUC = mean over sequences of (variant AUC - reference AUC); the bracket is a paired bootstrap "
           "95% interval over sequences. An interval containing 0 means the difference is within sequence-sampling noise.", "",
           "## By annotation-derived target absence (`full_occlusion`/`out_of_view`)", "",
           "| variant | AUC, absence group | AUC, always visible |", "|---|---|---|"]
    for r in rows:
        md.append(f"| `{r['tag']}` | {r['auc_absent_group']:.2f} | {r['auc_visible_group']:.2f} |")
    md += ["", "## Caveats", "",
           "- One run per variant; run-to-run nondeterminism (fp16 / GPU kernels) was not measured here.",
           "- Components interact: effects of one factor are read from specific pairs of variants "
           "(e.g. `samurai_tiny` vs `samurai_tiny-kf0` isolates the Kalman selection *at threshold -1 with the memory bank on*), "
           "and need not add up.",
           "- `kf_score_weight=0.0` removes the Kalman term from the mask choice; the filter itself, and the "
           "kf_score used by the memory-bank filter, are still computed.",
           "- Only Tiny, only LaSOT test; no paper comparison."]
    (out / "ablation_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
