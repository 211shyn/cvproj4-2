"""Cross-model comparison: per-sequence AUC differences, who wins/loses, occlusion subgroups.

Both directions are reported: sequences where SAMURAI is better AND where it is worse.
Differences are descriptive; with few sequences they are not statistically meaningful and
the report says so.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .evaluate import f2, read_per_sequence


def compare_tags(run_root: Path, base_tag: str, new_tag: str) -> dict:
    run_root = Path(run_root)
    a = read_per_sequence(run_root / "metrics" / f"per_sequence_{base_tag}.csv")
    b = read_per_sequence(run_root / "metrics" / f"per_sequence_{new_tag}.csv")
    common = sorted(n for n in a if n in b and a[n]["status"] == "ok" and b[n]["status"] == "ok")
    rows = []
    for n in common:
        ra, rb = a[n], b[n]
        d = float(rb["auc"]) - float(ra["auc"])
        rows.append({
            "sequence": n, "category": ra["category"], "n_frames": ra["n_frames"],
            "n_absent_frames": ra["n_absent_frames"], "n_reappearances": ra["n_reappearances"],
            f"auc_{base_tag}": ra["auc"], f"auc_{new_tag}": rb["auc"], "auc_diff": d,
            f"precision_{base_tag}": ra["precision"], f"precision_{new_tag}": rb["precision"],
            "outcome": "better" if d > 1e-9 else ("worse" if d < -1e-9 else "equal"),
        })
    rows.sort(key=lambda r: r["auc_diff"], reverse=True)
    out_csv = run_root / "metrics" / f"comparison_{base_tag}_vs_{new_tag}.csv"
    if rows:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    diffs = np.array([r["auc_diff"] for r in rows]) if rows else np.zeros(0)

    def subgroup(pred):
        sel = [r for r in rows if pred(r)]
        if not sel:
            return None
        d = np.array([r["auc_diff"] for r in sel])
        return {"n": len(sel), "mean_auc_diff": float(d.mean()),
                "better": int((d > 1e-9).sum()), "worse": int((d < -1e-9).sum())}

    result = {
        "base": base_tag, "new": new_tag, "n_common_sequences": len(rows),
        "mean_auc_diff": float(diffs.mean()) if len(rows) else None,
        "median_auc_diff": float(np.median(diffs)) if len(rows) else None,
        "better": int((diffs > 1e-9).sum()), "worse": int((diffs < -1e-9).sum()),
        "equal": int((np.abs(diffs) <= 1e-9).sum()),
        "top_improved": [r for r in rows if r["auc_diff"] > 1e-9][:5],
        "top_degraded": [r for r in reversed(rows) if r["auc_diff"] < -1e-9][:5],
        "with_absence": subgroup(lambda r: int(float(r["n_absent_frames"])) > 0),
        "without_absence": subgroup(lambda r: int(float(r["n_absent_frames"])) == 0),
        "with_reappearance": subgroup(lambda r: int(float(r["n_reappearances"])) > 0),
        "csv": str(out_csv.relative_to(run_root)) if rows else None,
    }
    (run_root / "metrics" / f"comparison_{base_tag}_vs_{new_tag}.json").write_text(
        json.dumps(result, indent=2, default=str))
    return result
