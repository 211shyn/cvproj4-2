#!/usr/bin/env python
"""Validate a LaSOT test-split directory with the same loader the benchmark uses.

Checks: split file (280 unique names, 4 per category for the official split), every sequence
loads, frame files complete, frame count == GT rows, annotation flags consistent, first-frame GT
valid.  ``--deep`` decodes every frame (slow: ~690k JPEGs).  Writes a JSON report; exit code 1
if any sequence is unusable.

    python scripts/validate_lasot.py --data-root /4T_2/GB_datasets/LaSOT [--deep] --out results/lasot_validation.json
"""
import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sambench.dataset.lasot import DatasetError, load_sequence, read_split  # noqa: E402


def check(root, name, deep):
    try:
        s = load_sequence(root, name, deep_check=deep)
    except DatasetError as e:
        return {"sequence": name, "status": "error", "reason": str(e)}
    return {"sequence": name, "status": "ok", "frames": s.num_frames, "size_hw": s.frame_size,
            "absent_frames": int((~s.target_visible).sum()), "issues": s.issues}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split-file", default="testing_set.txt")
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    names = read_split(a.data_root, a.split_file)
    cats = Counter(n.rsplit("-", 1)[0] for n in names)
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda n: check(a.data_root, n, a.deep), names))
    bad = [r for r in res if r["status"] != "ok"]
    ok = [r for r in res if r["status"] == "ok"]
    warn = [r for r in ok if r["issues"]]
    rep = {
        "n_sequences": len(names), "n_categories": len(cats),
        "per_category_counts": sorted(set(cats.values())),
        "official_structure_ok": len(names) == 280 and len(cats) == 70 and set(cats.values()) == {4},
        "n_ok": len(ok), "n_error": len(bad), "n_with_warnings": len(warn),
        "total_frames": sum(r["frames"] for r in ok),
        "n_with_absence": sum(1 for r in ok if r["absent_frames"] > 0),
        "errors": bad, "warnings": [{"sequence": r["sequence"], "issues": r["issues"]} for r in warn],
        "deep_check": a.deep,
    }
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({**rep, "sequences": res}, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("errors", "warnings")}, indent=2))
    for r in bad[:20]:
        print("ERROR", r["sequence"], r["reason"])
    for r in warn[:20]:
        print("WARN ", r["sequence"], r["issues"])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
