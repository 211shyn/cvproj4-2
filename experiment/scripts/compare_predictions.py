#!/usr/bin/env python
"""Compare the box predictions of one tag in two runs (e.g. new `cv` mode vs. the saved full_tiny SAMURAI run).

    python scripts/compare_predictions.py --a results/full_tiny --b results/motion_ablation/cv_equiv_tiny \
        --tag samurai_tiny [--out results/motion_ablation/cv_equiv_tiny/equivalence.json]

Exit code 0 when every common sequence is bit-identical, 1 otherwise.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sambench.inference.runner import RunPaths, is_done, read_prediction  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    pa, pb = RunPaths(Path(a.a), a.tag), RunPaths(Path(a.b), a.tag)
    names = sorted(p.name[:-4] for p in pb.predictions.glob("*.csv"))
    rows, all_same = [], True
    for n in names:
        if not (is_done(pa, n) and is_done(pb, n)):
            continue
        x, y = read_prediction(pa.pred_file(n)), read_prediction(pb.pred_file(n))
        same = x.shape == y.shape and bool(np.array_equal(x, y))
        nf = min(len(x), len(y))
        eq_frames = int(np.all(x[:nf] == y[:nf], axis=1).sum())
        rows.append({"sequence": n, "identical": same, "frames": nf, "identical_frames": eq_frames})
        all_same &= same
    res = {"a": a.a, "b": a.b, "tag": a.tag, "sequences": len(rows), "all_identical": all_same and bool(rows),
           "per_sequence": rows}
    print(json.dumps({k: v for k, v in res.items() if k != "per_sequence"}, indent=2))
    for r in rows:
        print(f"  {r['sequence']}: {'identical' if r['identical'] else 'DIFFERENT'} "
              f"({r['identical_frames']}/{r['frames']} frames)")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))
    sys.exit(0 if res["all_identical"] else 1)


if __name__ == "__main__":
    main()
