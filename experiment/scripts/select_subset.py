#!/usr/bin/env python
"""Pick a reproducible Small-Benchmark subset of the LaSOT test split.

Selection rule (recorded next to the list):
  * only sequences that load cleanly;
  * half (rounded up) from sequences whose annotations contain absent-target frames
    (``full_occlusion`` or ``out_of_view`` = 1), half from sequences with none, so both
    "ordinary" and occlusion/out-of-view sequences are covered;
  * within each half, round-robin over categories taken in a **seeded random order** (and a seeded
    shuffle of the sequences inside each category), so the pick is spread over the 70 categories
    instead of favouring the alphabetically first ones, and no single category dominates.

    python scripts/select_subset.py --data-root /4T_2/GB_datasets/LaSOT -n 20 --seed 0 \
        --out results/subset_20.txt
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sambench.dataset.lasot import DatasetError, load_sequence, read_split  # noqa: E402


def round_robin(by_cat: dict[str, list[str]], k: int, rng: random.Random) -> list[str]:
    cats = sorted(by_cat)
    rng.shuffle(cats)                    # seeded category order; sorted() first => deterministic
    out, i = [], 0
    while len(out) < k and any(by_cat.values()):
        c = cats[i % len(cats)]
        if by_cat[c]:
            out.append(by_cat[c].pop(0))
        i += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split-file", default="testing_set.txt")
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    with_abs, without = defaultdict(list), defaultdict(list)
    skipped = []
    for name in read_split(a.data_root, a.split_file):
        try:
            seq = load_sequence(a.data_root, name)
        except DatasetError as e:
            skipped.append({"sequence": name, "reason": str(e)})
            continue
        (with_abs if (~seq.target_visible).any() else without)[seq.category].append(name)
    for d in (with_abs, without):
        for v in d.values():
            rng.shuffle(v)
    n_abs = (a.n + 1) // 2
    pick_abs = round_robin(with_abs, n_abs, rng)
    pick_plain = round_robin(without, a.n - len(pick_abs), rng)
    # if one group is short, fill from the other so the list still has n entries
    short = a.n - len(pick_abs) - len(pick_plain)
    if short > 0:
        pick_abs += round_robin(with_abs, short, rng)
        short = a.n - len(pick_abs) - len(pick_plain)
        pick_plain += round_robin(without, max(0, short), rng)
    names = sorted(pick_abs + pick_plain)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(names) + "\n")
    out.with_suffix(".json").write_text(json.dumps({
        "n": len(names), "seed": a.seed, "split_file": a.split_file, "with_absence": sorted(pick_abs),
        "without_absence": sorted(pick_plain), "skipped_unloadable": skipped,
        "rule": __doc__.strip().split("\n\n")[1] if "\n\n" in __doc__ else ""}, indent=2))
    print(f"wrote {len(names)} sequences -> {out}  ({len(pick_abs)} with absence, {len(pick_plain)} without)")


if __name__ == "__main__":
    main()
