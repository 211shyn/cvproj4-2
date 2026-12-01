#!/usr/bin/env python
"""(Re)run evaluation, comparison, plots, overlays, KF analysis and the report for a finished run.

    python analyze_results.py --run-dir results/experiment_001 --data-root /4T_2/GB_datasets/LaSOT

The sequence list is read from ``<run-dir>/configs/sequences.txt`` unless ``--videos-file`` is given.
No model is loaded, so this needs no GPU.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from sambench.inference.runner import RunPaths  # noqa: E402
from sambench.pipeline import analyze_run  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-root", default=os.environ.get("LASOT_ROOT", str(HERE.parent / "data" / "LaSOT")))
    ap.add_argument("--size", default="tiny")
    ap.add_argument("--videos-file", default=None)
    ap.add_argument("--max-videos", type=int, default=6)
    ap.add_argument("--no-videos", action="store_true")
    ap.add_argument("--paper-reference", default=None)
    args = ap.parse_args(argv)

    run_root = Path(args.run_dir)
    vf = Path(args.videos_file) if args.videos_file else run_root / "configs" / "sequences.txt"
    names = [l.strip() for l in vf.read_text().splitlines() if l.strip()]
    tags = [t for t in (f"sam2_{args.size}", f"samurai_{args.size}") if RunPaths(run_root, t).predictions.is_dir()]
    if not tags:
        raise SystemExit(f"no predictions for size {args.size!r} under {run_root}/predictions")
    infos = sorted((run_root / "configs").glob("run_info*.json"))
    info = json.loads(infos[-1].read_text()) if infos else {"run_id": run_root.name}
    pref = json.loads(Path(args.paper_reference).read_text()) if args.paper_reference else None
    analyze_run(run_root, args.data_root, names, tags, max_videos=args.max_videos,
                make_videos=not args.no_videos, paper_reference=pref, run_info=info)


if __name__ == "__main__":
    main()
