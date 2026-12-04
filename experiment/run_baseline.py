#!/usr/bin/env python
"""Run SAM 2.1 and/or SAMURAI on LaSOT, evaluate, compare, visualise, optionally upload to Drive.

Examples (always pin the GPU; this project uses physical GPU 2):

  CUDA_VISIBLE_DEVICES=2 python run_baseline.py --model sam2 samurai --size tiny \
      --dataset lasot --split test --limit 3 --run-id smoke_test

  CUDA_VISIBLE_DEVICES=2 python run_baseline.py --model sam2 samurai --size tiny \
      --videos-file results/subset_20.txt --debug --upload-to-drive \
      --drive-folder-id 1d7JXDrDotWTjggFgjc9Ol84Oi1d-lPer
"""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE / "src"))

DEFAULT_FOLDER_ID = "1d7JXDrDotWTjggFgjc9Ol84Oi1d-lPer"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", choices=["sam2", "samurai", "samurai-ca", "samurai-adaptive-cv",
                                                   "samurai-adaptive-ca"], required=True,
                    help="one or more; baseline `sam2` is listed first in comparisons")
    ap.add_argument("--size", default="tiny", choices=["tiny", "small", "base_plus", "large"])
    ap.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                    help="ablation: extra model hyper-parameter, e.g. kf_score_weight=0.0 (repeatable; applied to "
                         "every --model of this call, verified on the built model)")
    ap.add_argument("--tag-suffix", default="",
                    help="appended to the model tag (e.g. -kf0) so ablation predictions are kept apart; "
                         "required whenever --override is used")
    ap.add_argument("--dataset", default="lasot", choices=["lasot"], help="OTB100 is a planned extension")
    ap.add_argument("--split", default="test", choices=["test"], help="LaSOT official test split")
    ap.add_argument("--data-root", default=os.environ.get("LASOT_ROOT", str(REPO / "data" / "LaSOT")))
    ap.add_argument("--split-file", default="testing_set.txt")
    sel = ap.add_argument_group("sequence selection (default: whole split)")
    sel.add_argument("--limit", type=int, default=0, help="first N sequences of the sorted split")
    sel.add_argument("--videos", nargs="+", default=None, help="explicit sequence names")
    sel.add_argument("--videos-file", default=None, help="text file, one sequence name per line")
    ap.add_argument("--run-id", default=None, help="results/<run-id>/ ; reuse an id to resume / to add a model")
    ap.add_argument("--results-root", default=str(HERE / "results"))
    ap.add_argument("--checkpoint-dir", default=str(REPO / "sam2" / "checkpoints"))
    ap.add_argument("--debug", action="store_true", help="log per-frame model internals for every model incl. baseline (object score, candidate IoUs, memory frames; "
                    "SAMURAI-only fields are null for the baseline); adds CPU syncs, output unchanged")
    ap.add_argument("--no-resume", action="store_true", help="redo sequences even if already finished")
    ap.add_argument("--autocast", default="float16", choices=["float16", "bfloat16", "none"])
    ap.add_argument("--async-loading", action="store_true", help="async frame loading (init time then not separable)")
    ap.add_argument("--deep-check", action="store_true", help="decode every frame during dataset validation")
    ap.add_argument("--no-analysis", action="store_true", help="skip evaluation/plots/report")
    ap.add_argument("--no-videos", action="store_true", help="do not render comparison videos")
    ap.add_argument("--max-videos", type=int, default=6)
    ap.add_argument("--paper-reference", default=None, help="JSON with paper numbers (user supplied)")
    dr = ap.add_argument_group("Google Drive")
    dr.add_argument("--upload-to-drive", action="store_true")
    dr.add_argument("--drive-folder-id", default=DEFAULT_FOLDER_ID)
    dr.add_argument("--upload-every", type=int, default=0, help="also upload intermediate results every N sequences")
    dr.add_argument("--client-secret", default=None)
    dr.add_argument("--token-file", default=None)
    dr.add_argument("--service-account", default=None)
    dr.add_argument("--auth-port", type=int, default=0)
    return ap.parse_args(argv)


def pick_sequences(args):
    from sambench.dataset.lasot import read_split
    allv = read_split(args.data_root, args.split_file)
    if args.videos:
        names = list(args.videos)
    elif args.videos_file:
        names = [l.strip() for l in Path(args.videos_file).read_text().splitlines() if l.strip() and not l.startswith("#")]
    else:
        names = allv
    unknown = [n for n in names if n not in set(allv)]
    if unknown:
        raise SystemExit(f"sequences not in {args.split_file}: {unknown[:5]}")
    names = sorted(names)
    if args.limit:
        names = names[: args.limit]
    return names


def main(argv=None):
    args = parse_args(argv)
    if not Path(args.data_root, args.split_file).is_file():
        raise SystemExit(
            f"LaSOT not found: {Path(args.data_root, args.split_file)} does not exist.\n"
            "Download the LaSOT test set (see experiment/README.md, 'Data'), place it under "
            "/4T_2/GB_datasets/LaSOT and pass --data-root (or export LASOT_ROOT). Nothing was run.")
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        print("WARNING: CUDA_VISIBLE_DEVICES is not set; this project must run on GPU 2 "
              "(CUDA_VISIBLE_DEVICES=2).", file=sys.stderr)

    from sambench import repro
    from sambench.inference.modes import ModelSpec, build_predictor, effective_hparams
    from sambench.inference.runner import RunPaths, RunSettings, run_sequences
    from sambench.pipeline import analyze_run
    from sambench.logging.debug_hooks import SamuraiDebugLogger

    names = pick_sequences(args)
    run_id = args.run_id or f"experiment_{datetime.now():%Y%m%d_%H%M%S}"
    run_root = Path(args.results_root) / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "logs").mkdir(exist_ok=True)
    print(f"run id: {run_id}\nresults: {run_root}\nsequences: {len(names)}")

    settings = RunSettings(autocast=args.autocast, async_loading_frames=args.async_loading,
                           deep_check=args.deep_check)
    if args.override and not args.tag_suffix:
        sys.exit("--override requires --tag-suffix (so the ablation cannot be mistaken for a preset).")
    from sambench.inference.modes import normalize_override
    try:
        overrides = [normalize_override(o) for o in args.override]
    except ValueError as e:
        sys.exit(str(e))
    specs = [ModelSpec(m, args.size, args.checkpoint_dir, overrides, args.tag_suffix) for m in args.model]
    ckpts = {s.tag: s.checkpoint for s in specs}
    info = repro.collect(REPO, ckpts, extra={
        "run_id": run_id, "args": vars(args), "sequences": names, "dataset_root": str(args.data_root),
        "settings": settings.__dict__, "gpu_rule": "physical GPU 2 only (CUDA_VISIBLE_DEVICES=2)"})
    repro.write_json(run_root / "configs" / f"run_info_{datetime.now():%Y%m%d_%H%M%S}.json", info)
    (run_root / "configs" / "sequences.txt").write_text("\n".join(names) + "\n")

    tags = []
    for spec in specs:
        paths = RunPaths(run_root, spec.tag)
        predictor = build_predictor(spec)
        repro.write_json(run_root / "configs" / f"model_{spec.tag}.json", {
            "tag": spec.tag, "config_file": spec.config_file, "overrides": spec.hydra_overrides,
            "checkpoint": str(spec.checkpoint), "effective_hparams": effective_hparams(predictor)})
        logger = SamuraiDebugLogger(predictor).attach() if args.debug else None
        chunk = args.upload_every or len(names)
        try:
            for i in range(0, len(names), chunk):
                run_sequences(predictor, spec, names[i:i + chunk], args.data_root, paths, settings,
                              debug_logger=logger, resume=not args.no_resume)
                if args.upload_every and args.upload_to_drive and i + chunk < len(names):
                    _upload(args, run_root)
        finally:
            if logger:
                logger.detach()
        tags.append(spec.tag)
        del predictor
        import gc, torch
        gc.collect()
        torch.cuda.empty_cache()

    # compare against any other model already present in this run (e.g. a previous invocation)
    for t in (f"sam2_{args.size}", f"samurai_{args.size}"):
        if t not in tags and RunPaths(run_root, t).predictions.is_dir():
            tags.append(t)
    tags = sorted(tags, key=lambda t: 0 if t.startswith("sam2") else 1)

    if not args.no_analysis:
        import json
        pref = json.loads(Path(args.paper_reference).read_text()) if args.paper_reference else None
        analyze_run(run_root, args.data_root, names, tags, max_videos=args.max_videos,
                    make_videos=not args.no_videos, paper_reference=pref, run_info=info)
    if args.upload_to_drive:
        _upload(args, run_root)
    print("done:", run_root)


def _upload(args, run_root):
    from sambench.drive.run_upload import upload_run
    rep = upload_run(run_root, args.drive_folder_id, client_secret=args.client_secret,
                     token_file=args.token_file, service_account=args.service_account,
                     auth_port=args.auth_port)
    print(rep.render())
    return rep


if __name__ == "__main__":
    main()
