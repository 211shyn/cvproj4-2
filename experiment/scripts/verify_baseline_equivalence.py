#!/usr/bin/env python
"""Is ``--model sam2`` (fork with samurai_mode=false) the same tracker as Meta's SAM 2.1?

Runs one sequence twice with the *same* weights, prompt, precision and box extraction:

  A. this repo's fork, ``sam2`` preset  (samurai_mode=false, min_obj_score_logits=0.0)
  B. an untouched checkout of facebookresearch/sam2, in a subprocess whose PYTHONPATH
     points at that checkout (so ``import sam2`` resolves to upstream)

and compares the per-frame boxes.  Optionally also compares preset ``sam2_naive``
(samurai_mode=false only, i.e. what you get by just flipping the flag) to show why the
extra ``min_obj_score_logits=0.0`` override is needed.

Example:
    CUDA_VISIBLE_DEVICES=2 python scripts/verify_baseline_equivalence.py \
        --upstream-root /path/to/sam2 --data-root /4T_2/GB_datasets/LaSOT --sequence airplane-1 --limit 300
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import numpy as np  # noqa: E402

from sambench.evaluation.metrics import iou_overlap  # noqa: E402


def worker(args):
    """Runs inside the subprocess: upstream predictor + our (model-agnostic) tracking loop."""
    from sam2.build_sam import build_sam2_video_predictor
    import sam2
    from sambench.dataset.lasot import load_sequence
    from sambench.inference.runner import RunSettings, track_sequence

    seq = load_sequence(args.data_root, args.sequence)
    if args.limit:
        seq = limit_sequence(seq, args.limit)
    cfg = f"configs/sam2.1/sam2.1_hiera_{args.cfg_letter}.yaml"
    pred = build_sam2_video_predictor(cfg, args.checkpoint, device="cuda:0")
    out = track_sequence(pred, seq, RunSettings())
    np.save(args.worker_out, out.boxes)
    print(json.dumps({"sam2_module": sam2.__file__}))


def limit_sequence(seq, n):
    """Copy of ``seq`` pointing at a temporary dir with only the first n frames."""
    import shutil
    import tempfile
    from dataclasses import replace
    tmp = Path(tempfile.mkdtemp(prefix="eqv_"))
    d = tmp / "img"
    d.mkdir()
    for i in range(n):
        os.symlink(seq.frame_path(i), d / f"{i + 1:08d}.jpg")
    new = replace(seq, seq_dir=tmp, gt=seq.gt[:n], full_occlusion=seq.full_occlusion[:n],
                  out_of_view=seq.out_of_view[:n])
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream-root", required=True, help="checkout of facebookresearch/sam2")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--size", default="tiny")
    ap.add_argument("--checkpoint-dir", default=str(HERE.parents[1] / "sam2" / "checkpoints"))
    ap.add_argument("--limit", type=int, default=0, help="use only the first N frames")
    ap.add_argument("--out", default="")
    ap.add_argument("--worker-out", default="")
    ap.add_argument("--cfg-letter", default="")
    ap.add_argument("--checkpoint", default="")
    args = ap.parse_args()
    if args.worker_out:
        return worker(args)

    from sambench.dataset.lasot import load_sequence
    from sambench.inference.modes import SIZES, ModelSpec, build_predictor
    from sambench.inference.runner import RunSettings, track_sequence

    letter, ck = SIZES[args.size]
    ckpt = Path(args.checkpoint_dir) / ck
    seq = load_sequence(args.data_root, args.sequence)
    if args.limit:
        seq = limit_sequence(seq, args.limit)

    results = {}
    for preset, extra in (("sam2", []), ("sam2_naive", ["++model.min_obj_score_logits=-1"])):
        spec = ModelSpec("sam2", args.size, args.checkpoint_dir, overrides=extra)
        pred = build_predictor(spec) if not extra else _build_naive(spec)
        results[preset] = track_sequence(pred, seq, RunSettings()).boxes
        del pred

    wout = Path(args.out or "/tmp") / "upstream_boxes.npy"
    wout.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=f"{args.upstream_root}:{os.environ.get('PYTHONPATH', '')}")
    cmd = [sys.executable, __file__, "--upstream-root", args.upstream_root, "--data-root",
           args.data_root, "--sequence", args.sequence, "--limit", str(args.limit),
           "--worker-out", str(wout), "--cfg-letter", letter, "--checkpoint", str(ckpt)]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout, r.stderr, file=sys.stderr)
        raise SystemExit("upstream worker failed")
    info = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")][-1]
    up = np.load(wout)
    assert info["sam2_module"].startswith(args.upstream_root), info

    report = {"sequence": args.sequence, "frames": int(len(up)), "upstream_module": info["sam2_module"],
              "comparisons": {}}
    for name, boxes in results.items():
        iou = iou_overlap(boxes.astype(float), up.astype(float))
        same = (boxes == up).all(axis=1)
        report["comparisons"][f"{name}_vs_upstream"] = {
            "identical_boxes": int(same.sum()), "frames": int(len(up)),
            "frac_identical": float(same.mean()),
            "min_iou": float(np.nanmin(iou)), "mean_iou": float(np.nanmean(iou)),
            "max_abs_diff_px": int(np.abs(boxes - up).max())}
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out, "baseline_equivalence.json").write_text(json.dumps(report, indent=2))


def _build_naive(spec):
    """samurai_mode=false only (without the min_obj_score_logits reset)."""
    from sambench.inference import modes
    from sam2.build_sam import build_sam2_video_predictor
    return build_sam2_video_predictor(spec.config_file, str(spec.checkpoint), device="cuda:0",
                                      hydra_overrides_extra=["++model.samurai_mode=false"])


if __name__ == "__main__":
    main()
