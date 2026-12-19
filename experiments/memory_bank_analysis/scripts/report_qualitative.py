"""Re-run SAMURAI (objthr0, observe = original choice) on a few videos and save the 3 candidate
masks of selected frames, for the qualitative figure of the report.  GPU 3 only.

usage (repo root):
  CUDA_VISIBLE_DEVICES=3 python experiments/memory_bank_analysis/scripts/report_qualitative.py
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(EXP))
sys.path.insert(0, EXP)
sys.path.insert(0, HERE)

# (video, object id, frame) picked from mask_oracle_full logs: large gain, object present
CASES = [("b0d09e6a", 4, 66), ("e2160f17", 1, 11), ("15e7e4d1", 2, 38)]


def main():
    os.chdir(REPO)
    import run_inference as RI
    from utils import datasets as D
    cfg = yaml.safe_load(open("experiments/memory_bank_analysis/configs/mask_oracle_full.yaml"))
    cfg["model"]["variants"] = {"samurai_objthr0": cfg["model"]["variants"]["samurai_objthr0"]}
    preds = RI.build_predictors(cfg, print)
    pred, logger, _ = preds["samurai_objthr0"]
    probe = pred.mask_choice_probe
    ds = cfg["datasets"]["mose"]
    out = os.path.join(EXP, "results", "report_cache", "qualitative")
    os.makedirs(out, exist_ok=True)
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    for video, oid, frame in CASES:
        spec = D.make_spec("mose", ds["root"], video, ds["img_sub"], ds["ann_sub"])
        gt = D.load_gt(spec)
        with torch.inference_mode(), autocast():
            state = pred.init_state(video_path=spec.frames_dir, async_loading_frames=False)
        H, W = state["video_height"], state["video_width"]
        captured = {}
        orig = probe.choose

        def choose(ious, kf_ious, masks, stage, weighted, *a, **k):
            if probe.cur_frame == frame:
                m = F.interpolate(masks[:1].float(), size=(H, W), mode="bilinear", align_corners=False)[0]
                captured.update(cand=(m > 0).cpu().numpy(), pred_iou=ious.reshape(-1).float().cpu().numpy(),
                                kf_iou=None if kf_ious is None else kf_ious.reshape(-1).float().cpu().numpy(),
                                stage=stage)
            r = orig(ious, kf_ious, masks, stage, weighted, *a, **k)
            if probe.cur_frame == frame:
                captured["chosen"] = int(r.reshape(-1)[0])
            return r

        pred._mask_choice_hook = choose
        with torch.inference_mode():
            RI.run_object(pred, logger, state, oid, gt["labels"][0] == oid, autocast, gt_labels=gt["labels"])
        pred._mask_choice_hook = orig
        row = [r for r in probe.rows if r["frame_index"] == frame][0]
        from PIL import Image
        img = np.array(Image.open(os.path.join(spec.frames_dir, spec.frame_names[frame] + ".jpg")).convert("RGB"))
        img0 = np.array(Image.open(os.path.join(spec.frames_dir, spec.frame_names[0] + ".jpg")).convert("RGB"))
        np.savez_compressed(os.path.join(out, f"{video}_{oid}_{frame}.npz"), image=img, image0=img0,
                            gt0=gt["labels"][0] == oid, gt=gt["labels"][frame] == oid, cand=captured["cand"],
                            pred_iou=captured["pred_iou"],
                            kf_iou=captured["kf_iou"] if captured["kf_iou"] is not None else np.full(3, np.nan),
                            gt_score=np.array([row[f"gt_score_{k}"] for k in range(3)]),
                            chosen=captured["chosen"], stage=captured["stage"])
        print(video, oid, frame, captured["stage"], captured["pred_iou"], [row[f"gt_score_{k}"] for k in range(3)],
              "chosen", captured["chosen"])
        del state
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
