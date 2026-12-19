#!/usr/bin/env python
"""Run SAM2 / SAMURAI / SAMURAI-motion-only VOS inference with memory-bank logging.

One pass per (model, video):
  * per-object separate inference (batch size 1; SAMURAI's Kalman state is per model, not per
    object), first-frame GT mask prompt, forward propagation -- as in
    sam2/tools/vos_inference.py::vos_separate_inference_per_object
  * per object-frame: pooled maskmem_features (GAP, mask-guided), obj_ptr, model scores
  * per query frame: which memories were candidates / actually entered memory attention
  * GT IoU (post hoc only), merged DAVIS-format predictions, J/F

Resumable: a (model, video) is skipped when its `done` marker exists.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from contextlib import nullcontext

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(EXP))
sys.path.insert(0, EXP)
sys.path.insert(0, os.path.join(REPO, "sam2"))


def load_cfg(path):
    with open(path) as f:
        return yaml.safe_load(f)


def check_gpu(cfg, log):
    want = str(cfg["gpu_physical_index"])
    got = os.environ.get("CUDA_VISIBLE_DEVICES")
    if got != want:
        raise SystemExit(f"CUDA_VISIBLE_DEVICES must be {want} (got {got!r}); refusing to run.")
    import torch
    assert torch.cuda.device_count() == 1, "exactly one visible GPU expected"
    info = {"CUDA_VISIBLE_DEVICES": got, "logical_device": "cuda:0",
            "device_name": torch.cuda.get_device_name(0),
            "total_mem_GB": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
            "free_mem_GB_at_start": round(torch.cuda.mem_get_info(0)[0] / 2**30, 1)}
    log(f"GPU: {info}")
    return info


def env_info(cfg):
    import torch, sklearn, sam2
    def git(*a):
        try:
            return subprocess.check_output(["git", "-C", REPO, *a], text=True).strip()
        except Exception:
            return None
    return {
        "git_commit": git("rev-parse", "HEAD"), "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_status_short": git("status", "--short"),
        "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "sklearn": sklearn.__version__,
        "numpy": np.__version__, "sam2_module": sam2.__file__, "checkpoint": cfg["model"]["checkpoint"],
        "argv": sys.argv,
    }


def build_predictors(cfg, log):
    from sam2.build_sam import build_sam2_video_predictor
    from utils.memory_logger import MemoryBankLogger
    from utils.oracle_selection import OracleMemorySelector

    preds = {}
    for name, v in cfg["model"]["variants"].items():
        cfile = cfg["model"][v["config"]]
        p = build_sam2_video_predictor(cfile, cfg["model"]["checkpoint"], device="cuda",
                                       apply_postprocessing=False, hydra_overrides_extra=list(v["overrides"]))
        if v.get("oracle"):
            # GT-informed upper-bound selection; installed BEFORE the logger so the logger wraps it
            if v["memory_selection_override"] is not None:
                raise ValueError(f"{name}: oracle and memory_selection_override cannot be combined")
            OracleMemorySelector(p, **v["oracle"]).install()
        elif v.get("mask_choice"):
            # mask-candidate choice: "observe" (original choice, logged) or "oracle" (GT-best candidate)
            if v["memory_selection_override"] is not None:
                raise ValueError(f"{name}: mask_choice and memory_selection_override cannot be combined")
            from utils.mask_choice import MaskChoiceSelector
            MaskChoiceSelector(p, mode=v["mask_choice"], ranker_path=v.get("ranker_path"),
                               margin=v.get("ranker_margin", 0.0), stages=v.get("ranker_stages")).install()
        elif v.get("gate"):
            # GT-free gated selection (judges frames from the model's own outputs only)
            if v["memory_selection_override"] is not None:
                raise ValueError(f"{name}: gate and memory_selection_override cannot be combined")
            from utils.gated_selection import GatedMemorySelector
            GatedMemorySelector(p, **v["gate"]).install()
        logger = MemoryBankLogger(p, memory_selection_override=v["memory_selection_override"]).install()
        preds[name] = (p, logger, v["selection_kind"])
        log(f"built {name}: cfg={cfile} overrides={v['overrides']} samurai_mode={p.samurai_mode} "
            f"min_obj_score_logits={p.min_obj_score_logits} memsel_override={v['memory_selection_override']} "
            f"num_maskmem={p.num_maskmem} max_obj_ptrs={p.max_obj_ptrs_in_encoder} oracle={v.get('oracle')} gate={v.get('gate')} mask_choice={v.get('mask_choice')} kf_score_weight={getattr(p, 'kf_score_weight', None)} "
            f"memory_bank_iou_threshold={getattr(p, 'memory_bank_iou_threshold', None)} "
            f"stable_ious_threshold={getattr(p, 'stable_ious_threshold', None)} "
            f"memory_bank_obj_score_threshold={getattr(p, 'memory_bank_obj_score_threshold', None)}")
    return preds


class BackboneCache:
    """Share image-encoder outputs across models/objects of one video (same frozen weights).

    Wraps the instance's `_get_image_feature`: pre-seeds inference_state['cached_features'] so the
    original code path is used unchanged.  Verified bit-identical by scripts/verify_equivalence.py.
    """

    def __init__(self):
        self.store = {}

    def attach(self, pred):
        orig = pred._get_image_feature
        cache = self

        def get_image_feature(inference_state, frame_idx, batch_size):
            hit = cache.store.get(frame_idx)
            if hit is not None:
                inference_state["cached_features"] = {frame_idx: hit}
            r = orig(inference_state, frame_idx, batch_size)
            if hit is None:
                cache.store[frame_idx] = inference_state["cached_features"][frame_idx]
            return r

        pred._get_image_feature = get_image_feature

    def clear(self):
        self.store = {}


def scalar(x):
    if x is None:
        return None
    return float(x.detach().float().reshape(-1)[0].cpu())


def run_object(pred, logger, state, obj_id, first_mask, autocast_ctx, gt_labels=None):
    import torch
    from utils.memory_logger import reset_motion_state

    pred.reset_state(state)
    reset_motion_state(pred)
    logger.reset()
    oracle = getattr(pred, "oracle_selector", None)
    if oracle is not None:
        if gt_labels is None:
            raise ValueError("oracle variant needs gt_labels")
        oracle.set_target(gt_labels, obj_id)
    logits = {}
    with autocast_ctx():
        pred.add_new_mask(inference_state=state, frame_idx=0, obj_id=obj_id, mask=first_mask)
        for f, _, vmask in pred.propagate_in_video(state, start_frame_idx=0, reverse=False):
            logits[f] = vmask[0, 0].float().cpu().numpy().astype(np.float16)
    return logits


def process_video(cfg, ds_name, ds_cfg, video, preds, bcache, out_root, log):
    import torch
    from utils import datasets as D
    from utils.feature_extractor import extract_frame_vectors
    from utils.memory_logger import build_selection_rows, samurai_filter_pass
    from utils.metrics import mask_iou, davis_object_jf

    spec = D.make_spec(ds_name, ds_cfg["root"], video, ds_cfg["img_sub"], ds_cfg["ann_sub"])
    todo = [m for m in preds if not os.path.exists(os.path.join(out_root, "features", m, ds_name, video, "done"))]
    if not todo:
        log(f"[skip] {ds_name}/{video}: all models done")
        return
    gt = D.load_gt(spec)
    labels, obj_ids = gt["labels"], gt["obj_ids"]
    T = len(spec.frame_names)
    L = cfg["labels"]
    autocast_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if cfg["model"]["autocast_bf16"] else nullcontext
    first_pred = preds[todo[0]][0]
    bcache.clear()
    # init_state pre-computes frame 0's backbone; run it under the same autocast as tracking
    # (vos_inference.py calls init_state inside its bf16-autocast decorated function)
    with torch.inference_mode(), autocast_ctx():
        state = first_pred.init_state(video_path=spec.frames_dir, async_loading_frames=False)
    H, W = state["video_height"], state["video_width"]
    palette = D.palette_of(spec)

    for mname in todo:
        pred, logger, kind = preds[mname]
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        frame_rows, sel_rows, mc_rows = [], [], []
        vecs = {"maskmem_gap": [], "maskmem_mgap": [], "obj_ptr": []}
        spatial = []
        per_obj_logits = {}
        for oid in obj_ids:
            first_mask = labels[0] == oid
            logits = run_object(pred, logger, state, oid, first_mask, autocast_ctx, gt_labels=labels)
            oracle = getattr(pred, "oracle_selector", None)
            probe = getattr(pred, "mask_choice_probe", None)
            if probe is not None:
                mc_rows += [{"model_name": mname, "dataset_name": ds_name, "video_name": video,
                             "object_id": oid, **r} for r in probe.rows]
            per_obj_logits[oid] = logits
            od = state["output_dict"]
            cond_frames = sorted(od["cond_frame_outputs"].keys())
            areas = D.gt_area_series(labels, oid)
            occ = D.occlusion_proxy(areas, L["occlusion_drop_ratio"], L["occlusion_window"])
            frame_info, filt = {}, {}
            ious_series = np.full(T, np.nan)
            gt_present = np.zeros(T, bool)
            obj_rows = []
            for f in range(T):
                out = od["cond_frame_outputs"].get(f) or od["non_cond_frame_outputs"].get(f)
                if out is None or out.get("maskmem_features") is None:
                    continue
                with torch.no_grad():
                    fv = extract_frame_vectors(out, save_spatial=cfg["extraction"]["save_spatial_maps"])
                fid = f"{mname}|{ds_name}|{video}|{oid}|{f}"
                lab = labels[f]
                pm = logits[f] > 0
                if lab is None:
                    giou, present, void = None, False, None
                else:
                    void = lab == 255
                    present = bool((lab == oid).sum() > 0)
                    giou = mask_iou(pm, lab == oid, void) if present else None
                gt_present[f] = present
                if giou is not None:
                    ious_series[f] = giou
                ms = scalar(out.get("kf_score")) if "kf_score" in out else None
                row = {
                    "model_name": mname, "dataset_name": ds_name, "video_name": video, "object_id": oid,
                    "frame_index": f, "feature_id": fid, "row_in_feature_file": len(frame_rows),
                    "feature_shape_maskmem": str(list(fv["feature_shape"])),
                    "feature_shape_obj_ptr": str(list(fv["obj_ptr_shape"])),
                    "is_conditioning_frame": f in cond_frames,
                    "mask_affinity_score": scalar(out.get("best_iou_score")) if "best_iou_score" in out else None,
                    "object_score": scalar(out.get("object_score_logits")),
                    "motion_score": ms,
                    "motion_score_available": ms is not None,
                    "ground_truth_iou": giou,
                    "gt_present": present,
                    "gt_area": None if np.isnan(areas[f]) else float(areas[f]),
                    "pred_area": int(pm.sum()),
                    "is_empty_mask": fv["is_empty_mask"],
                    "occlusion_proxy_label": int(occ[f]),
                    "is_occluded_proxy": bool(occ[f] >= 1),
                    # oracle variants only: online GT judgement used for memory selection
                    "oracle_good": oracle.good.get(f) if oracle is not None else None,
                    "oracle_gt_iou_online": oracle.gt_iou.get(f) if oracle is not None else None,
                }
                obj_rows.append(row)
                for k in vecs:
                    vecs[k].append(fv[k])
                if "maskmem_spatial" in fv:
                    spatial.append(fv["maskmem_spatial"])
                frame_info[f] = {"feature_id": fid, "mask_affinity_score": row["mask_affinity_score"],
                                 "object_score": row["object_score"], "motion_score": ms,
                                 "ground_truth_iou": giou, "gt_present": present}
                filt[f] = samurai_filter_pass(pred, out) if pred.samurai_mode else None
                frame_rows.append(row)
            st = D.tracking_states(ious_series, gt_present, L["failure_iou"], L["recovery_iou"], L["recovery_window"])
            ph = D.occlusion_phases(occ, L["occlusion_phase_margin"])
            for r in obj_rows:
                r["tracking_state"] = st[r["frame_index"]]
                r["is_tracking_failure"] = st[r["frame_index"]] == "tracking_failure"
                r["occlusion_phase_proxy"] = ph[r["frame_index"]]
            base = {"model_name": mname, "dataset_name": ds_name, "video_name": video, "object_id": oid}
            sel_rows += build_selection_rows(logger.per_query, frame_info, cond_frames, filt, kind, base,
                                             cfg["extraction"]["max_candidate_lookback"])
        # ---- merge objects (score-based non-overlap, as vos_inference) and evaluate
        pdir = os.path.join(out_root, "predictions", mname, ds_name, video)
        os.makedirs(pdir, exist_ok=True)
        from PIL import Image
        merged = np.zeros((T, H, W), np.uint8)
        for f in range(T):
            sc = np.stack([per_obj_logits[o][f].astype(np.float32) for o in obj_ids])  # [O,H,W]
            win = np.argmax(sc, axis=0)
            sc = np.where(np.arange(len(obj_ids))[:, None, None] == win[None], sc, np.minimum(sc, -10.0))
            lm = np.zeros((H, W), np.uint8)
            for i, o in enumerate(obj_ids):
                lm[sc[i] > 0] = o
            merged[f] = lm
            im = Image.fromarray(lm, mode="P")
            if palette:
                im.putpalette(palette)
            im.save(os.path.join(pdir, spec.frame_names[f] + ".png"))
        jf = []
        for o in obj_ids:
            gtm = np.stack([(l == o) if l is not None else np.zeros((H, W), bool) for l in labels])
            void = np.stack([(l == 255) if l is not None else np.ones((H, W), bool) for l in labels])
            r_m = davis_object_jf(gtm, merged == o, void, n_threads=24)
            # raw per-object (pre-merge) mask = what the memory encoder saw; J only (F not needed)
            r_raw = davis_object_jf(gtm, np.stack([per_obj_logits[o][f] > 0 for f in range(T)]), void, with_f=False)
            jf.append({"model_name": mname, "dataset_name": ds_name, "video_name": video, "object_id": o,
                       "J": r_m["J"], "F": r_m["F"], "JF": (r_m["J"] + r_m["F"]) / 2,
                       "J_raw_per_object": r_raw["J"], "n_frames_eval": r_m["n_frames_eval"]})
        # ---- save
        fdir = os.path.join(out_root, "features", mname, ds_name, video)
        mdir = os.path.join(out_root, "metadata", mname, ds_name, video)
        os.makedirs(fdir, exist_ok=True)
        os.makedirs(mdir, exist_ok=True)
        import pandas as pd
        np.savez_compressed(os.path.join(fdir, "features_raw.npz"),
                            feature_ids=np.array([r["feature_id"] for r in frame_rows]),
                            **{k: np.stack(v).astype(np.float32) for k, v in vecs.items()})
        if spatial:
            np.save(os.path.join(fdir, "maskmem_spatial_fp16.npy"), np.stack(spatial))
        pd.DataFrame(frame_rows).to_csv(os.path.join(mdir, "frames.csv.gz"), index=False)
        pd.DataFrame(sel_rows).to_csv(os.path.join(mdir, "selection.csv.gz"), index=False)
        pd.DataFrame(jf).to_csv(os.path.join(mdir, "jf.csv"), index=False)
        if mc_rows:
            pd.DataFrame(mc_rows).to_csv(os.path.join(mdir, "mask_choice.csv.gz"), index=False)
        stats = {"seconds": time.time() - t0, "frames": T, "objects": len(obj_ids),
                 "peak_gpu_mem_GB": torch.cuda.max_memory_allocated() / 2**30,
                 "n_frame_rows": len(frame_rows), "n_selection_rows": len(sel_rows)}
        with open(os.path.join(fdir, "done"), "w") as f:
            json.dump(stats, f)
        log(f"[done] {mname} {ds_name}/{video}: T={T} objs={len(obj_ids)} "
            f"J&F={np.mean([j['JF'] for j in jf]):.4f} {stats['seconds']:.1f}s peakmem={stats['peak_gpu_mem_GB']:.2f}GB")
    bcache.clear()
    del state
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--videos", nargs="*", default=None, help="override video list (applies to every dataset)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--output-root", default=None)
    args = ap.parse_args()
    os.chdir(REPO)
    cfg = load_cfg(args.config)
    if args.output_root:
        cfg["output_root"] = args.output_root
    out_root = cfg["output_root"]
    os.makedirs(os.path.join(out_root, "logs"), exist_ok=True)
    logf = open(os.path.join(out_root, "logs", f"run_inference_{time.strftime('%Y%m%d_%H%M%S')}.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    gpu = check_gpu(cfg, log)
    import torch
    import sam2
    assert os.path.realpath(sam2.__file__).startswith(os.path.realpath(REPO)), f"sam2 imported from {sam2.__file__}"
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    info = env_info(cfg)
    info["gpu"] = gpu
    info["config"] = cfg
    with open(os.path.join(out_root, "logs", "run_info.json"), "w") as f:
        json.dump(info, f, indent=1, default=str)
    preds = build_predictors(cfg, log)
    if args.models:
        preds = {k: v for k, v in preds.items() if k in args.models}
    bcache = BackboneCache()
    for p, _, _ in preds.values():
        bcache.attach(p)
    from utils import datasets as D
    for ds_name, ds_cfg in cfg["datasets"].items():
        if args.datasets and ds_name not in args.datasets:
            continue
        if args.videos:
            videos = args.videos
        elif ds_cfg.get("videos_file"):
            videos = D.list_videos(ds_name, ds_cfg["root"], ds_cfg["videos_file"])
        else:
            videos = D.list_videos(ds_name, ds_cfg["root"], ds_cfg.get("split_file"), ds_cfg["img_sub"])
        if args.limit:
            videos = videos[: args.limit]
        log(f"{ds_name}: {len(videos)} videos")
        for v in videos:
            try:
                process_video(cfg, ds_name, ds_cfg, v, preds, bcache, out_root, log)
            except Exception as e:  # isolate failures per video, keep going
                import traceback
                log(f"[FAIL] {ds_name}/{v}: {e!r}\n{traceback.format_exc()}")
    log("finished")


if __name__ == "__main__":
    main()
