#!/usr/bin/env python
"""Check that memory-bank logging (+ shared backbone cache) does not change inference results.

For each model variant (sam2, samurai) and each object of the given videos, run
  (a) a freshly built, *un-instrumented* predictor (original code path), and
  (b) an instrumented predictor (MemoryBankLogger + BackboneCache),
and compare the per-frame output mask logits.  Writes a JSON report.
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_inference as RI  # noqa: E402  (sets sys.path for utils / sam2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", default="davis2017")
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.chdir(RI.REPO)
    cfg = RI.load_cfg(args.config)
    RI.check_gpu(cfg, print)
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    from utils import datasets as D
    from utils.memory_logger import MemoryBankLogger, reset_motion_state

    ds = cfg["datasets"][args.dataset]
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    report = []
    for name in ["sam2", "samurai", "samurai_motion_only"]:
        v = cfg["model"]["variants"][name]
        mk = lambda: build_sam2_video_predictor(cfg["model"][v["config"]], cfg["model"]["checkpoint"], device="cuda",
                                                apply_postprocessing=False, hydra_overrides_extra=list(v["overrides"]))
        plain = mk()
        inst = mk()
        lg = MemoryBankLogger(inst, memory_selection_override=v["memory_selection_override"]).install()
        bc = RI.BackboneCache()
        bc.attach(inst)
        if v["memory_selection_override"] == "sam2":
            # the plain reference for motion-only is the same override WITHOUT logging/cache
            MemoryBankLogger(plain, memory_selection_override="sam2", enabled=False).install()
        for video in args.videos:
            spec = D.make_spec(args.dataset, ds["root"], video, ds["img_sub"], ds["ann_sub"])
            gt = D.load_gt(spec)
            with torch.inference_mode(), ac():
                st_p = plain.init_state(video_path=spec.frames_dir)
                bc.clear()
                st_i = inst.init_state(video_path=spec.frames_dir)
            for oid in gt["obj_ids"]:
                m0 = gt["labels"][0] == oid
                outs = []
                for p, st, l in [(plain, st_p, None), (inst, st_i, lg)]:
                    if l:
                        l.reset()
                    lo = RI.run_object(p, l or _Null(), st, oid, m0, ac)
                    outs.append(np.stack([lo[f] for f in sorted(lo)]).astype(np.float32))
                a, b = outs
                r = {"model": name, "video": video, "object_id": oid,
                     "max_abs_logit_diff": float(np.abs(a - b).max()),
                     "mask_pixels_differ": int(((a > 0) != (b > 0)).sum()),
                     "bit_identical": bool(np.array_equal(a, b))}
                print(r)
                report.append(r)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"all_bit_identical": all(r["bit_identical"] for r in report), "rows": report}, f, indent=1)
    print("ALL BIT-IDENTICAL:", all(r["bit_identical"] for r in report))


class _Null:
    def reset(self):
        pass


if __name__ == "__main__":
    main()
