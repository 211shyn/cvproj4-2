#!/usr/bin/env python
"""Check the GT-free gated selector (utils/gated_selection.py) on GPU.

1. Equivalence: a gated predictor whose gates can never fire must give bit-identical logits to an
   un-instrumented predictor, on both active code paths it uses:
     sam2 base     backfill=False (true-distance window)   and   backfill=True (by-order refill)
     samurai base  backfill=True (SAMURAI scan, gate added to its filter)
2. Active gate (obj_thr=4, anchor_thr=0.4, backfill=False): no frame judged bad is read as a
   spatial memory, and no spatial memory is older than num_maskmem - 1 frames.

  CUDA_VISIBLE_DEVICES=3 python experiments/memory_bank_analysis/scripts/verify_gated_equivalence.py \
      --config experiments/memory_bank_analysis/configs/objscore_sweep_full.yaml \
      --davis india --mose 006e6b64 --out experiments/memory_bank_analysis/results/gated_smoke/equivalence.json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_inference as RI  # noqa: E402  (sets sys.path for utils / sam2)

NEVER = -1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--davis", nargs="*", default=["india"])
    ap.add_argument("--mose", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.chdir(RI.REPO)
    cfg = RI.load_cfg(args.config)
    RI.check_gpu(cfg, print)
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    from utils import datasets as D
    from utils.gated_selection import GatedMemorySelector
    from utils.memory_logger import MemoryBankLogger

    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    V = cfg["model"]["variants"]
    cases = [  # (base, variant, inert gate kwargs)
        ("sam2", "sam2", dict(backfill=False)),
        ("sam2", "sam2", dict(obj_thr=NEVER, backfill=True)),
        ("samurai", "samurai_objthr0", dict(obj_thr=NEVER, backfill=True)),
    ]
    videos = [("davis2017", v) for v in args.davis] + [("mose", v) for v in args.mose]
    report, sanity = [], []
    built = {}

    def mk(vname):
        v = V[vname]
        return build_sam2_video_predictor(cfg["model"][v["config"]], cfg["model"]["checkpoint"], device="cuda",
                                          apply_postprocessing=False, hydra_overrides_extra=list(v["overrides"]))

    for base, vname, kw in cases:
        if vname not in built:
            built[vname] = mk(vname)
        plain = built[vname]
        inst = mk(vname)
        GatedMemorySelector(inst, base=base, **kw).install()
        lg = MemoryBankLogger(inst).install()
        act = mk(vname)
        gsel = GatedMemorySelector(act, base=base, obj_thr=4.0, anchor_thr=0.4, backfill=False).install()
        lg_act = MemoryBankLogger(act).install()
        for ds_name, video in videos:
            ds = cfg["datasets"][ds_name]
            spec = D.make_spec(ds_name, ds["root"], video, ds["img_sub"], ds["ann_sub"])
            gt = D.load_gt(spec)
            with torch.inference_mode(), ac():
                st_p = plain.init_state(video_path=spec.frames_dir)
                st_i = inst.init_state(video_path=spec.frames_dir)
                st_a = act.init_state(video_path=spec.frames_dir)
            for oid in gt["obj_ids"]:
                m0 = gt["labels"][0] == oid
                a = RI.run_object(plain, _Null(), st_p, oid, m0, ac)
                b = RI.run_object(inst, lg, st_i, oid, m0, ac, gt_labels=gt["labels"])
                a = np.stack([a[f] for f in sorted(a)]).astype(np.float32)
                b = np.stack([b[f] for f in sorted(b)]).astype(np.float32)
                r = {"base": base, "inert_gate": str(kw), "video": video, "object_id": int(oid),
                     "max_abs_logit_diff": float(np.abs(a - b).max()), "bit_identical": bool(np.array_equal(a, b))}
                print(r, flush=True)
                report.append(r)
                if kw.get("backfill") is False or base == "samurai":  # one active run per base is enough
                    RI.run_object(act, lg_act, st_a, oid, m0, ac, gt_labels=gt["labels"])
                    cond = set(st_a["output_dict"]["cond_frame_outputs"])
                    reads = [(q, m) for q, rec in lg_act.per_query.items() for m in rec["spatial"] if m not in cond]
                    used_bad = [x for x in reads if gsel.good.get(x[1]) is False]
                    too_old = [x for x in reads if x[0] - x[1] > act.num_maskmem - 1]
                    s = {"base": base, "video": video, "object_id": int(oid),
                         "frames_judged_bad": sum(1 for g in gsel.good.values() if g is False),
                         "frames_judged": len(gsel.good), "uses_of_bad_memory": len(used_bad),
                         "uses_older_than_window": len(too_old), "ok": not used_bad and not too_old}
                    print(s, flush=True)
                    sanity.append(s)
    ok = all(r["bit_identical"] for r in report) and all(s["ok"] for s in sanity)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"all_ok": ok, "equivalence": report, "active_gate_sanity": sanity}, f, indent=1)
    print("ALL OK:", ok)


class _Null:
    def reset(self):
        pass


if __name__ == "__main__":
    main()
