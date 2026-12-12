#!/usr/bin/env python
"""Check that the oracle code path is a faithful copy of the original model.

For base in {samurai, sam2}: run (a) an un-instrumented predictor and (b) a predictor with
OracleMemorySelector(tau=None) + MemoryBankLogger + BackboneCache, i.e. the copied
`_prepare_memory_conditioned_features` with the oracle switched off.  Per-frame output logits
must be bit-identical.  Also runs one active oracle (tau=0.5) per base and checks, from the logged
memory reads, that no memory judged bad entered memory attention.

  CUDA_VISIBLE_DEVICES=3 python experiments/memory_bank_analysis/scripts/verify_oracle_equivalence.py \
      --config experiments/memory_bank_analysis/configs/oracle_pilot.yaml --videos bike-packing india \
      --out experiments/memory_bank_analysis/results/oracle_smoke/equivalence.json
"""
import argparse
import json
import os
import sys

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
    from utils.memory_logger import MemoryBankLogger
    from utils.oracle_selection import OracleMemorySelector

    ds = cfg["datasets"][args.dataset]
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    V = cfg["model"]["variants"]
    report, sanity = [], []
    for base, vname in [("samurai", "samurai"), ("sam2", "sam2")]:
        v = V[vname]
        mk = lambda: build_sam2_video_predictor(cfg["model"][v["config"]], cfg["model"]["checkpoint"], device="cuda",
                                                apply_postprocessing=False, hydra_overrides_extra=list(v["overrides"]))
        plain = mk()
        inst = mk()
        OracleMemorySelector(inst, base=base, tau=None).install()
        lg = MemoryBankLogger(inst).install()
        bc = RI.BackboneCache()
        bc.attach(inst)
        act = mk()
        osel = OracleMemorySelector(act, base=base, tau=0.5).install()
        lg_act = MemoryBankLogger(act).install()
        for video in args.videos:
            spec = D.make_spec(args.dataset, ds["root"], video, ds["img_sub"], ds["ann_sub"])
            gt = D.load_gt(spec)
            with torch.inference_mode(), ac():
                st_p = plain.init_state(video_path=spec.frames_dir)
                bc.clear()
                st_i = inst.init_state(video_path=spec.frames_dir)
                st_a = act.init_state(video_path=spec.frames_dir)
            for oid in gt["obj_ids"]:
                m0 = gt["labels"][0] == oid
                a = RI.run_object(plain, _Null(), st_p, oid, m0, ac)
                b = RI.run_object(inst, lg, st_i, oid, m0, ac, gt_labels=gt["labels"])
                a = np.stack([a[f] for f in sorted(a)]).astype(np.float32)
                b = np.stack([b[f] for f in sorted(b)]).astype(np.float32)
                r = {"base": base, "video": video, "object_id": oid,
                     "max_abs_logit_diff": float(np.abs(a - b).max()),
                     "bit_identical": bool(np.array_equal(a, b))}
                print(r)
                report.append(r)
                # active oracle: no bad memory may be read as spatial memory (cond frame exempt)
                RI.run_object(act, lg_act, st_a, oid, m0, ac, gt_labels=gt["labels"])
                cond = set(st_a["output_dict"]["cond_frame_outputs"])
                used_bad = sorted({(q, m) for q, rec in lg_act.per_query.items() for m in rec["spatial"]
                                   if m not in cond and osel.good.get(m) is False})
                n_bad = sum(1 for g in osel.good.values() if g is False)
                s = {"base": base, "video": video, "object_id": oid, "frames_judged_bad": n_bad,
                     "uses_of_bad_memory": len(used_bad), "ok": not used_bad}
                print(s)
                sanity.append(s)
    ok = all(r["bit_identical"] for r in report) and all(s["ok"] for s in sanity)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"all_ok": ok, "equivalence": report, "active_oracle_sanity": sanity}, f, indent=1)
    print("ALL OK:", ok)


class _Null:
    def reset(self):
        pass


if __name__ == "__main__":
    main()
