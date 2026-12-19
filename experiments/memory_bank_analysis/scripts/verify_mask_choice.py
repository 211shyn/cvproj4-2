#!/usr/bin/env python
"""Check the mask-candidate choice probe / oracle (utils/mask_choice.py) on GPU.

1. Equivalence: mode="observe" must give bit-identical logits to an un-instrumented predictor
   (SAM 2 rule and SAMURAI rule), and must log chosen == default on every frame.
2. Oracle: mode="oracle" never picks a candidate with a lower GT score than the model's own choice,
   and changes the choice on some frames.

  CUDA_VISIBLE_DEVICES=3 python experiments/memory_bank_analysis/scripts/verify_mask_choice.py \
      --config experiments/memory_bank_analysis/configs/mask_oracle_full.yaml \
      --davis india --mose 006e6b64 --out experiments/memory_bank_analysis/results/mask_oracle_smoke/equivalence.json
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
    ap.add_argument("--davis", nargs="*", default=["india"])
    ap.add_argument("--mose", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.chdir(RI.REPO)
    cfg = RI.load_cfg(args.config)
    RI.check_gpu(cfg, print)
    import pandas as pd
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    from utils import datasets as D
    from utils.mask_choice import MaskChoiceSelector

    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    V = cfg["model"]["variants"]

    def mk(vname):
        v = V[vname]
        return build_sam2_video_predictor(cfg["model"][v["config"]], cfg["model"]["checkpoint"], device="cuda",
                                          apply_postprocessing=False, hydra_overrides_extra=list(v["overrides"]))

    videos = [("davis2017", v) for v in args.davis] + [("mose", v) for v in args.mose]
    eq, orc = [], []
    for vname in ("sam2", "samurai_objthr0"):
        plain = mk(vname)
        obs_p = mk(vname)
        obs = MaskChoiceSelector(obs_p, mode="observe").install()
        orc_p = mk(vname)
        ora = MaskChoiceSelector(orc_p, mode="oracle").install()
        for ds_name, video in videos:
            ds = cfg["datasets"][ds_name]
            spec = D.make_spec(ds_name, ds["root"], video, ds["img_sub"], ds["ann_sub"])
            gt = D.load_gt(spec)
            with torch.inference_mode(), ac():
                st = [p.init_state(video_path=spec.frames_dir) for p in (plain, obs_p, orc_p)]
            for oid in gt["obj_ids"]:
                m0 = gt["labels"][0] == oid
                a = RI.run_object(plain, _Null(), st[0], oid, m0, ac)
                b = RI.run_object(obs_p, _Null(), st[1], oid, m0, ac, gt_labels=gt["labels"])
                a = np.stack([a[f] for f in sorted(a)]).astype(np.float32)
                b = np.stack([b[f] for f in sorted(b)]).astype(np.float32)
                ob = pd.DataFrame(obs.rows)
                r = {"variant": vname, "video": video, "object_id": int(oid),
                     "max_abs_logit_diff": float(np.abs(a - b).max()), "bit_identical": bool(np.array_equal(a, b)),
                     "n_frames_logged": len(ob), "stages": ob.stage.value_counts().to_dict(),
                     "observe_chosen_eq_default": bool((ob.chosen_idx == ob.default_idx).all())}
                print(r, flush=True)
                eq.append(r)
                RI.run_object(orc_p, _Null(), st[2], oid, m0, ac, gt_labels=gt["labels"])
                od = pd.DataFrame(ora.rows)
                g = od[[c for c in od if c.startswith("gt_score_")]].to_numpy()
                gc = g[np.arange(len(od)), od.chosen_idx]
                gd = g[np.arange(len(od)), od.default_idx]
                ok = ~np.isnan(gc)
                s = {"variant": vname, "video": video, "object_id": int(oid), "n_frames": len(od),
                     "n_changed": int((od.chosen_idx != od.default_idx).sum()),
                     "n_chosen_worse_than_default": int((gc[ok] < gd[ok] - 1e-9).sum()),
                     "n_chosen_not_best": int((gc[ok] < np.nanmax(g[ok], axis=1) - 1e-9).sum())}
                s["ok"] = s["n_chosen_worse_than_default"] == 0 and s["n_chosen_not_best"] == 0
                print(s, flush=True)
                orc.append(s)
    ok = all(r["bit_identical"] and r["observe_chosen_eq_default"] for r in eq) and all(s["ok"] for s in orc)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"all_ok": ok, "observe_equivalence": eq, "oracle_sanity": orc}, f, indent=1)
    print("ALL OK:", ok)


class _Null:
    def reset(self):
        pass


if __name__ == "__main__":
    main()
