#!/usr/bin/env python
"""Consolidate per-(model, video) inference outputs into analysis tables (CPU only).

Inputs  (written by run_inference.py):
  features/<model>/<ds>/<video>/features_raw.npz, metadata/<model>/<ds>/<video>/{frames,selection}.csv.gz, jf.csv
Outputs:
  features/consolidated_<feature_type>.npz   raw + L2-normalised vectors, validity mask, feature_ids
  metadata/frames_all.csv.gz                 frame-level metadata (+ tracking state at each sensitivity threshold)
  metadata/feature_index_all.csv.gz          long format: one row per (feature_id, feature_type)
  metadata/selection_all.csv.gz              query-memory selection metadata
  metrics/jf_all.csv                         per-object J/F
If save_spatial_maps was on, vectors can be re-pooled from maskmem_spatial_fp16.npy with --repool.
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(EXP))
sys.path.insert(0, EXP)
from utils import datasets as D  # noqa
from utils.feature_extractor import l2_normalize  # noqa

FEATURES = ["maskmem_gap", "maskmem_mgap", "obj_ptr"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output-root", default=None)
    args = ap.parse_args()
    os.chdir(REPO)
    cfg = yaml.safe_load(open(args.config))
    root = args.output_root or cfg["output_root"]
    L = cfg["labels"]
    frames, sels, jfs = [], [], []
    vecs = {k: [] for k in FEATURES}
    ids = []
    done = sorted(glob.glob(os.path.join(root, "features", "*", "*", "*", "done")))
    for d in done:
        fdir = os.path.dirname(d)
        model, ds, video = fdir.split(os.sep)[-3:]
        mdir = os.path.join(root, "metadata", model, ds, video)
        z = np.load(os.path.join(fdir, "features_raw.npz"))
        fr = pd.read_csv(os.path.join(mdir, "frames.csv.gz"))
        # ---- feature <-> metadata alignment check
        if list(z["feature_ids"]) != list(fr["feature_id"]):
            raise RuntimeError(f"feature/metadata misalignment in {fdir}")
        frames.append(fr)
        ids += list(z["feature_ids"])
        for k in FEATURES:
            vecs[k].append(z[k])
        sp = os.path.join(mdir, "selection.csv.gz")
        if os.path.getsize(sp) > 0:
            try:
                sels.append(pd.read_csv(sp))
            except pd.errors.EmptyDataError:
                pass
        jfs.append(pd.read_csv(os.path.join(mdir, "jf.csv")))
    if not frames:
        raise SystemExit(f"no finished runs under {root}")
    F = pd.concat(frames, ignore_index=True)
    # ---- tracking state at each failure threshold (sensitivity), GT used post hoc
    for thr in L["failure_iou_sensitivity"]:
        col = f"tracking_state_fail{thr}"
        F[col] = ""
        for _, g in F.groupby(["model_name", "dataset_name", "video_name", "object_id"]):
            g = g.sort_values("frame_index")
            st = D.tracking_states(g["ground_truth_iou"].astype(float).fillna(np.nan).values,
                                   g["gt_present"].astype(bool).values, thr, L["recovery_iou"], L["recovery_window"])
            F.loc[g.index, col] = st
    os.makedirs(os.path.join(root, "metadata"), exist_ok=True)
    os.makedirs(os.path.join(root, "metrics"), exist_ok=True)
    F.to_csv(os.path.join(root, "metadata", "frames_all.csv.gz"), index=False)
    long = []
    for k in FEATURES:
        raw = np.concatenate(vecs[k]).astype(np.float32)
        valid = ~np.isnan(raw).any(axis=1)
        if k == "maskmem_mgap":
            assert np.array_equal(~valid, F["is_empty_mask"].astype(bool).values), "empty-mask flag mismatch"
        np.savez_compressed(os.path.join(root, "features", f"consolidated_{k}.npz"), feature_ids=np.array(ids),
                            raw=raw, l2=l2_normalize(raw), valid=valid)
        long.append(pd.DataFrame({"feature_id": ids, "feature_type": k, "dim": raw.shape[1], "valid": valid,
                                  "pooling": {"maskmem_gap": "global_average", "maskmem_mgap": "mask_guided_average",
                                              "obj_ptr": "none"}[k]}))
    pd.concat(long).to_csv(os.path.join(root, "metadata", "feature_index_all.csv.gz"), index=False)
    S = pd.concat(sels, ignore_index=True) if sels else pd.DataFrame()
    S.to_csv(os.path.join(root, "metadata", "selection_all.csv.gz"), index=False)
    J = pd.concat(jfs, ignore_index=True)
    J.to_csv(os.path.join(root, "metrics", "jf_all.csv"), index=False)
    summary = {"runs": len(done), "frame_rows": len(F), "selection_rows": len(S),
               "empty_masks_by_model": F.groupby("model_name")["is_empty_mask"].sum().astype(int).to_dict(),
               "feature_dims": {k: int(np.concatenate(vecs[k]).shape[1]) for k in FEATURES},
               "maskmem_shape": F["feature_shape_maskmem"].unique().tolist(),
               "obj_ptr_shape": F["feature_shape_obj_ptr"].unique().tolist()}
    json.dump(summary, open(os.path.join(root, "metadata", "consolidation_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
