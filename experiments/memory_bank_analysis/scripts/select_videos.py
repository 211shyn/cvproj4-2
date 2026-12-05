#!/usr/bin/env python
"""Pick pilot videos from GT statistics ONLY (no model output is read) -- fixed rule.

Per video (max over objects):
  occ     : fraction of frames with proxy occlusion or absence (GT area drop / zero area)
  speed   : mean per-frame centroid displacement / image diagonal
  scale   : log(max area / min non-zero area)
  n_obj   : number of objects in the first frame
Rule (applied in this order, no video picked twice):
  1. occlusion      = argmax occ
  2. fast_motion    = argmax speed
  3. appearance/scale change = argmax scale
  4. multi_object   = argmax n_obj (ties -> larger occ)
  5. normal         = argmin (rank(occ)+rank(speed)+rank(scale))
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from utils import datasets as D  # noqa


def video_stats(root, video, img_sub, ann_sub, drop=0.5, window=10):
    spec = D.make_spec("x", root, video, img_sub, ann_sub)
    gt = D.load_gt(spec)
    labels = [l for l in gt["labels"]]
    H, W = labels[0].shape
    diag = np.hypot(H, W)
    occs, speeds, scales = [], [], []
    for o in gt["obj_ids"]:
        areas = D.gt_area_series(labels, o)
        occ = D.occlusion_proxy(areas, drop, window)
        occs.append(float(np.mean(occ >= 1)))
        cs = []
        for l in labels:
            if l is None:
                cs.append(None); continue
            ys, xs = np.nonzero(l == o)
            cs.append((ys.mean(), xs.mean()) if len(ys) else None)
        d = [np.hypot(a[0] - b[0], a[1] - b[1]) / diag for a, b in zip(cs[:-1], cs[1:]) if a and b]
        speeds.append(float(np.mean(d)) if d else 0.0)
        nz = areas[(areas > 0) & ~np.isnan(areas)]
        scales.append(float(np.log(nz.max() / nz.min())) if len(nz) else 0.0)
    return {"video": video, "n_frames": len(labels), "n_obj": len(gt["obj_ids"]), "occ": max(occs),
            "speed": max(speeds), "scale": max(scales)}


def select(stats, k=5):
    chosen, why = [], {}
    def pick(key, reason, reverse=True, tieb=None):
        cand = [s for s in stats if s["video"] not in chosen]
        cand.sort(key=lambda s: (s[key], s[tieb] if tieb else 0), reverse=reverse)
        chosen.append(cand[0]["video"]); why[cand[0]["video"]] = reason
    pick("occ", "occlusion (max proxy-occluded/absent frame fraction)")
    pick("speed", "fast_motion (max mean centroid speed)")
    pick("scale", "appearance_scale_change (max log area ratio)")
    pick("n_obj", "multi_object (max #objects)", tieb="occ")
    for key in ("occ", "speed", "scale"):
        order = np.argsort(np.argsort([s[key] for s in stats]))
        for s, r in zip(stats, order):
            s["_rank_" + key] = int(r)
    cand = [s for s in stats if s["video"] not in chosen]
    cand.sort(key=lambda s: s["_rank_occ"] + s["_rank_speed"] + s["_rank_scale"])
    chosen.append(cand[0]["video"]); why[cand[0]["video"]] = "normal (min summed difficulty rank)"
    return chosen[:k], why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--img-sub", default="JPEGImages")
    ap.add_argument("--ann-sub", default="Annotations")
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--pool-size", type=int, default=None, help="random candidate pool (seeded) for big splits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--full-sample", type=int, default=None, help="also write a seeded random sample of this size")
    args = ap.parse_args()
    vids = D.list_videos("x", args.root, args.split_file, args.img_sub)
    vids = [v for v in vids if v not in args.exclude]
    rng = np.random.default_rng(args.seed)
    if args.full_sample:
        full = sorted(rng.choice(vids, size=min(args.full_sample, len(vids)), replace=False).tolist())
        with open(args.out.replace(".txt", "_full.txt"), "w") as f:
            f.write("\n".join(full) + "\n")
        pool = full if not args.pool_size else full[: args.pool_size]
    else:
        pool = vids if not args.pool_size else sorted(rng.choice(vids, size=args.pool_size, replace=False).tolist())
    stats = [video_stats(args.root, v, args.img_sub, args.ann_sub) for v in pool]
    chosen, why = select(stats)
    with open(args.out, "w") as f:
        f.write("\n".join(chosen) + "\n")
    with open(args.out.replace(".txt", "_selection.json"), "w") as f:
        json.dump({"rule": __doc__, "seed": args.seed, "pool": pool, "chosen": chosen, "reason": why,
                   "stats": stats}, f, indent=1)
    for v in chosen:
        print(v, why[v], [s for s in stats if s["video"] == v][0])


if __name__ == "__main__":
    main()
