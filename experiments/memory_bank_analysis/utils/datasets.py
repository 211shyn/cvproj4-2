"""DAVIS-2017 / MOSE (DAVIS-format) loaders and GT-derived per-frame labels."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from PIL import Image


@dataclass
class VideoSpec:
    dataset: str
    name: str
    frames_dir: str
    ann_dir: str
    frame_names: List[str]


def list_videos(dataset: str, root: str, split_file: Optional[str] = None, img_sub="JPEGImages", ann_sub="Annotations") -> List[str]:
    if split_file:
        with open(split_file) as f:
            return [l.strip() for l in f if l.strip()]
    d = os.path.join(root, img_sub)
    # skip macOS resource-fork entries ("._name") shipped inside the MOSE archive
    return sorted(v for v in os.listdir(d) if not v.startswith(".") and os.path.isdir(os.path.join(d, v)))


def make_spec(dataset: str, root: str, video: str, img_sub="JPEGImages", ann_sub="Annotations") -> VideoSpec:
    fdir = os.path.join(root, img_sub, video)
    adir = os.path.join(root, ann_sub, video)
    names = sorted(os.path.splitext(p)[0] for p in os.listdir(fdir)
                   if p.lower().endswith((".jpg", ".jpeg")) and not p.startswith("."))
    names.sort(key=lambda s: int(s) if s.isdigit() else s)
    return VideoSpec(dataset, video, fdir, adir, names)


def load_label_map(path: str) -> np.ndarray:
    return np.array(Image.open(path)).astype(np.uint8)


def load_gt(spec: VideoSpec) -> Dict[str, object]:
    """Returns {'labels': [T,H,W] uint8 or None-per-frame list, 'obj_ids': sorted ids in frame 0}.

    Frames with no annotation file are recorded as missing (None) and are not evaluable.
    """
    labels = []
    missing = []
    for i, n in enumerate(spec.frame_names):
        p = os.path.join(spec.ann_dir, n + ".png")
        if os.path.exists(p):
            labels.append(load_label_map(p))
        else:
            labels.append(None)
            missing.append(i)
    if labels[0] is None:
        raise FileNotFoundError(f"{spec.name}: no first-frame annotation")
    first = labels[0]
    obj_ids = sorted(int(v) for v in np.unique(first) if v not in (0, 255))
    return {"labels": labels, "obj_ids": obj_ids, "missing_frames": missing}


def palette_of(spec: VideoSpec):
    img = Image.open(os.path.join(spec.ann_dir, spec.frame_names[0] + ".png"))
    return img.getpalette()


# ------------------------------------------------------------------ GT-derived labels
def gt_area_series(labels, obj_id: int) -> np.ndarray:
    return np.array([np.nan if l is None else float((l == obj_id).sum()) for l in labels])


def occlusion_proxy(areas: np.ndarray, drop_ratio: float = 0.5, window: int = 10) -> np.ndarray:
    """PROXY occlusion label from GT mask area (DAVIS / MOSE ship no occlusion annotation).

    0 = visible, 1 = partially occluded proxy (area < drop_ratio * running max of the previous
    `window` frames), 2 = fully absent (GT area 0).  NaN area (no annotation) -> -1.
    This is a heuristic: an area drop can also come from scale change or leaving the frame.
    """
    T = len(areas)
    lab = np.zeros(T, dtype=int)
    for t in range(T):
        a = areas[t]
        if np.isnan(a):
            lab[t] = -1
            continue
        if a == 0:
            lab[t] = 2
            continue
        prev = areas[max(0, t - window):t]
        prev = prev[~np.isnan(prev)]
        if len(prev) and np.max(prev) > 0 and a < drop_ratio * np.max(prev):
            lab[t] = 1
    return lab


def occlusion_phases(occ: np.ndarray, margin: int = 5) -> np.ndarray:
    """Map occlusion-proxy labels to phases: normal / before / during / after (strings)."""
    T = len(occ)
    phase = np.array(["normal"] * T, dtype=object)
    during = occ >= 1
    phase[during] = "during_occlusion"
    # events = maximal runs of `during`
    t = 0
    while t < T:
        if during[t]:
            s = t
            while t < T and during[t]:
                t += 1
            e = t  # exclusive
            for k in range(max(0, s - margin), s):
                if phase[k] == "normal":
                    phase[k] = "before_occlusion"
            for k in range(e, min(T, e + margin)):
                if phase[k] == "normal":
                    phase[k] = "after_occlusion"
        else:
            t += 1
    return phase


def tracking_states(ious: np.ndarray, gt_present: np.ndarray, fail_thr: float = 0.3, recover_thr: float = 0.5,
                    recovery_window: int = 5) -> np.ndarray:
    """Per-frame tracking state from GT IoU (GT used only post hoc).

    'gt_absent'          : no GT object in the frame (kept apart from failures)
    'tracking_failure'   : GT present and IoU < fail_thr
    'tracking_recovery'  : first `recovery_window` frames with IoU >= recover_thr after a failure
    'normal_tracking'    : everything else with GT present
    """
    T = len(ious)
    st = np.array(["normal_tracking"] * T, dtype=object)
    in_fail = False
    rec_left = 0
    for t in range(T):
        if not gt_present[t]:
            st[t] = "gt_absent"
            continue
        v = ious[t]
        if np.isnan(v) or v < fail_thr:
            st[t] = "tracking_failure"
            in_fail = True
            rec_left = 0
            continue
        if in_fail and v < recover_thr:
            st[t] = "partial_recovery"  # above failure threshold, not yet recovered
            continue
        if in_fail and v >= recover_thr:
            in_fail = False
            rec_left = recovery_window
        if rec_left > 0:
            st[t] = "tracking_recovery"
            rec_left -= 1
    return st
