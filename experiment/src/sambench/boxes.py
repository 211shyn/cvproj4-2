"""Bounding-box helpers.

Two coordinate conventions are used in this project and they are easy to mix up:

* ``xywh``: (x, y, width, height), top-left corner + size.  LaSOT ground truth,
  the prediction files and the evaluation code all use this.
* ``xyxy``: (x1, y1, x2, y2), top-left and bottom-right corners.  SAM 2's
  ``add_new_points_or_box(box=...)`` takes this.

All functions here are pure numpy and accept a single box (shape ``(4,)``) or a
batch (shape ``(N, 4)``).
"""
from __future__ import annotations

import numpy as np


def xywh_to_xyxy(box):
    b = np.asarray(box, dtype=np.float64)
    out = b.copy()
    out[..., 2] = b[..., 0] + b[..., 2]
    out[..., 3] = b[..., 1] + b[..., 3]
    return out


def xyxy_to_xywh(box):
    b = np.asarray(box, dtype=np.float64)
    out = b.copy()
    out[..., 2] = b[..., 2] - b[..., 0]
    out[..., 3] = b[..., 3] - b[..., 1]
    return out


def prompt_box_from_gt(gt_xywh_first) -> tuple[int, int, int, int]:
    """First-frame GT (xywh) -> SAM 2 box prompt (xyxy, ints).

    Mirrors ``load_lasot_gt`` in ``scripts/main_inference.py`` (integer cast,
    ``x2 = x + w``).  Raises on non-positive size so a bad prompt never silently
    reaches the model.
    """
    x, y, w, h = (float(v) for v in gt_xywh_first)
    if not (w > 0 and h > 0):
        raise ValueError(f"first-frame GT has non-positive size: {gt_xywh_first!r}")
    x, y, w, h = int(round(x)), int(round(y)), int(round(w)), int(round(h))
    return (x, y, x + w, y + h)


def mask_to_xywh(mask) -> list[int]:
    """Binary mask -> tight box ``[x, y, w, h]`` exactly like the official scripts.

    The official SAMURAI inference script uses ``w = x_max - x_min`` (i.e. no +1),
    so the box is one pixel narrower/shorter than the inclusive pixel extent.  We
    keep that behaviour so predictions are comparable with the paper pipeline.
    An empty mask yields ``[0, 0, 0, 0]``.
    """
    m = np.asarray(mask).astype(bool)
    if m.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {m.shape}")
    ys = np.flatnonzero(m.any(axis=1))
    if ys.size == 0:
        return [0, 0, 0, 0]
    xs = np.flatnonzero(m.any(axis=0))
    y_min, y_max = int(ys[0]), int(ys[-1])
    x_min, x_max = int(xs[0]), int(xs[-1])
    return [x_min, y_min, x_max - x_min, y_max - y_min]


def scale_xyxy(box, sx: float, sy: float):
    b = np.asarray(box, dtype=np.float64).copy()
    b[..., [0, 2]] *= sx
    b[..., [1, 3]] *= sy
    return b
