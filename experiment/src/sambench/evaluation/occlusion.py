"""Occlusion / re-appearance analysis based only on LaSOT's own annotations.

What the annotations give us directly:

* ``full_occlusion.txt`` / ``out_of_view.txt`` -> per-frame "target absent" flags.
  From them we can derive *absence segments* and *re-appearance frames*.

What they do NOT give us (so nothing is auto-classified here):

* partial occlusion, fast motion, camera motion.  LaSOT publishes per-sequence
  attribute labels for those; they must be supplied externally (see
  ``--attributes-file`` in ``analyze_results.py``) -- never inferred.

The re-appearance accuracy windows (10 / 30 / 50 frames) are *our* definition, not
an official LaSOT metric: for each re-appearance frame r we take the frames
[r, r + k) (clipped at the sequence end or the next absence) and report the mean IoU
and the fraction of frames with IoU > 0.5 against the GT.
"""
from __future__ import annotations

import numpy as np

WINDOWS = (10, 30, 50)


def absence_segments(visible: np.ndarray) -> list[tuple[int, int]]:
    """Half-open [start, end) segments where the target is absent."""
    v = np.asarray(visible, dtype=bool)
    segs, start = [], None
    for i, ok in enumerate(v):
        if not ok and start is None:
            start = i
        elif ok and start is not None:
            segs.append((start, i))
            start = None
    if start is not None:
        segs.append((start, len(v)))
    return segs


def reappearance_frames(visible: np.ndarray) -> list[int]:
    """Frames where the target becomes visible again after an absence (never frame 0)."""
    return [end for (_, end) in absence_segments(visible) if end < len(visible)]


def reappearance_accuracy(iou: np.ndarray, visible: np.ndarray, windows=WINDOWS) -> dict:
    """Per-window accuracy after re-appearance, aggregated over all events in a sequence.

    ``iou`` must be per-frame IoU against GT (e.g. ``SequenceErrors.iou``).
    Returns ``{"n_events": int, "w10": {"mean_iou":..,"success_50":..}, ...}``;
    values are ``None`` when the sequence has no re-appearance event.
    """
    iou = np.asarray(iou, dtype=np.float64)
    vis = np.asarray(visible, dtype=bool)
    events = reappearance_frames(vis)
    out: dict = {"n_events": len(events)}
    for k in windows:
        vals: list[float] = []
        for r in events:
            end = min(r + k, len(vis))
            # stop at the next absence so a second occlusion does not pollute the window
            nxt = np.flatnonzero(~vis[r:end])
            if nxt.size:
                end = r + int(nxt[0])
            if end > r:
                vals.extend(np.clip(iou[r:end], 0.0, None).tolist())
        if vals:
            a = np.asarray(vals)
            out[f"w{k}"] = {"mean_iou": float(a.mean()), "success_50": float((a > 0.5).mean()),
                            "n_frames": int(a.size)}
        else:
            out[f"w{k}"] = None
    return out
