"""Frame overlays: GT (green), SAM 2.1 (blue), SAMURAI (red), Kalman prediction (yellow).

OpenCV uses BGR, so the tuples below are (B, G, R).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

GT_COLOR = (0, 200, 0)
MODEL_COLORS = {"sam2": (200, 90, 20), "samurai": (50, 50, 230),   # blue, red (BGR)
                "samurai-ca": (143, 157, 42), "samurai-adaptive-cv": (59, 160, 233),
                "samurai-adaptive-ca": (147, 76, 106)}
KF_COLOR = (0, 215, 255)                                           # yellow
CAND_COLOR = (200, 200, 200)
SEL_COLOR = (255, 0, 255)


def put_text(img, text, org, color=(255, 255, 255), scale=0.5):
    """Text with a dark outline so it stays readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _color(tag: str):
    return MODEL_COLORS.get(tag.split("_")[0], (180, 120, 0))


def _short(tag: str) -> str:
    return {"sam2": "SAM2.1", "samurai": "SAMURAI", "samurai-ca": "CA-SAMURAI",
            "samurai-adaptive-cv": "A-SAMURAI", "samurai-adaptive-ca": "ACA-SAMURAI"}.get(tag.split("_")[0], tag)


def draw_box_xywh(img, box, color, thick=2, label=None):
    x, y, w, h = [int(round(v)) for v in box]
    if w <= 0 and h <= 0:
        return
    cv2.rectangle(img, (x, y), (x + w, y + h), color, thick)
    if label:
        put_text(img, label, (x + 2, max(12, y - 4)), color)


def draw_box_xyxy(img, box, color, thick=2):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)


def legend(img, tags, extra_lines=()):
    y = 18
    items = [("GT", GT_COLOR)] + [(_short(t), _color(t)) for t in tags]
    for text, c in items:
        cv2.rectangle(img, (6, y - 10), (18, y + 2), c, -1)
        put_text(img, text, (24, y))
        y += 18
    for line in extra_lines:
        put_text(img, line, (6, y), scale=0.45)
        y += 16


def compose(img, gt, preds: dict[str, np.ndarray], i: int, visible: bool = True, extra_lines=()):
    out = img.copy()
    if visible:
        draw_box_xywh(out, gt[i], GT_COLOR, 2)
    for tag, p in preds.items():
        draw_box_xywh(out, p[i], _color(tag), 2)
    legend(out, list(preds), [f"frame {i + 1}" + ("" if visible else "  (target absent)"), *extra_lines])
    return out


def _resize(img, max_w):
    h, w = img.shape[:2]
    if w <= max_w:
        return img
    s = max_w / w
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def render_comparison_video(seq, preds, out_path: Path, max_w=960, fps=30, stride=1) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    first = _resize(cv2.imread(str(seq.frame_path(0))), max_w)
    scale = first.shape[1] / seq.frame_size[1]
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (first.shape[1], first.shape[0]))
    vis = seq.target_visible
    for i in range(0, seq.num_frames, stride):
        img = cv2.imread(str(seq.frame_path(i)))
        if img is None:
            continue
        img = _resize(img, max_w)
        g = seq.gt * scale
        ps = {t: p * scale for t, p in preds.items()}
        vw.write(compose(img, g, ps, i, bool(vis[i])))
    vw.release()
    return out_path


def render_comparison_images(seq, preds, out_dir: Path, n=6, max_w=960) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = np.unique(np.linspace(0, seq.num_frames - 1, n).round().astype(int))
    paths = []
    for i in idx:
        img = cv2.imread(str(seq.frame_path(int(i))))
        if img is None:
            continue
        img = _resize(img, max_w)
        scale = img.shape[1] / seq.frame_size[1]
        out = compose(img, seq.gt * scale, {t: p * scale for t, p in preds.items()}, int(i),
                      bool(seq.target_visible[i]))
        p = out_dir / f"{seq.name}_f{int(i) + 1:05d}.jpg"
        cv2.imwrite(str(p), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths.append(p)
    return paths


def pick_failure_frames(iou_a: np.ndarray, iou_b: np.ndarray, valid: np.ndarray, k=3, min_gap=15) -> list[int]:
    """Frames with the largest |IoU_b - IoU_a| among valid frames, at least ``min_gap`` apart.
    Both signs are included (b much better AND b much worse)."""
    d = np.where(valid, np.abs(iou_b - iou_a), -1.0)
    picked: list[int] = []
    for i in np.argsort(-d):
        if d[i] <= 0.2:
            break
        if all(abs(int(i) - j) >= min_gap for j in picked):
            picked.append(int(i))
        if len(picked) >= k:
            break
    return sorted(picked)


def render_failure_frame(seq, i: int, preds: dict[str, np.ndarray], ious: dict[str, np.ndarray],
                         debug_rec: dict | None, out_path: Path, max_w=1100) -> Path:
    """One annotated frame: GT, both predictions, IoUs, and (if a debug log exists) the Kalman
    prediction, the three candidate masks' boxes, the selected candidate and scores."""
    img = cv2.imread(str(seq.frame_path(i)))
    img = _resize(img, max_w)
    H, W = seq.frame_size
    sc = img.shape[1] / W
    out = compose(img, seq.gt * sc, {t: p * sc for t, p in preds.items()}, i, bool(seq.target_visible[i]))
    lines = [f"IoU {_short(t)}: {ious[t][i]:.2f}" for t in preds]
    if debug_rec:
        sx, sy = img.shape[1] / 1024.0, img.shape[0] / 1024.0   # model space -> drawn image
        for k, b in enumerate(debug_rec.get("candidate_boxes_xyxy_1024", [])):
            if k == debug_rec.get("selected_idx"):
                continue
            draw_box_xyxy(out, [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], CAND_COLOR, 1)
        sel = debug_rec.get("selected_idx")
        cb = debug_rec.get("candidate_boxes_xyxy_1024", [])
        if sel is not None and sel < len(cb):
            b = cb[sel]
            draw_box_xyxy(out, [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], SEL_COLOR, 1)
        kf = debug_rec.get("kf_predicted_xyxy_1024")
        if isinstance(kf, list):
            draw_box_xyxy(out, [kf[0] * sx, kf[1] * sy, kf[2] * sx, kf[3] * sy], KF_COLOR, 2)
        lines += [
            f"SAMURAI branch: {debug_rec.get('kf_branch')}  selected cand #{sel}",
            "pred IoU cands: " + ", ".join(f"{v:.2f}" for v in debug_rec.get("ious", [])),
            "KF IoU cands:   " + (", ".join(f"{v:.2f}" for v in debug_rec["kf_ious_candidates"])
                                  if debug_rec.get("kf_ious_candidates") else "n/a (warm-up)"),
            f"object score logit: {debug_rec.get('object_score_logit', float('nan')):.2f}",
            "yellow=Kalman pred, magenta=selected cand, grey=other cands",
        ]
    y = 18 + 18 * (1 + len(preds)) + 16
    for line in lines:
        put_text(out, line, (6, y), scale=0.45)
        y += 16
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out_path
