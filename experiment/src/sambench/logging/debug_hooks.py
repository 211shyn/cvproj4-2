"""Non-invasive SAMURAI internals logger (``--debug``).

Nothing in ``sam2/`` is edited.  Instead the logger *wraps* five bound methods of the
live predictor instance and forwards every call and return value untouched:

====================================  =====================================================
wrapped method                        what we read
====================================  =====================================================
``_prepare_memory_conditioned_features``  frame index; memory frames (see caveat below)
``_forward_sam_heads``                    3 candidate IoUs, object score, candidate boxes,
                                          selected candidate, KF-IoU of the selected mask
``kf.predict``                            Kalman-predicted box (xyxy, 1024-space)
``kf.compute_iou``                        per-candidate KF-IoU (only computed after the
                                          ``stable_frames_threshold`` warm-up)
``kf.update``                             counted (update happened this frame)
====================================  =====================================================

Coordinates of boxes recorded here are in the model's 1024x1024 input space (SAM 2 resizes
frames to a square), because that is the space the Kalman filter works in.  Multiply by
``(W/1024, H/1024)`` to get pixels of the original frame (``analysis`` does this).

Caveat -- memory frames: the *selection of memory frames happens inside*
``_prepare_memory_conditioned_features`` and is not returned, so
:func:`memory_frames_for` **re-computes** it with the same rules (read-only, from the
same ``output_dict``).  It mirrors lines 663-718 of ``sam2_base.py`` at this repo's commit;
if that code changes the mirror must be updated (``tests/test_debug_hooks.py`` checks that
the mirror is consistent with the model's own behaviour on real frames when a GPU is present).

Ground-truth IoU is deliberately **not** recorded here -- it is joined afterwards by
``analyze_results.py`` so that no GT can influence tracking.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np


def memory_frames_for(model, frame_idx: int, is_init_cond_frame: bool, output_dict,
                      track_in_reverse: bool = False) -> dict:
    """Mirror of the memory-frame selection in ``_prepare_memory_conditioned_features``."""
    from sam2.modeling.sam2_base import select_closest_cond_frames

    if is_init_cond_frame or model.num_maskmem == 0:
        return {"cond": [], "mem": []}
    cond_outputs = output_dict["cond_frame_outputs"]
    selected_cond, unselected_cond = select_closest_cond_frames(
        frame_idx, cond_outputs, model.max_cond_frames_in_attn)
    non_cond = output_dict["non_cond_frame_outputs"]
    mem: list[tuple[int, int]] = []              # (t_pos, absolute frame index)
    stride = model.memory_temporal_stride_for_eval

    if model.samurai_mode:
        valid: list[int] = []
        if frame_idx > 1:
            for i in range(frame_idx - 1, 1, -1):
                o = non_cond.get(i)
                if o is None:
                    continue
                iou_score = o["best_iou_score"]
                obj_score = o["object_score_logits"]
                kf_score = o["kf_score"] if "kf_score" in o else None
                if (iou_score.item() > model.memory_bank_iou_threshold
                        and obj_score.item() > model.memory_bank_obj_score_threshold
                        and (kf_score is None or kf_score.item() > model.memory_bank_kf_score_threshold)):
                    valid.insert(0, i)
                if len(valid) >= model.max_obj_ptrs_in_encoder - 1:
                    break
        if frame_idx - 1 not in valid:
            valid.append(frame_idx - 1)
        for t_pos in range(1, model.num_maskmem):
            idx = t_pos - model.num_maskmem
            if idx < -len(valid):
                continue
            f = valid[idx]
            if non_cond.get(f) is not None or unselected_cond.get(f) is not None:
                mem.append((t_pos, f))
    else:
        for t_pos in range(1, model.num_maskmem):
            t_rel = model.num_maskmem - t_pos
            if t_rel == 1:
                prev = frame_idx - t_rel if not track_in_reverse else frame_idx + t_rel
            elif not track_in_reverse:
                prev = ((frame_idx - 2) // stride) * stride - (t_rel - 2) * stride
            else:
                prev = -(-(frame_idx + 2) // stride) * stride + (t_rel - 2) * stride
            if non_cond.get(prev) is not None or unselected_cond.get(prev) is not None:
                mem.append((t_pos, prev))
    return {"cond": sorted(int(k) for k in selected_cond.keys()), "mem": mem}


def _boxes_from_candidates(high_res_multimasks) -> list[list[int]]:
    """xyxy of each candidate mask (>0) in 1024-space, [0,0,0,0] when empty."""
    import torch
    m = (high_res_multimasks[0] > 0.0)                    # (K, H, W)
    rows = m.any(dim=2)                                   # (K, H)
    cols = m.any(dim=1)                                   # (K, W)
    out = []
    for k in range(m.shape[0]):
        r = torch.nonzero(rows[k]).flatten()
        if r.numel() == 0:
            out.append([0, 0, 0, 0])
            continue
        c = torch.nonzero(cols[k]).flatten()
        out.append([int(c[0]), int(r[0]), int(c[-1]), int(r[-1])])
    return out


class SamuraiDebugLogger:
    """Attach to a ``SAM2VideoPredictor``; collect one record per tracked frame."""

    def __init__(self, model):
        self.model = model
        self.records: list[dict] = []
        self._cur: dict | None = None
        self._orig: dict = {}
        self._attached = False

    # ------------------------------------------------------------------ plumbing
    def attach(self) -> "SamuraiDebugLogger":
        if self._attached:
            return self
        m = self.model
        self._orig = {
            "prep": m._prepare_memory_conditioned_features,
            "heads": m._forward_sam_heads,
            "kf_predict": m.kf.predict,
            "kf_update": m.kf.update,
            "kf_iou": m.kf.compute_iou,
            "kf_missing": getattr(m.kf, "observe_missing", None),
        }
        sig = inspect.signature(self._orig["prep"])

        def prep(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            a = bound.arguments
            try:
                mem = memory_frames_for(m, a["frame_idx"], a["is_init_cond_frame"],
                                        a["output_dict"], a.get("track_in_reverse", False))
            except Exception as e:                       # logging must never break tracking
                mem = {"error": repr(e)}
            self._cur = {
                "frame_idx": int(a["frame_idx"]),
                "is_init_cond_frame": bool(a["is_init_cond_frame"]),
                "samurai_mode": bool(m.samurai_mode),
                "stable_frames_before": int(m.stable_frames),
                "kf_initialised_before": m.kf_mean is not None,
                "memory_frames": mem,
                "kf_predicted_xyxy_1024": None, "kf_ious_candidates": None, "kf_updated": False,
                "motion_model": getattr(m, "motion_model", "cv"),
            }
            if getattr(m.kf, "is_adaptive", False) or getattr(m, "motion_model", "cv") != "cv":
                self._cur["motion_info"] = None               # filled by kf.update / observe_missing
            return self._orig["prep"](*args, **kwargs)

        def kf_predict(mean, cov):
            q_used = getattr(m.kf, "q_scale", None)
            out = self._orig["kf_predict"](mean, cov)
            if self._cur is not None and q_used is not None and "motion_info" in self._cur:
                self._cur["q_scale_used_in_predict"] = float(q_used)
            if self._cur is not None:
                try:
                    self._cur["kf_predicted_xyxy_1024"] = [
                        float(v) for v in m.kf.xyah_to_xyxy(out[0][:4])]
                except Exception as e:
                    self._cur["kf_predicted_xyxy_1024"] = {"error": repr(e)}
            return out

        def kf_update(mean, cov, meas, *args, **kwargs):
            out = self._orig["kf_update"](mean, cov, meas, *args, **kwargs)
            if self._cur is not None:
                self._cur["kf_updated"] = True
                info = getattr(m.kf, "last_info", None)
                if "motion_info" in self._cur and info is not None:
                    self._cur["motion_info"] = {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                                                for k, v in info.items()}
                    self._cur["kf_measurement_xyah"] = [float(v) for v in np.asarray(meas).ravel()]
                    if info.get("valid") is False:            # rejected inside update()
                        self._cur["kf_updated"] = False
            return out

        def kf_missing(*args, **kwargs):
            out = self._orig["kf_missing"](*args, **kwargs)
            if self._cur is not None and "motion_info" in self._cur:
                info = getattr(m.kf, "last_info", None)
                if info is not None and info.get("valid") is False:
                    self._cur["motion_info"] = dict(info)
            return out

        def kf_iou(pred_bbox, bboxes):
            out = self._orig["kf_iou"](pred_bbox, bboxes)
            if self._cur is not None:
                self._cur["kf_ious_candidates"] = [float(v) for v in np.asarray(out).ravel()]
            return out

        def heads(*args, **kwargs):
            out = self._orig["heads"](*args, **kwargs)
            cur = self._cur
            if cur is not None:
                self._cur = None
                try:
                    self._finalize(cur, out)
                except Exception as e:
                    cur["debug_error"] = repr(e)
                self.records.append(cur)
            return out

        m._prepare_memory_conditioned_features = prep
        m._forward_sam_heads = heads
        m.kf.predict, m.kf.update, m.kf.compute_iou = kf_predict, kf_update, kf_iou
        if self._orig["kf_missing"] is not None:
            m.kf.observe_missing = kf_missing
        self._attached = True
        return self

    def detach(self) -> None:
        if not self._attached:
            return
        m = self.model
        # remove the instance-level shadows so the class' own methods are used again
        for obj, name in ((m, "_prepare_memory_conditioned_features"), (m, "_forward_sam_heads"),
                          (m.kf, "predict"), (m.kf, "update"), (m.kf, "compute_iou"),
                          (m.kf, "observe_missing")):
            obj.__dict__.pop(name, None)
        self._attached = False

    def _finalize(self, cur: dict, out) -> None:
        m = self.model
        (_, high_res_multi, ious, _, high_res_masks, _, object_score_logits, _, kf_sel) = out
        cur["multimask_output"] = bool(high_res_multi.shape[1] > 1)
        cur["ious"] = [float(v) for v in ious[0].float().cpu().tolist()]
        cur["object_score_logit"] = float(object_score_logits.reshape(-1)[0].float().cpu())
        sel = 0
        for k in range(high_res_multi.shape[1]):
            import torch
            if torch.equal(high_res_masks[0, 0], high_res_multi[0, k]):
                sel = k
                break
        cur["selected_idx"] = sel
        cur["selected_iou"] = cur["ious"][sel]
        cur["kf_iou_selected"] = None if kf_sel is None else float(kf_sel.float().cpu())
        cur["candidate_boxes_xyxy_1024"] = _boxes_from_candidates(high_res_multi)
        cur["stable_frames_after"] = int(m.stable_frames)
        cur["kf_score_weight"] = float(m.kf_score_weight)
        if cur["samurai_mode"] and cur["multimask_output"]:
            sb = cur["stable_frames_before"]
            if (not cur["kf_initialised_before"]) or sb == 0:
                cur["kf_branch"] = "init"
            elif sb < m.stable_frames_threshold:
                cur["kf_branch"] = "warmup"
            else:
                cur["kf_branch"] = "kf_weighted"
        else:
            cur["kf_branch"] = None

    # ------------------------------------------------------------------- results
    def begin_sequence(self) -> None:
        self.records = []
        self._cur = None

    def save_jsonl(self, path: str | Path, header: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w") as f:
            if header:
                f.write(json.dumps({"_header": header}) + "\n")
            for r in self.records:
                f.write(json.dumps(r) + "\n")
        tmp.replace(path)


def load_jsonl(path: str | Path) -> tuple[dict | None, list[dict]]:
    header, recs = None, []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if "_header" in d:
                header = d["_header"]
            else:
                recs.append(d)
    return header, recs
