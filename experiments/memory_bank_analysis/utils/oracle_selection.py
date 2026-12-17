"""Oracle memory selection for SAM 2 / SAMURAI (GT-informed upper-bound experiment).

Purpose
-------
Measure how much tracking (J&F) could improve if the memory bank contained only memories whose
mask is actually good, judged by ground truth.  This is an *upper bound* experiment: GT is read
online, which a real tracker cannot do.

How it works
------------
* After every frame is tracked, the frame's predicted mask (low-res logits, upsampled to video
  resolution exactly like ``SAM2VideoPredictor._get_orig_video_res_output``; mask = logit > 0) is
  compared with the GT mask of the tracked object.  The frame is marked *good* or *bad*:

  - GT object present  : good  iff  IoU(pred, GT) >= tau   (void pixels ignored)
  - GT object absent   : good  iff  the predicted mask is empty
  - frame not annotated: unknown -> treated as good

* ``_prepare_memory_conditioned_features`` is replaced, on the predictor *instance*, by
  :func:`prepare_memory_conditioned_features`, a line-by-line copy of
  ``SAM2Base._prepare_memory_conditioned_features`` (sam2_base.py @ 76ba195) in which only the
  choice of non-conditioning memory frames (and optionally object pointers) consults the oracle.
  With ``tau=None`` and ``max_age=None`` the copy runs the original code path and is verified
  bit-identical to the unmodified model (``scripts/verify_oracle_equivalence.py``).

Selection rules (``base``)
--------------------------
``samurai``  SAMURAI's rule, with ``oracle_good(i)`` added to its score filter.  The forced
             t-1 memory is also dropped when it is bad.  Everything else (scan i = q-1 .. 2, stop
             at ``max_obj_ptrs_in_encoder - 1`` kept frames, last ``num_maskmem - 1`` used, t_pos by
             order) is unchanged.
``sam2``     SAM 2's recency rule, but bad frames are skipped: walk back from q-1 and take the
             ``num_maskmem - 1`` most recent good frames.  t_pos is assigned by order (most recent
             = num_maskmem - 1), as SAMURAI does.  When nothing is skipped this equals the original
             rule exactly.

Options
-------
``obj_ptr``  also drop object pointers of bad frames (pointer window stays the last
             ``max_obj_ptrs_in_encoder - 1`` frames; temporal encoding keeps the true distance).
``max_age``  additionally treat memories older than ``max_age`` frames as bad.
``backfill`` (default True) when a frame is dropped, its slot may be refilled by an older frame
             (the rules above).  With ``backfill=False`` only the last ``num_maskmem - 1`` frames
             are ever candidates: dropped frames leave their slot empty (fewer memories, never
             older ones).  ``sam2`` then keeps the true temporal distance as t_pos, exactly like
             the original rule; ``samurai`` keeps its by-order t_pos.
``protect_recent`` (default False) the most recent frame (query - 1) is never judged bad, so it is
             always a memory, as in the original SAMURAI rule (which force-appends it).

The conditioning (prompt) frame is never filtered.
"""

from __future__ import annotations

import functools
import types
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F


class OracleMemorySelector:
    def __init__(self, predictor, base: str = "samurai", tau: Optional[float] = None,
                 obj_ptr: bool = False, max_age: Optional[int] = None, backfill: bool = True,
                 protect_recent: bool = False):
        if base not in ("samurai", "sam2"):
            raise ValueError(f"base must be 'samurai' or 'sam2', got {base!r}")
        if base == "samurai" and not predictor.samurai_mode:
            raise ValueError("base='samurai' needs a predictor built with samurai_mode=True")
        if base == "sam2" and predictor.samurai_mode:
            raise ValueError("base='sam2' needs samurai_mode=False (use the SAM 2 config / override)")
        self.predictor = predictor
        self.base = base
        self.tau = None if tau is None else float(tau)
        self.obj_ptr = bool(obj_ptr)
        self.max_age = None if max_age is None else int(max_age)
        self.backfill = bool(backfill)
        self.protect_recent = bool(protect_recent)
        self._installed = False
        self.reset()

    # ------------------------------------------------------------------ state
    @property
    def active(self) -> bool:
        return self.tau is not None or self.max_age is not None or not self.backfill

    def reset(self):
        self.labels = None
        self.obj_id = None
        self.good: Dict[int, Optional[bool]] = {}
        self.gt_iou: Dict[int, Optional[float]] = {}

    def set_target(self, labels, obj_id: int):
        """labels: per-frame uint8 label maps (None for unannotated frames), 255 = void."""
        self.reset()
        self.labels = labels
        self.obj_id = int(obj_id)

    def is_good(self, query_frame: int, mem_frame: int) -> bool:
        if self.protect_recent and mem_frame == query_frame - 1:
            return True
        if self.max_age is not None and query_frame - mem_frame > self.max_age:
            return False
        if self.tau is None:
            return True
        g = self.good.get(mem_frame)
        return True if g is None else g

    def _judge(self, frame_idx: int, pred_masks_gpu, video_hw):
        if self.labels is None:
            raise RuntimeError("OracleMemorySelector.set_target() was not called for this object")
        lab = self.labels[frame_idx]
        if lab is None:
            self.good[frame_idx], self.gt_iou[frame_idx] = None, None
            return
        H, W = video_hw
        m = F.interpolate(pred_masks_gpu[:1].float(), size=(H, W), mode="bilinear", align_corners=False)
        pm = (m[0, 0] > 0).cpu().numpy()
        keep = lab != 255
        gt = (lab == self.obj_id) & keep
        pm = pm & keep
        if gt.any():
            iou = float(np.logical_and(pm, gt).sum() / np.logical_or(pm, gt).sum())
            self.gt_iou[frame_idx] = iou
            self.good[frame_idx] = (self.tau is None) or iou >= self.tau
        else:
            self.gt_iou[frame_idx] = None
            self.good[frame_idx] = not pm.any()

    # ------------------------------------------------------------------ install
    def install(self):
        """Must be installed BEFORE MemoryBankLogger so the logger wraps these methods."""
        if self._installed:
            return self
        pred = self.predictor
        sel = self
        orig_run_single = pred._run_single_frame_inference

        @functools.wraps(orig_run_single)
        def run_single(*args, **kwargs):
            out = orig_run_single(*args, **kwargs)
            st = kwargs["inference_state"]
            sel._judge(kwargs["frame_idx"], out[1], (st["video_height"], st["video_width"]))
            return out

        pred._run_single_frame_inference = run_single
        pred._prepare_memory_conditioned_features = types.MethodType(
            functools.partial(prepare_memory_conditioned_features, selector=sel), pred)
        pred.oracle_selector = sel
        self._installed = True
        return self


# ---------------------------------------------------------------------------------------------
# Copy of SAM2Base._prepare_memory_conditioned_features (sam2_base.py @ 76ba195, lines 620-825).
# Changes are marked "ORACLE".
# ---------------------------------------------------------------------------------------------
def prepare_memory_conditioned_features(
    self,
    frame_idx,
    is_init_cond_frame,
    current_vision_feats,
    current_vision_pos_embeds,
    feat_sizes,
    output_dict,
    num_frames,
    track_in_reverse=False,
    *,
    selector: OracleMemorySelector,
):
    from sam2.modeling.sam2_utils import get_1d_sine_pe, select_closest_cond_frames

    sel = selector
    B = current_vision_feats[-1].size(1)
    C = self.hidden_dim
    H, W = feat_sizes[-1]
    device = current_vision_feats[-1].device
    if self.num_maskmem == 0:
        pix_feat = current_vision_feats[-1].permute(1, 2, 0).view(B, C, H, W)
        return pix_feat

    num_obj_ptr_tokens = 0
    tpos_sign_mul = -1 if track_in_reverse else 1
    if not is_init_cond_frame:
        to_cat_memory, to_cat_memory_pos_embed = [], []
        assert len(output_dict["cond_frame_outputs"]) > 0
        cond_outputs = output_dict["cond_frame_outputs"]
        selected_cond_outputs, unselected_cond_outputs = select_closest_cond_frames(
            frame_idx, cond_outputs, self.max_cond_frames_in_attn
        )
        t_pos_and_prevs = [(0, out) for out in selected_cond_outputs.values()]
        stride = 1 if self.training else self.memory_temporal_stride_for_eval

        if sel.active:  # ORACLE: forward tracking with unit stride only
            assert not track_in_reverse and stride == 1, "oracle selection supports forward, stride-1 tracking"

        if self.samurai_mode:
            valid_indices = []
            if frame_idx > 1:
                for i in range(frame_idx - 1, 1, -1):
                    if not sel.backfill and frame_idx - i > self.num_maskmem - 1:  # ORACLE: no back-fill
                        break
                    iou_score = output_dict["non_cond_frame_outputs"][i]["best_iou_score"]
                    obj_score = output_dict["non_cond_frame_outputs"][i]["object_score_logits"]
                    kf_score = output_dict["non_cond_frame_outputs"][i]["kf_score"] if "kf_score" in output_dict["non_cond_frame_outputs"][i] else None
                    if iou_score.item() > self.memory_bank_iou_threshold and \
                       obj_score.item() > self.memory_bank_obj_score_threshold and \
                       (kf_score is None or kf_score.item() > self.memory_bank_kf_score_threshold) and \
                       sel.is_good(frame_idx, i):  # ORACLE
                        valid_indices.insert(0, i)
                    if len(valid_indices) >= self.max_obj_ptrs_in_encoder - 1:
                        break
            if frame_idx - 1 not in valid_indices and sel.is_good(frame_idx, frame_idx - 1):  # ORACLE
                valid_indices.append(frame_idx - 1)
            for t_pos in range(1, self.num_maskmem):
                idx = t_pos - self.num_maskmem
                if idx < -len(valid_indices):
                    continue
                out = output_dict["non_cond_frame_outputs"].get(valid_indices[idx], None)
                if out is None:
                    out = unselected_cond_outputs.get(valid_indices[idx], None)
                t_pos_and_prevs.append((t_pos, out))
        elif sel.active and not sel.backfill:
            # ORACLE (SAM 2 rule, no back-fill): original window and t_pos, bad frames left out
            for t_pos in range(1, self.num_maskmem):
                prev_frame_idx = frame_idx - (self.num_maskmem - t_pos)
                out = output_dict["non_cond_frame_outputs"].get(prev_frame_idx, None)
                if out is None:
                    out = unselected_cond_outputs.get(prev_frame_idx, None)
                if out is not None and not sel.is_good(frame_idx, prev_frame_idx):
                    out = None
                t_pos_and_prevs.append((t_pos, out))
        elif sel.active:
            # ORACLE (SAM 2 rule): the num_maskmem-1 most recent good frames, t_pos by order
            picked = []
            i = frame_idx - 1
            while i >= 0 and len(picked) < self.num_maskmem - 1:
                out = output_dict["non_cond_frame_outputs"].get(i, None)
                if out is None:
                    out = unselected_cond_outputs.get(i, None)
                if out is not None and sel.is_good(frame_idx, i):
                    picked.insert(0, out)
                i -= 1
            n = len(picked)
            for k, out in enumerate(picked):
                t_pos_and_prevs.append((self.num_maskmem - n + k, out))
        else:
            for t_pos in range(1, self.num_maskmem):
                t_rel = self.num_maskmem - t_pos
                if t_rel == 1:
                    if not track_in_reverse:
                        prev_frame_idx = frame_idx - t_rel
                    else:
                        prev_frame_idx = frame_idx + t_rel
                else:
                    if not track_in_reverse:
                        prev_frame_idx = ((frame_idx - 2) // stride) * stride
                        prev_frame_idx = prev_frame_idx - (t_rel - 2) * stride
                    else:
                        prev_frame_idx = -(-(frame_idx + 2) // stride) * stride
                        prev_frame_idx = prev_frame_idx + (t_rel - 2) * stride
                out = output_dict["non_cond_frame_outputs"].get(prev_frame_idx, None)
                if out is None:
                    out = unselected_cond_outputs.get(prev_frame_idx, None)
                t_pos_and_prevs.append((t_pos, out))

        for t_pos, prev in t_pos_and_prevs:
            if prev is None:
                continue
            feats = prev["maskmem_features"].to(device, non_blocking=True)
            to_cat_memory.append(feats.flatten(2).permute(2, 0, 1))
            maskmem_enc = prev["maskmem_pos_enc"][-1].to(device)
            maskmem_enc = maskmem_enc.flatten(2).permute(2, 0, 1)
            maskmem_enc = (
                maskmem_enc + self.maskmem_tpos_enc[self.num_maskmem - t_pos - 1]
            )
            to_cat_memory_pos_embed.append(maskmem_enc)

        if self.use_obj_ptrs_in_encoder:
            max_obj_ptrs_in_encoder = min(num_frames, self.max_obj_ptrs_in_encoder)
            if not self.training and self.only_obj_ptrs_in_the_past_for_eval:
                ptr_cond_outputs = {
                    t: out
                    for t, out in selected_cond_outputs.items()
                    if (t >= frame_idx if track_in_reverse else t <= frame_idx)
                }
            else:
                ptr_cond_outputs = selected_cond_outputs
            pos_and_ptrs = [
                (
                    (
                        (frame_idx - t) * tpos_sign_mul
                        if self.use_signed_tpos_enc_to_obj_ptrs
                        else abs(frame_idx - t)
                    ),
                    out["obj_ptr"],
                )
                for t, out in ptr_cond_outputs.items()
            ]
            for t_diff in range(1, max_obj_ptrs_in_encoder):
                t = frame_idx + t_diff if track_in_reverse else frame_idx - t_diff
                if t < 0 or (num_frames is not None and t >= num_frames):
                    break
                out = output_dict["non_cond_frame_outputs"].get(
                    t, unselected_cond_outputs.get(t, None)
                )
                if out is not None and (not sel.obj_ptr or sel.is_good(frame_idx, t)):  # ORACLE
                    pos_and_ptrs.append((t_diff, out["obj_ptr"]))
            if len(pos_and_ptrs) > 0:
                pos_list, ptrs_list = zip(*pos_and_ptrs)
                obj_ptrs = torch.stack(ptrs_list, dim=0)
                if self.add_tpos_enc_to_obj_ptrs:
                    t_diff_max = max_obj_ptrs_in_encoder - 1
                    tpos_dim = C if self.proj_tpos_enc_in_obj_ptrs else self.mem_dim
                    obj_pos = torch.tensor(pos_list, device=device)
                    obj_pos = get_1d_sine_pe(obj_pos / t_diff_max, dim=tpos_dim)
                    obj_pos = self.obj_ptr_tpos_proj(obj_pos)
                    obj_pos = obj_pos.unsqueeze(1).expand(-1, B, self.mem_dim)
                else:
                    obj_pos = obj_ptrs.new_zeros(len(pos_list), B, self.mem_dim)
                if self.mem_dim < C:
                    obj_ptrs = obj_ptrs.reshape(
                        -1, B, C // self.mem_dim, self.mem_dim
                    )
                    obj_ptrs = obj_ptrs.permute(0, 2, 1, 3).flatten(0, 1)
                    obj_pos = obj_pos.repeat_interleave(C // self.mem_dim, dim=0)
                to_cat_memory.append(obj_ptrs)
                to_cat_memory_pos_embed.append(obj_pos)
                num_obj_ptr_tokens = obj_ptrs.shape[0]
            else:
                num_obj_ptr_tokens = 0
    else:
        if self.directly_add_no_mem_embed:
            pix_feat_with_mem = current_vision_feats[-1] + self.no_mem_embed
            pix_feat_with_mem = pix_feat_with_mem.permute(1, 2, 0).view(B, C, H, W)
            return pix_feat_with_mem

        to_cat_memory = [self.no_mem_embed.expand(1, B, self.mem_dim)]
        to_cat_memory_pos_embed = [self.no_mem_pos_enc.expand(1, B, self.mem_dim)]

    memory = torch.cat(to_cat_memory, dim=0)
    memory_pos_embed = torch.cat(to_cat_memory_pos_embed, dim=0)

    pix_feat_with_mem = self.memory_attention(
        curr=current_vision_feats,
        curr_pos=current_vision_pos_embeds,
        memory=memory,
        memory_pos=memory_pos_embed,
        num_obj_ptr_tokens=num_obj_ptr_tokens,
    )
    pix_feat_with_mem = pix_feat_with_mem.permute(1, 2, 0).view(B, C, H, W)
    return pix_feat_with_mem
