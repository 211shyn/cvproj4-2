"""GT-free gated memory selection (the realistic counterpart of the oracle).

Same machinery as :class:`OracleMemorySelector` (same selection copy, same SAMURAI / SAM 2 rules,
same ``obj_ptr`` and ``backfill`` options); only the per-frame judgement differs: it uses the
model's own outputs, never ground truth.

A tracked frame is judged *bad* when any enabled gate fires:

``obj_thr``     object score logit < obj_thr.  With ``keep_empty`` (default) frames the model itself
                predicts as object-absent (logit <= 0) are NOT gated: the gate only removes the
                "uncertain present" band 0 < logit < obj_thr, so absence memories are kept as in
                SAM 2 (the oracle run showed they are used and useful there).
``anchor_thr``  cosine(MGAP_t, MGAP_cond) < anchor_thr, where MGAP is the mask-guided average of
                the frame's memory features (as in the Phase 0 analysis) and cond is the
                conditioning frame.  Frames with an empty mask have no MGAP and are not gated.

``protect_recent`` never gates the most recent frame (query - 1): the first full run showed that
                dropping it (about 15% of queries on MOSE) costs more than the gate gains.

Gate thresholds come from the Phase 0 analysis (results/feature_signal), which was computed on
the same videos: they are fixed by hand from that analysis, not tuned on J&F.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from utils.feature_extractor import mask_guided_average_pool
from utils.oracle_selection import OracleMemorySelector


class GatedMemorySelector(OracleMemorySelector):
    def __init__(self, predictor, base: str = "sam2", obj_thr: Optional[float] = None,
                 anchor_thr: Optional[float] = None, keep_empty: bool = True,
                 obj_ptr: bool = False, backfill: bool = False, protect_recent: bool = False):
        super().__init__(predictor, base=base, tau=None, obj_ptr=obj_ptr, max_age=None, backfill=backfill,
                         protect_recent=protect_recent)
        self.obj_thr = None if obj_thr is None else float(obj_thr)
        self.anchor_thr = None if anchor_thr is None else float(anchor_thr)
        self.keep_empty = bool(keep_empty)

    @property
    def active(self) -> bool:
        return self.obj_thr is not None or self.anchor_thr is not None or not self.backfill

    def reset(self):
        super().reset()
        self.anchor = None          # MGAP of the conditioning frame
        self.obj_score = {}
        self.anchor_cos = {}

    def set_target(self, labels, obj_id: int):
        # GT labels are deliberately NOT kept: the gate must never see ground truth.
        self.reset()
        self.obj_id = int(obj_id)

    def is_good(self, query_frame: int, mem_frame: int) -> bool:
        if self.protect_recent and mem_frame == query_frame - 1:
            return True
        g = self.good.get(mem_frame)
        return True if g is None else g

    @staticmethod
    def _mgap(out: dict):
        mm = out.get("maskmem_features")
        if mm is None:
            return None
        vec, empty = mask_guided_average_pool(mm, out["pred_masks"].to(mm.device))
        return None if bool(empty[0]) else vec[0].cpu().numpy()

    def _judge_out(self, frame_idx: int, out: dict, output_dict: dict):
        if self.anchor is None and output_dict["cond_frame_outputs"]:
            # conditioning frame, after its memory was encoded (propagate preflight)
            c0 = output_dict["cond_frame_outputs"][min(output_dict["cond_frame_outputs"])]
            self.anchor = self._mgap(c0)
        if out.get("maskmem_features") is None:
            # the prompt frame itself (memory not encoded yet): never gated
            self.good[frame_idx] = None
            return
        s = float(out["object_score_logits"].reshape(-1)[0])
        self.obj_score[frame_idx] = s
        vec = self._mgap(out) if self.anchor_thr is not None else None
        bad = False
        if self.obj_thr is not None and s < self.obj_thr and not (self.keep_empty and s <= 0):
            bad = True
        if self.anchor_thr is not None and vec is not None and self.anchor is not None:
            c = float(vec @ self.anchor / (np.linalg.norm(vec) * np.linalg.norm(self.anchor) + 1e-12))
            self.anchor_cos[frame_idx] = c
            if c < self.anchor_thr:
                bad = True
        self.good[frame_idx] = not bad

    def install(self):
        super().install()
        pred = self.predictor
        sel = self
        orig = pred._run_single_frame_inference.__wrapped__  # undo the oracle GT judge wrapper

        def run_single(*args, **kwargs):
            out = orig(*args, **kwargs)
            with torch.no_grad():
                sel._judge_out(kwargs["frame_idx"], out[0], kwargs["output_dict"])
            return out

        pred._run_single_frame_inference = run_single
        return self
