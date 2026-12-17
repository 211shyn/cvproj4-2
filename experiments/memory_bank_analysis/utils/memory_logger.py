"""Non-invasive memory-bank access logging for SAM2 / SAMURAI.

How the *actually used* memories are identified
-----------------------------------------------
`SAM2Base._prepare_memory_conditioned_features` builds the memory-attention input by reading
``prev["maskmem_features"]`` (spatial memory) and ``out["obj_ptr"]`` (object pointers) from the
per-frame output dicts stored in ``inference_state["output_dict"]``.  We replace those stored
dicts with :class:`TracedDict` (a ``dict`` subclass that behaves identically) and, while the
selection function runs for a query frame, record which frame's dict had which key read.

* a read of ``"maskmem_features"``  -> that frame's spatial memory is concatenated into the
  memory-attention input  (= Selected spatial memory)
* a read of ``"obj_ptr"``           -> that frame's object pointer is in the input
  (= Selected object pointer)
* a read of ``"best_iou_score"``    -> SAMURAI evaluated the frame in its score filter loop
  (= scanned by the motion-aware selection)

Nothing in the model is changed: the wrapped method is called with the same arguments and its
return value is passed through untouched.  The wrappers are attached to *instances*, never to
the classes, so an un-instrumented predictor in the same process is unaffected.
"""

from __future__ import annotations

import functools
from collections import defaultdict
from typing import Dict, List, Optional


class _Recorder:
    """Collects key reads on TracedDicts while a query frame is being prepared."""

    def __init__(self):
        self.active_query: Optional[int] = None
        self.reads: Dict[str, set] = defaultdict(set)
        # query_frame -> {"spatial": [...], "ptr": [...], "scanned": [...], "is_init_cond": bool}
        self.per_query: Dict[int, dict] = {}

    def start(self, query_frame: int):
        self.active_query = query_frame
        self.reads = defaultdict(set)

    def stop(self, is_init_cond_frame: bool):
        q = self.active_query
        self.per_query[q] = {
            "spatial": sorted(self.reads["maskmem_features"]),
            "ptr": sorted(self.reads["obj_ptr"]),
            "scanned": sorted(self.reads["best_iou_score"]),
            "is_init_cond": bool(is_init_cond_frame),
        }
        self.active_query = None
        self.reads = defaultdict(set)

    def note(self, frame_idx: int, key: str):
        if self.active_query is not None:
            self.reads[key].add(frame_idx)

    def reset(self):
        self.active_query = None
        self.reads = defaultdict(set)
        self.per_query = {}


class TracedDict(dict):
    """A dict that reports reads of selected keys to a recorder (behaves exactly like dict)."""

    TRACKED_KEYS = ("maskmem_features", "obj_ptr", "best_iou_score")

    __slots__ = ("_frame_idx", "_recorder")

    def __init__(self, data, frame_idx: int, recorder: _Recorder):
        super().__init__(data)
        self._frame_idx = int(frame_idx)
        self._recorder = recorder

    def __getitem__(self, key):
        if key in TracedDict.TRACKED_KEYS:
            self._recorder.note(self._frame_idx, key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in TracedDict.TRACKED_KEYS and key in self:
            self._recorder.note(self._frame_idx, key)
        return super().get(key, default)


def _wrap_storage(output_dict: dict, recorder: _Recorder):
    """Replace every per-frame dict in output_dict with a TracedDict (same content/tensors)."""
    for storage_key in ("cond_frame_outputs", "non_cond_frame_outputs"):
        store = output_dict[storage_key]
        for fidx in list(store.keys()):
            v = store[fidx]
            if not isinstance(v, TracedDict) or v._recorder is not recorder:
                store[fidx] = TracedDict(v, fidx, recorder)


class MemoryBankLogger:
    """Attach to a SAM2VideoPredictor instance to log memory selection per query frame.

    Parameters
    ----------
    predictor : SAM2VideoPredictor
    memory_selection_override : None | "sam2"
        ``"sam2"`` implements the *Motion-Modeling-Only* ablation: SAMURAI's Kalman-filter mask
        selection stays active (``samurai_mode`` is True inside ``_forward_sam_heads``) but the
        memory-bank selection uses the original SAM 2 rule, by setting ``samurai_mode=False`` only
        for the duration of ``_prepare_memory_conditioned_features``.  ``samurai_mode`` is read in
        exactly two places in ``sam2_base.py`` (mask selection and memory selection), so this
        separates the two mechanisms exactly.
    """

    def __init__(self, predictor, memory_selection_override: Optional[str] = None, enabled: bool = True):
        self.predictor = predictor
        self.recorder = _Recorder()
        self.enabled = enabled
        self.memory_selection_override = memory_selection_override
        self._installed = False
        if memory_selection_override not in (None, "sam2"):
            raise ValueError(memory_selection_override)

    # ------------------------------------------------------------------ install
    def install(self):
        if self._installed:
            return self
        pred = self.predictor
        logger = self

        orig_prepare = pred._prepare_memory_conditioned_features
        orig_run_single = pred._run_single_frame_inference
        orig_preflight = pred.propagate_in_video_preflight

        @functools.wraps(orig_prepare)
        def prepare(*args, **kwargs):
            frame_idx = kwargs.get("frame_idx", args[0] if args else None)
            is_init = kwargs.get("is_init_cond_frame", args[1] if len(args) > 1 else None)
            restore = None
            if logger.memory_selection_override == "sam2" and pred.samurai_mode:
                restore = pred.samurai_mode
                pred.samurai_mode = False
            if logger.enabled:
                logger.recorder.start(frame_idx)
            try:
                return orig_prepare(*args, **kwargs)
            finally:
                if restore is not None:
                    pred.samurai_mode = restore
                if logger.enabled:
                    logger.recorder.stop(is_init)

        @functools.wraps(orig_run_single)
        def run_single(*args, **kwargs):
            # make sure everything already in the bank is traced before this frame reads it
            output_dict = kwargs.get("output_dict")
            if logger.enabled and output_dict is not None:
                _wrap_storage(output_dict, logger.recorder)
            out = orig_run_single(*args, **kwargs)
            if logger.enabled:
                compact, pred_masks_gpu = out
                fidx = kwargs.get("frame_idx")
                return TracedDict(compact, fidx, logger.recorder), pred_masks_gpu
            return out

        @functools.wraps(orig_preflight)
        def preflight(inference_state, *a, **k):
            r = orig_preflight(inference_state, *a, **k)
            if logger.enabled:
                _wrap_storage(inference_state["output_dict"], logger.recorder)
            return r

        pred._prepare_memory_conditioned_features = prepare
        pred._run_single_frame_inference = run_single
        pred.propagate_in_video_preflight = preflight
        self._orig = (orig_prepare, orig_run_single, orig_preflight)
        self._installed = True
        return self

    def uninstall(self):
        if not self._installed:
            return
        pred = self.predictor
        for name in ("_prepare_memory_conditioned_features", "_run_single_frame_inference",
                     "propagate_in_video_preflight"):
            if name in pred.__dict__:
                del pred.__dict__[name]
        self._installed = False

    def reset(self):
        self.recorder.reset()

    @property
    def per_query(self) -> Dict[int, dict]:
        return self.recorder.per_query


# ---------------------------------------------------------------------------- helpers
def reset_motion_state(model):
    """Clear SAMURAI's per-track Kalman state (stored on the model, NOT cleared by reset_state)."""
    model.kf_mean = None
    model.kf_covariance = None
    model.stable_frames = 0
    model.frame_cnt = 0
    if hasattr(model, "history"):
        model.history = {}


def samurai_filter_pass(model, out: dict) -> Optional[bool]:
    """Re-evaluate SAMURAI's memory-bank score filter for a stored frame output (for labelling only)."""
    iou = out.get("best_iou_score", None)
    obj = out.get("object_score_logits", None)
    if iou is None or obj is None:
        return None
    kf = out.get("kf_score", None)
    return bool(
        float(iou.reshape(-1)[0]) > model.memory_bank_iou_threshold
        and float(obj.reshape(-1)[0]) > model.memory_bank_obj_score_threshold
        and (kf is None or float(kf.reshape(-1)[0]) > model.memory_bank_kf_score_threshold)
    )


def build_selection_rows(per_query: Dict[int, dict], frame_info: Dict[int, dict], cond_frames: List[int],
                         filter_pass: Dict[int, Optional[bool]], model_kind: str,
                         base: dict, max_lookback: Optional[int] = None) -> List[dict]:
    """Expand per-query access traces into Query-Memory rows.

    Candidates: every memory generated before the query frame that is in the bank
    (conditioning frames + all earlier non-conditioning frames), optionally limited to
    ``max_lookback`` frames.  ``frame_info[f]`` holds per-frame scores/GT IoU.
    """
    rows = []
    cond_set = set(cond_frames)
    for q, rec in sorted(per_query.items()):
        if rec["is_init_cond"]:
            continue  # initial conditioning frame: no memory used
        spatial, ptr, scanned = set(rec["spatial"]), set(rec["ptr"]), set(rec["scanned"])
        cands = sorted(set(f for f in frame_info if f < q) | (cond_set & set(frame_info)))
        if max_lookback is not None:
            cands = [m for m in cands if m in cond_set or q - m <= max_lookback]
        qinfo = frame_info.get(q, {})
        for m in cands:
            mi = frame_info[m]
            is_cond = m in cond_set
            is_recent = (m == q - 1)
            sel_s = m in spatial
            sel_p = m in ptr
            fp = filter_pass.get(m)
            if is_cond:
                reason = "conditioning" if sel_s else "not_selected"
            elif not sel_s:
                reason = "not_selected"
            elif model_kind.startswith(("oracle", "gated")):
                reason = "oracle_recent" if is_recent else "oracle_selected"
            elif model_kind == "samurai_memsel":
                if is_recent and not fp:
                    reason = "forced_recent"
                elif is_recent:
                    reason = "recent_and_score_pass"
                else:
                    reason = "score_selected"
            else:  # SAM2 memory rule (sam2, samurai_motion_only)
                reason = "forced_recent" if is_recent else "recency_window"
            rows.append({
                **base,
                "query_frame_index": q,
                "memory_frame_index": m,
                "memory_feature_id": mi["feature_id"],
                "is_candidate": True,
                "is_selected": sel_s,                 # spatial memory used in attention
                "is_selected_obj_ptr": sel_p,          # object pointer used in attention
                "is_scanned_by_score_filter": m in scanned,
                "score_filter_pass": fp,
                "is_conditioning_frame": is_cond,
                "is_recent_frame": is_recent,
                "selection_reason": reason,
                "temporal_distance": q - m,
                "mask_affinity_score": mi.get("mask_affinity_score"),
                "object_score": mi.get("object_score"),
                "motion_score": mi.get("motion_score"),
                "memory_ground_truth_iou": mi.get("ground_truth_iou"),
                "memory_gt_present": mi.get("gt_present"),
                "query_ground_truth_iou": qinfo.get("ground_truth_iou"),
                "query_gt_present": qinfo.get("gt_present"),
            })
    return rows
