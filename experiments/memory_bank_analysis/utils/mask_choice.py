"""Mask-candidate choice probe / oracle for SAM 2 and SAMURAI.

On every tracked frame the SAM decoder returns 3 candidate masks.  SAM 2 keeps the one with the
highest predicted IoU; SAMURAI (once its Kalman filter is stable) keeps
    argmax( kf_score_weight * kf_iou + (1 - kf_score_weight) * pred_iou ).
This module replaces that single `argmax` by a hook, without touching ``sam2/``:

``mode="observe"``  the hook returns exactly the original choice (verified bit-identical) and only
                    records, per frame, every candidate's predicted IoU, KF IoU and GT IoU.
``mode="oracle"``   the hook picks the candidate with the highest GT IoU (upper bound of ANY
                    candidate-choice rule, adaptive weighting included).  Ties keep the model's own
                    choice (or, if the model's choice is not among them, its best-ranked tie).  When the object is absent from the GT, an empty candidate scores 1 and
                    a non-empty one 0.  Unannotated frames keep the model's own choice.
``mode="ranker"``  a trained ranker (``utils.mask_ranker``; joblib bundle {"model", "features"}) scores
                    each candidate from GT-free features (``candidate_features``); the hook takes its argmax
                    if it beats the model's own choice by more than ``margin``.

Every mode logs the GT-free features of every candidate (``f_<name>_<k>``), which is the training
data of the ranker (``scripts/train_mask_ranker.py``).

The choice drives everything downstream exactly as in the original code (the output mask, the
memory it is encoded into, the object pointer, ``best_iou_score`` and the Kalman update), because
only the index is replaced.

How: ``_forward_sam_heads`` is re-compiled from its own source with the 4 ``argmax`` lines
replaced (each replacement is asserted to match exactly once), in the module's own globals.
"""

from __future__ import annotations

import functools
import inspect
import textwrap
import types

import numpy as np
import torch
import torch.nn.functional as F

_REPLACEMENTS = [  # (original line, stage) in source order; occurrences of the first are ordered
    ("best_iou_inds = torch.argmax(ious, dim=-1)", "init"),     # SAMURAI: KF (re)initialisation
    ("best_iou_inds = torch.argmax(ious, dim=-1)", "warmup"),   # SAMURAI: KF not stable yet
    ("best_iou_inds = torch.argmax(weighted_ious, dim=-1)", "stable"),  # SAMURAI: weighted score
    ("best_iou_inds = torch.argmax(ious, dim=-1)", "sam2"),     # SAM 2 rule
]


def _patched_forward_sam_heads(model_cls):
    import sam2.modeling.sam2_base as base_mod
    src = textwrap.dedent(inspect.getsource(model_cls._forward_sam_heads))
    out, pos = [], 0
    for line, stage in _REPLACEMENTS:
        i = src.index(line, pos)
        if line.endswith("(weighted_ious, dim=-1)"):
            new = f'best_iou_inds = self._mask_choice_hook(ious, kf_ious, low_res_multimasks, "{stage}", weighted_ious, object_score_logits, backbone_features, sam_output_tokens)'
        else:
            new = f'best_iou_inds = self._mask_choice_hook(ious, kf_ious, low_res_multimasks, "{stage}", None, object_score_logits, backbone_features, sam_output_tokens)'
        out.append(src[pos:i] + new)
        pos = i + len(line)
    out.append(src[pos:])
    new_src = "".join(out)
    assert "torch.argmax(" not in new_src, "unexpected extra argmax in _forward_sam_heads"
    ns = {}
    exec(compile(new_src, f"<mask_choice:{model_cls.__name__}._forward_sam_heads>", "exec"), base_mod.__dict__, ns)
    return ns["_forward_sam_heads"]


STAGE_ID = {"init": 0, "warmup": 1, "stable": 2, "sam2": 3}


def _bbox(m):
    """[M,h,w] bool -> [M,4] (x0,y0,x1,y1) float, zeros for empty masks."""
    ys = m.any(dim=2)
    xs = m.any(dim=1)
    M, h, w = m.shape
    ar_h = torch.arange(h, device=m.device).float()
    ar_w = torch.arange(w, device=m.device).float()
    big = 1e9
    y0 = torch.where(ys, ar_h, big).amin(1)
    y1 = torch.where(ys, ar_h, -big).amax(1)
    x0 = torch.where(xs, ar_w, big).amin(1)
    x1 = torch.where(xs, ar_w, -big).amax(1)
    b = torch.stack([x0, y0, x1, y1], 1)
    return torch.where(m.flatten(1).any(1)[:, None], b, torch.zeros_like(b))


def _box_iou(a, b):
    ix = (torch.minimum(a[:, 2], b[:, 2]) - torch.maximum(a[:, 0], b[:, 0]) + 1).clamp(min=0)
    iy = (torch.minimum(a[:, 3], b[:, 3]) - torch.maximum(a[:, 1], b[:, 1]) + 1).clamp(min=0)
    inter = ix * iy
    area = lambda x: (x[:, 2] - x[:, 0] + 1).clamp(min=0) * (x[:, 3] - x[:, 1] + 1).clamp(min=0)
    return inter / (area(a) + area(b) - inter).clamp(min=1e-6)


def candidate_features(ious, kf_ious, logits, stage, obj_score, prev_logits, t):
    """GT-free features of each candidate.  Returns dict name -> np.ndarray[M].

    logits: [M,h,w] candidate mask logits (low res); prev_logits: [h,w] last output mask or None.
    """
    M, h, w = logits.shape
    hw = float(h * w)
    m = logits > 0
    pi = ious.reshape(-1).float()
    area = m.flatten(1).sum(1).float()
    inter = (m[:, None] & m[None]).flatten(2).sum(2).float()
    union = (m[:, None] | m[None]).flatten(2).sum(2).float()
    pair = torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union))
    eye = torch.eye(M, dtype=torch.bool, device=pair.device)
    other_max = torch.where(eye, torch.full_like(pair, -1), pair).amax(1)
    other_min = torch.where(eye, torch.full_like(pair, 2), pair).amin(1)
    hi, lo = (logits > 1.0).flatten(1).sum(1).float(), (logits > -1.0).flatten(1).sum(1).float()
    stab = torch.where(lo > 0, hi / lo.clamp(min=1), torch.ones_like(lo))
    sig = torch.sigmoid(logits).flatten(1)
    conf = torch.where(area > 0, (sig * m.flatten(1)).sum(1) / area.clamp(min=1), torch.zeros_like(area))
    bnd = ((logits.abs() < 1.0).flatten(1).sum(1).float() / area.clamp(min=1))
    bx = _bbox(m)
    if prev_logits is not None:
        pm = prev_logits > 0
        pa = pm.sum().float()
        pinter = (m & pm[None]).flatten(1).sum(1).float()
        punion = (m | pm[None]).flatten(1).sum(1).float()
        iou_prev = torch.where(punion > 0, pinter / punion.clamp(min=1), torch.ones_like(punion))
        cover_prev = torch.where(pa > 0, pinter / pa.clamp(min=1), torch.zeros_like(pinter))
        pb = _bbox(pm[None]).expand(M, 4)
        biou_prev = _box_iou(bx, pb) if pa > 0 else torch.zeros(M, device=m.device)
        ys, xs = torch.meshgrid(torch.arange(h, device=m.device).float(), torch.arange(w, device=m.device).float(), indexing="ij")
        def cen(mm):
            a = mm.flatten(1).sum(1).float().clamp(min=1)
            return torch.stack([(mm * xs).flatten(1).sum(1) / a, (mm * ys).flatten(1).sum(1) / a], 1)
        cshift = (cen(m) - cen(pm[None])).norm(dim=1) / max(h, w)
        cshift = torch.where((area > 0) & (pa > 0), cshift, torch.ones_like(cshift))
        log_ar = torch.log((area + 1) / (pa + 1))
        prev_avail, prev_area = 1.0, float(pa) / hw
    else:
        iou_prev = cover_prev = biou_prev = torch.full((M,), -1.0, device=m.device)
        cshift = torch.full((M,), -1.0, device=m.device)
        log_ar = torch.zeros(M, device=m.device)
        prev_avail, prev_area = 0.0, -1.0
    if kf_ious is not None:
        ki = kf_ious.reshape(-1).float().to(m.device)
        kf_avail = 1.0
    else:
        ki = torch.full((M,), -1.0, device=m.device)
        kf_avail = 0.0
    rank = torch.argsort(torch.argsort(-pi)).float()
    f = {
        "cand_idx": torch.arange(M, device=m.device).float(),
        "pred_iou": pi, "pred_iou_gap": pi - pi.max(), "pred_rank": rank,
        "kf_iou": ki, "kf_gap": ki - ki.max(), "kf_avail": torch.full((M,), kf_avail, device=m.device),
        "area": area / hw, "empty": (area == 0).float(), "log_area_ratio_prev": log_ar,
        "iou_prev": iou_prev, "iou_prev_gap": iou_prev - iou_prev.max(), "cover_prev": cover_prev,
        "box_iou_prev": biou_prev, "centroid_shift": cshift,
        "stability": stab, "conf": conf, "boundary_ratio": bnd,
        "iou_other_max": other_max, "iou_other_min": other_min,
        "obj_score": torch.full((M,), float(obj_score), device=m.device),
        "stage": torch.full((M,), float(STAGE_ID[stage]), device=m.device),
        "t": torch.full((M,), float(t), device=m.device),
        "prev_avail": torch.full((M,), prev_avail, device=m.device),
        "prev_area": torch.full((M,), prev_area, device=m.device),
    }
    return {k: v.detach().float().cpu().numpy() for k, v in f.items()}


def appearance_features(logits, backbone_features, tokens, obj_ptr_proj, state):
    """GT-free appearance cues of each candidate (Phase 2 features).

    emb_k  = memory-conditioned image features (decoder input) average-pooled under candidate k;
    ptr_k  = obj_ptr_proj(output token k) (what SAM 2 would store as the object pointer).
    Compared (cosine) with the previous frame's chosen candidate and with an EMA of chosen ones.
    ``state`` (dict, per object) holds prev/EMA vectors; updated by ``update_appearance_state``.
    """
    M = logits.shape[0]
    feat = backbone_features[0].float()                                    # [C,h,w]
    C, h, w = feat.shape
    w8 = F.adaptive_avg_pool2d((logits > 0).float()[None], (h, w))[0]      # [M,h,w] coverage
    a = w8.flatten(1).sum(1, keepdim=True)
    ff = feat.flatten(1)                                                   # [C,hw]
    emb = (w8.flatten(1) @ ff.T) / a.clamp(min=1e-6)                       # [M,C]
    bg = ((1 - w8).flatten(1) @ ff.T) / (h * w - a).clamp(min=1e-6)
    emb_n = F.normalize(emb, dim=1)
    fgbg = (emb_n * F.normalize(bg, dim=1)).sum(1)
    ptr = F.normalize(obj_ptr_proj(tokens[0].to(next(obj_ptr_proj.parameters()).dtype)).float(), dim=1)  # [M,D]
    def cos(x, ref):
        if ref is None:
            return torch.full((M,), -2.0, device=x.device)
        return (x * ref[None]).sum(1)
    empty = a[:, 0] <= 1e-6
    out = {
        "emb_cos_prev": cos(emb_n, state.get("emb_prev")), "emb_cos_ema": cos(emb_n, state.get("emb_ema")),
        "ptr_cos_prev": cos(ptr, state.get("ptr_prev")), "ptr_cos_ema": cos(ptr, state.get("ptr_ema")),
        "fg_bg_cos": fgbg, "feat_norm": emb.norm(dim=1) / (bg.norm(dim=1) + 1e-6),
    }
    out = {k: torch.where(empty, torch.full_like(v, -2.0), v) if k.startswith(("emb", "fg", "feat")) else v
           for k, v in out.items()}
    return {k: v.detach().float().cpu().numpy() for k, v in out.items()}, (emb_n, ptr)


def update_appearance_state(state, emb_n, ptr, k, nonempty, m=0.8):
    p = ptr[k]
    state["ptr_prev"] = p
    state["ptr_ema"] = p if state.get("ptr_ema") is None else F.normalize(m * state["ptr_ema"] + (1 - m) * p, dim=0)
    if nonempty:
        e = emb_n[k]
        state["emb_prev"] = e
        state["emb_ema"] = e if state.get("emb_ema") is None else F.normalize(m * state["emb_ema"] + (1 - m) * e, dim=0)


APPEARANCE_NAMES = ["emb_cos_prev", "emb_cos_ema", "ptr_cos_prev", "ptr_cos_ema", "fg_bg_cos", "feat_norm"]

FEATURE_NAMES = ["cand_idx", "pred_iou", "pred_iou_gap", "pred_rank", "kf_iou", "kf_gap", "kf_avail",
                 "area", "empty", "log_area_ratio_prev", "iou_prev", "iou_prev_gap", "cover_prev",
                 "box_iou_prev", "centroid_shift", "stability", "conf", "boundary_ratio",
                 "iou_other_max", "iou_other_min", "obj_score", "stage", "t", "prev_avail", "prev_area"]


class MaskChoiceSelector:
    def __init__(self, predictor, mode: str = "observe", ranker_path: str | None = None, margin: float = 0.0,
                 stages=None):
        if mode not in ("observe", "oracle", "ranker"):
            raise ValueError(f"mode must be 'observe', 'oracle' or 'ranker', got {mode!r}")
        self.predictor = predictor
        self.mode = mode
        self.margin = float(margin)          # ranker: switch only if predicted gain over default > margin
        self.stages = set(stages) if stages else None   # ranker: stages where it may override
        self.ranker = None
        if mode == "ranker":
            import joblib
            bundle = joblib.load(ranker_path)
            self.ranker = bundle["model"]            # utils.mask_ranker.*Ranker, .score(X[N,M,F])
            self.ranker_features = bundle["features"]
        self._installed = False
        self.labels = None
        self.obj_id = None
        self.reset()

    # interface shared with OracleMemorySelector (run_inference.run_object calls set_target)
    def reset(self):
        self.rows = []
        self.good, self.gt_iou = {}, {}
        self.cur_frame = None
        self.video_hw = None
        self.prev_logits = None
        self.n_calls = 0
        self.app_state = {}

    def set_target(self, labels, obj_id: int):
        self.reset()
        self.labels = labels
        self.obj_id = int(obj_id)

    # ------------------------------------------------------------------ scoring
    def candidate_gt_scores(self, low_res_multimasks):
        """[M] GT score of each candidate (IoU; absent object: 1 if empty else 0), or None."""
        if self.labels is None or self.cur_frame is None:
            return None, None
        lab = self.labels[self.cur_frame]
        if lab is None:
            return None, None
        H, W = self.video_hw
        m = F.interpolate(low_res_multimasks[:1].float(), size=(H, W), mode="bilinear", align_corners=False)
        pm = (m[0] > 0).cpu().numpy()                      # [M,H,W]
        keep = lab != 255
        gt = (lab == self.obj_id) & keep
        pm = pm & keep[None]
        present = bool(gt.any())
        if present:
            inter = np.logical_and(pm, gt[None]).sum(axis=(1, 2))
            union = np.logical_or(pm, gt[None]).sum(axis=(1, 2))
            return inter / np.maximum(union, 1), True
        return (~pm.any(axis=(1, 2))).astype(np.float64), False

    def choose(self, ious, kf_ious, low_res_multimasks, stage, weighted, object_score_logits=None,
               backbone_features=None, sam_output_tokens=None):
        default = torch.argmax(weighted if weighted is not None else ious, dim=-1)
        assert default.numel() == 1, "mask choice probe supports one object per forward (B=1)"
        d = int(default.reshape(-1)[0])
        gts, present = (self.candidate_gt_scores(low_res_multimasks) if self.labels is not None
                        else (None, None))
        osc = float(object_score_logits.reshape(-1)[0]) if object_score_logits is not None else 0.0
        feats = candidate_features(ious, kf_ious, low_res_multimasks[0].float(), stage, osc,
                                   self.prev_logits, self.n_calls)
        self.n_calls += 1
        app = None
        if backbone_features is not None and sam_output_tokens is not None and sam_output_tokens.shape[1] == len(feats["pred_iou"]):
            af, app = appearance_features(low_res_multimasks[0].float(), backbone_features, sam_output_tokens,
                                          self.predictor.obj_ptr_proj, self.app_state)
            feats.update(af)
        chosen, pred_scores = d, None
        if self.mode == "oracle" and gts is not None:
            best = gts.max()
            ties = np.flatnonzero(gts >= best - 1e-9)
            score = (weighted if weighted is not None else ious).reshape(-1).float().cpu().numpy()
            chosen = d if d in ties else int(ties[np.argmax(score[ties])])   # tie: model's own ranking
        elif self.mode == "ranker" and (self.stages is None or stage in self.stages):
            X = np.stack([feats[k] for k in self.ranker_features], 1)[None].astype(np.float32)
            pred_scores = self.ranker.score(X)[0]
            k = int(np.argmax(pred_scores))
            if k != d and pred_scores[k] - pred_scores[d] > self.margin:
                chosen = k
        pi = ious.reshape(-1).float().cpu().numpy()
        ki = kf_ious.reshape(-1).float().cpu().numpy() if kf_ious is not None else None
        row = {"frame_index": self.cur_frame, "stage": stage, "n_cand": len(pi),
               "default_idx": d, "chosen_idx": chosen, "gt_present": present}
        for k in range(len(pi)):
            row[f"pred_iou_{k}"] = float(pi[k])
            row[f"kf_iou_{k}"] = float(ki[k]) if ki is not None else np.nan
            row[f"gt_score_{k}"] = float(gts[k]) if gts is not None else np.nan
            if pred_scores is not None:
                row[f"rank_score_{k}"] = float(pred_scores[k])
            for name in FEATURE_NAMES + (APPEARANCE_NAMES if app is not None else []):
                row[f"f_{name}_{k}"] = float(feats[name][k])
        self.rows.append(row)
        if app is not None:
            update_appearance_state(self.app_state, app[0], app[1], chosen, feats["area"][chosen] > 0)
        if chosen == d:
            return default
        return torch.full_like(default, chosen)

    # ------------------------------------------------------------------ install
    def install(self):
        """Install BEFORE MemoryBankLogger (same order as the oracle selector)."""
        if self._installed:
            return self
        pred = self.predictor
        sel = self
        pred._forward_sam_heads = types.MethodType(_patched_forward_sam_heads(type(pred)), pred)
        pred._mask_choice_hook = sel.choose
        orig_run_single = pred._run_single_frame_inference

        @functools.wraps(orig_run_single)
        def run_single(*args, **kwargs):
            st = kwargs["inference_state"]
            sel.cur_frame = kwargs["frame_idx"]
            sel.video_hw = (st["video_height"], st["video_width"])
            try:
                out = orig_run_single(*args, **kwargs)
                # previous output mask (low res, incl. the GT-initialised conditioning frame) for features
                sel.prev_logits = out[1][0, 0].detach().float()
                return out
            finally:
                sel.cur_frame = None

        pred._run_single_frame_inference = run_single
        pred.oracle_selector = sel          # run_inference passes GT through this attribute
        pred.mask_choice_probe = sel
        self._installed = True
        return self
