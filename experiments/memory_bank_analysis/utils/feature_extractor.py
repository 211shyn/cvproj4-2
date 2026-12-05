"""Pooling of memory-bank tensors into per object-frame vectors.

All functions are pure (no model state) and run under ``torch.no_grad``.  Inputs are the tensors
*as stored in the memory bank* (``maskmem_features`` is kept in bfloat16 by the video predictor),
so the vectors describe exactly what memory attention consumes.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def global_average_pool(maskmem_features: torch.Tensor) -> torch.Tensor:
    """[B, C, H, W] -> [B, C] (mean over the spatial dims; shape read from the tensor)."""
    if maskmem_features.dim() != 4:
        raise ValueError(f"expected [B,C,H,W], got {tuple(maskmem_features.shape)}")
    return maskmem_features.detach().float().mean(dim=(-2, -1))


@torch.no_grad()
def mask_weights_from_logits(mask_logits: torch.Tensor, size) -> tuple:
    """Turn mask *logits* into soft spatial weights at the feature resolution.

    The video predictor stores ``pred_masks`` as raw logits ([B,1,h,w], NO_OBJ_SCORE=-1024 when the
    object is predicted absent).  The memory encoder consumes sigmoid(logits) (then scales it), so
    the weights are sigmoid(logits) area-averaged to the memory-feature grid.  Also returns the
    binary foreground pixel count (logit > 0) at the input resolution, used for empty-mask detection.
    """
    logits = mask_logits.detach().float()
    if logits.dim() == 3:
        logits = logits[:, None]
    prob = torch.sigmoid(logits)
    w = F.adaptive_avg_pool2d(prob, output_size=size)  # [B,1,H,W]
    fg_pixels = (logits > 0).flatten(1).sum(dim=1)     # [B]
    return w, fg_pixels


@torch.no_grad()
def mask_guided_average_pool(maskmem_features: torch.Tensor, mask_logits: torch.Tensor, eps: float = 1e-6):
    """Weighted average of memory features over the predicted object region.

    Returns (vectors [B,C] float32, is_empty [B] bool).  For an empty predicted mask
    (no pixel with logit > 0) the vector is NaN and is_empty=True: it must not enter the
    mask-guided analysis.
    """
    feats = maskmem_features.detach().float()
    B, C, H, W = feats.shape
    w, fg = mask_weights_from_logits(mask_logits, (H, W))
    denom = w.flatten(1).sum(dim=1)  # [B]
    vec = (feats * w).flatten(2).sum(dim=2) / denom.clamp_min(eps)[:, None]
    is_empty = (fg == 0) | (denom <= eps)
    vec[is_empty] = float("nan")
    return vec, is_empty


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalisation; NaN rows stay NaN."""
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, eps)


@torch.no_grad()
def extract_frame_vectors(out: dict, save_spatial: bool = False) -> dict:
    """Vectors for one stored frame output of a single object (batch size 1).

    ``out`` is the dict in inference_state["output_dict"][storage][frame].
    """
    mm = out["maskmem_features"]
    res = {"feature_shape": tuple(mm.shape)}
    gap = global_average_pool(mm)[0]
    mg, empty = mask_guided_average_pool(mm, out["pred_masks"].to(mm.device))
    res["maskmem_gap"] = gap.cpu().numpy()
    res["maskmem_mgap"] = mg[0].cpu().numpy()
    res["is_empty_mask"] = bool(empty[0].item())
    ptr = out["obj_ptr"].detach().float()
    res["obj_ptr"] = ptr.reshape(ptr.shape[0], -1)[0].cpu().numpy()
    res["obj_ptr_shape"] = tuple(ptr.shape)
    if save_spatial:
        res["maskmem_spatial"] = mm.detach().to(torch.float16).cpu().numpy()[0]
    return res
