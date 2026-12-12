"""CPU unit tests for the oracle memory selection (utils/oracle_selection.py).

Run:  python -m pytest experiments/memory_bank_analysis/tests/test_oracle_selection.py -q
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(EXP))
sys.path.insert(0, EXP)
sys.path.insert(0, os.path.join(REPO, "sam2"))

from utils.oracle_selection import OracleMemorySelector, prepare_memory_conditioned_features  # noqa: E402

MEM = 4  # mem_dim == hidden_dim in the stub (no pointer splitting)


# ------------------------------------------------------------------ GT judgement
def _logits(mask):
    """[1,1,h,w] logits that reproduce `mask` exactly after same-size bilinear interpolation."""
    return torch.from_numpy(np.where(mask, 10.0, -10.0)).float()[None, None]


def test_judge_rules():
    sel = OracleMemorySelector(SimpleNamespace(samurai_mode=True), base="samurai", tau=0.5)
    gt = np.zeros((4, 4), np.uint8)
    gt[:2, :2] = 1                      # object 1: 4 pixels
    void = gt.copy()
    void[3, 3] = 255
    absent = np.zeros((4, 4), np.uint8)
    sel.set_target([gt, gt, absent, absent, None, void], obj_id=1)
    hw = (4, 4)
    sel._judge(0, _logits(gt == 1), hw)                               # perfect
    half = np.zeros((4, 4), bool); half[0, :2] = True
    sel._judge(1, _logits(half), hw)                                  # IoU 0.5 -> good (>= tau)
    sel._judge(2, _logits(np.zeros((4, 4), bool)), hw)                # absent + empty -> good
    sel._judge(3, _logits(half), hw)                                  # absent + non-empty -> bad
    sel._judge(4, _logits(half), hw)                                  # unannotated -> unknown
    only_void = np.zeros((4, 4), bool); only_void[3, 3] = True
    sel._judge(5, _logits((gt == 1) | only_void), hw)                 # void pixel ignored -> IoU 1
    assert sel.good == {0: True, 1: True, 2: True, 3: False, 4: None, 5: True}
    assert sel.gt_iou[0] == 1.0 and sel.gt_iou[1] == 0.5 and sel.gt_iou[5] == 1.0
    assert sel.gt_iou[2] is None and sel.gt_iou[4] is None
    third = np.zeros((4, 4), bool); third[0, 0] = True
    sel._judge(1, _logits(third), hw)                                 # IoU 0.25 -> bad
    assert sel.good[1] is False


def test_is_good_unknown_and_age():
    sel = OracleMemorySelector(SimpleNamespace(samurai_mode=False), base="sam2", tau=0.3, max_age=5)
    sel.good = {1: False, 2: True}
    assert not sel.is_good(10, 1)
    assert sel.is_good(6, 2) and not sel.is_good(8, 2)               # age 6 > 5
    assert sel.is_good(6, 3)                                          # never judged -> good
    off = OracleMemorySelector(SimpleNamespace(samurai_mode=False), base="sam2", tau=None)
    off.good = {1: False}
    assert not off.active and off.is_good(10, 1)


def test_base_must_match_model():
    with pytest.raises(ValueError):
        OracleMemorySelector(SimpleNamespace(samurai_mode=False), base="samurai", tau=0.5)
    with pytest.raises(ValueError):
        OracleMemorySelector(SimpleNamespace(samurai_mode=True), base="sam2", tau=0.5)


# ------------------------------------------------------------------ selection (stub model)
def _stub(samurai_mode):
    rec = {}

    def memory_attention(curr, curr_pos, memory, memory_pos, num_obj_ptr_tokens):
        rec.update(memory=memory, memory_pos=memory_pos, n_ptr=num_obj_ptr_tokens)
        return curr[0]

    m = SimpleNamespace(
        samurai_mode=samurai_mode, hidden_dim=MEM, mem_dim=MEM, num_maskmem=7, max_cond_frames_in_attn=-1,
        training=False, memory_temporal_stride_for_eval=1, max_obj_ptrs_in_encoder=16,
        memory_bank_iou_threshold=0.5, memory_bank_obj_score_threshold=0.0, memory_bank_kf_score_threshold=0.0,
        maskmem_tpos_enc=torch.arange(7, dtype=torch.float32).view(7, 1, 1, 1).expand(7, 1, 1, MEM),
        use_obj_ptrs_in_encoder=True, only_obj_ptrs_in_the_past_for_eval=True,
        use_signed_tpos_enc_to_obj_ptrs=True, add_tpos_enc_to_obj_ptrs=False, proj_tpos_enc_in_obj_ptrs=False,
        directly_add_no_mem_embed=True, memory_attention=memory_attention)
    return m, rec


def _frame(i, pred_iou=0.9):
    return {"maskmem_features": torch.full((1, MEM, 1, 1), float(i)),
            "maskmem_pos_enc": [torch.zeros(1, MEM, 1, 1)],
            "obj_ptr": torch.full((1, MEM), 100.0 + i),
            "best_iou_score": torch.tensor([pred_iou]), "object_score_logits": torch.tensor([[5.0]]),
            "kf_score": None}


def _run(model, rec, sel, q, low_pred_iou=()):
    od = {"cond_frame_outputs": {0: _frame(0)},
          "non_cond_frame_outputs": {i: _frame(i, 0.1 if i in low_pred_iou else 0.9) for i in range(1, q)}}
    prepare_memory_conditioned_features(
        model, frame_idx=q, is_init_cond_frame=False, current_vision_feats=[torch.zeros(1, 1, MEM)],
        current_vision_pos_embeds=[torch.zeros(1, 1, MEM)], feat_sizes=[(1, 1)], output_dict=od,
        num_frames=100, selector=sel)
    n_sp = rec["memory"].shape[0] - rec["n_ptr"]
    frames = rec["memory"][:n_sp, 0, 0].tolist()
    t_pos = [6 - v for v in rec["memory_pos"][:n_sp, 0, 0].tolist()]   # pos = tpos_enc[7 - t_pos - 1]
    ptrs = sorted(int(v - 100) for v in rec["memory"][n_sp:, 0, 0].tolist())
    return [int(f) for f in frames], [int(t) for t in t_pos], ptrs


def _sel(model, base, tau, bad=(), obj_ptr=False):
    s = OracleMemorySelector(model, base=base, tau=tau, obj_ptr=obj_ptr)
    s.good = {i: (i not in bad) for i in range(0, 30)}
    return s


def test_sam2_rule_unchanged_without_oracle():
    m, rec = _stub(False)
    frames, t_pos, ptrs = _run(m, rec, _sel(m, "sam2", None, bad={7, 9}), q=10)
    assert frames == [0, 4, 5, 6, 7, 8, 9] and t_pos == [0, 1, 2, 3, 4, 5, 6]
    assert ptrs == list(range(0, 10))


def test_sam2_oracle_skips_bad_and_fills_older():
    m, rec = _stub(False)
    frames, t_pos, ptrs = _run(m, rec, _sel(m, "sam2", 0.5, bad={7, 9}), q=10)
    assert frames == [0, 2, 3, 4, 5, 6, 8] and t_pos == [0, 1, 2, 3, 4, 5, 6]
    assert ptrs == list(range(0, 10))                               # pointers untouched


def test_sam2_oracle_all_good_equals_original():
    for q in (1, 2, 3, 6, 7, 12):
        m, rec = _stub(False)
        a = _run(m, rec, _sel(m, "sam2", None), q=q) if q > 1 else None
        m2, rec2 = _stub(False)
        b = _run(m2, rec2, _sel(m2, "sam2", 0.5), q=q) if q > 1 else None
        assert a == b


def test_samurai_rule_unchanged_without_oracle():
    m, rec = _stub(True)
    frames, t_pos, _ = _run(m, rec, _sel(m, "samurai", None, bad={7, 9}), q=10, low_pred_iou={9})
    assert frames == [0, 4, 5, 6, 7, 8, 9] and t_pos == [0, 1, 2, 3, 4, 5, 6]   # 9 forced


def test_samurai_oracle_drops_bad_including_forced_recent():
    m, rec = _stub(True)
    frames, t_pos, ptrs = _run(m, rec, _sel(m, "samurai", 0.5, bad={7, 9}), q=10)
    assert frames == [0, 2, 3, 4, 5, 6, 8] and t_pos == [0, 1, 2, 3, 4, 5, 6]
    assert ptrs == list(range(0, 10))


def test_oracle_obj_ptr_filter():
    m, rec = _stub(True)
    _, _, ptrs = _run(m, rec, _sel(m, "samurai", 0.5, bad={7, 9}, obj_ptr=True), q=10)
    assert ptrs == [0, 1, 2, 3, 4, 5, 6, 8]
