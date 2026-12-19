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


# ------------------------------------------------------------------ no back-fill
def _sel_nobf(model, base, bad=()):
    s = OracleMemorySelector(model, base=base, tau=0.5, backfill=False)
    s.good = {i: (i not in bad) for i in range(0, 30)}
    return s


def test_sam2_no_backfill_leaves_slots_empty_and_keeps_true_distance():
    m, rec = _stub(False)
    frames, t_pos, ptrs = _run(m, rec, _sel_nobf(m, "sam2", bad={7, 9}), q=10)
    assert frames == [0, 4, 5, 6, 8] and t_pos == [0, 1, 2, 3, 5]      # 7 and 9 dropped, no older fill
    assert ptrs == list(range(0, 10))


def test_sam2_no_backfill_all_good_equals_original():
    for q in (2, 3, 6, 7, 12):
        m, rec = _stub(False)
        a = _run(m, rec, _sel(m, "sam2", None), q=q)
        m2, rec2 = _stub(False)
        b = _run(m2, rec2, _sel_nobf(m2, "sam2"), q=q)
        assert a == b


def test_samurai_no_backfill_scans_window_only():
    m, rec = _stub(True)
    frames, t_pos, _ = _run(m, rec, _sel_nobf(m, "samurai", bad={7, 9}), q=12)
    # window = frames 6..11 (num_maskmem - 1 = 6); 7, 9 dropped; nothing older than 6 is used
    assert frames == [0, 6, 8, 10, 11] and t_pos == [0, 3, 4, 5, 6]


# ------------------------------------------------------------------ GT-free gate
def _gate_out(obj, vec, empty=False):
    mm = torch.tensor(vec, dtype=torch.float32).view(1, -1, 1, 1)
    return {"maskmem_features": mm, "pred_masks": torch.full((1, 1, 1, 1), -5.0 if empty else 5.0),
            "object_score_logits": torch.tensor([[obj]])}


def test_gate_judgement():
    from utils.gated_selection import GatedMemorySelector
    g = GatedMemorySelector(SimpleNamespace(samurai_mode=False), base="sam2", obj_thr=4.0, anchor_thr=0.4)
    g.set_target(["GT must be ignored"], obj_id=1)
    assert g.labels is None
    od = {"cond_frame_outputs": {0: _gate_out(9.0, [1.0, 0.0])}}
    g._judge_out(0, {"maskmem_features": None}, {"cond_frame_outputs": {}})   # prompt frame
    g._judge_out(1, _gate_out(6.0, [1.0, 0.1]), od)    # confident, similar  -> good
    g._judge_out(2, _gate_out(2.0, [1.0, 0.1]), od)    # uncertain present   -> bad (obj)
    g._judge_out(3, _gate_out(-3.0, [1.0, 0.0], empty=True), od)   # predicted absent -> kept
    g._judge_out(4, _gate_out(6.0, [0.0, 1.0]), od)    # confident, dissimilar -> bad (anchor)
    assert g.good == {0: None, 1: True, 2: False, 3: True, 4: False}
    assert np.allclose(g.anchor, [1.0, 0.0])
    g2 = GatedMemorySelector(SimpleNamespace(samurai_mode=False), base="sam2", obj_thr=4.0, keep_empty=False)
    g2._judge_out(3, _gate_out(-3.0, [1.0, 0.0], empty=True), od)
    assert g2.good[3] is False
    off = GatedMemorySelector(SimpleNamespace(samurai_mode=False), base="sam2", backfill=True)
    assert not off.active


# ------------------------------------------------------------------ protect_recent
def _sel_pr(model, base, bad=(), backfill=False):
    s = OracleMemorySelector(model, base=base, tau=0.5, backfill=backfill, protect_recent=True)
    s.good = {i: (i not in bad) for i in range(0, 30)}
    return s


def test_protect_recent_keeps_query_minus_one():
    # sam2, no back-fill: 9 (= q-1) is bad but protected, 7 still dropped
    m, rec = _stub(False)
    frames, t_pos, _ = _run(m, rec, _sel_pr(m, "sam2", bad={7, 9}), q=10)
    assert frames == [0, 4, 5, 6, 8, 9] and t_pos == [0, 1, 2, 3, 5, 6]
    # sam2, back-fill: 9 kept, 7 refilled by an older frame
    m, rec = _stub(False)
    frames, t_pos, _ = _run(m, rec, _sel_pr(m, "sam2", bad={7, 9}, backfill=True), q=10)
    assert frames == [0, 3, 4, 5, 6, 8, 9] and t_pos == [0, 1, 2, 3, 4, 5, 6]
    # samurai, no back-fill: 11 (= q-1) kept although bad, as in the original force-append
    m, rec = _stub(True)
    frames, t_pos, _ = _run(m, rec, _sel_pr(m, "samurai", bad={7, 9, 11}), q=12)
    assert frames == [0, 6, 8, 10, 11] and t_pos == [0, 3, 4, 5, 6]


def test_protect_recent_gate():
    from utils.gated_selection import GatedMemorySelector
    g = GatedMemorySelector(SimpleNamespace(samurai_mode=False), base="sam2", obj_thr=4.0, protect_recent=True)
    g.good = {5: False, 6: False}
    assert g.is_good(7, 6) and not g.is_good(7, 5) and not g.is_good(8, 6)


# ------------------------------------------------------------------ mask-candidate choice
def test_mask_choice_patch_replaces_every_argmax():
    import inspect
    from sam2.modeling.sam2_base import SAM2Base
    from utils.mask_choice import _patched_forward_sam_heads
    fn = _patched_forward_sam_heads(SAM2Base)
    assert fn.__name__ == "_forward_sam_heads"
    assert inspect.getsource(SAM2Base._forward_sam_heads).count("torch.argmax(") == 4


def _mc(mode, labels):
    from utils.mask_choice import MaskChoiceSelector
    s = MaskChoiceSelector(SimpleNamespace(), mode=mode)
    s.set_target(labels, obj_id=1)
    s.cur_frame, s.video_hw = 0, (4, 4)
    return s


def test_mask_choice_observe_and_oracle():
    gt = np.zeros((4, 4), np.uint8); gt[:2, :2] = 1
    c_good = np.zeros((4, 4), bool); c_good[:2, :2] = True        # IoU 1
    c_half = np.zeros((4, 4), bool); c_half[0, :2] = True         # IoU 0.5
    c_bad = np.zeros((4, 4), bool); c_bad[3, 3] = True            # IoU 0
    lr = torch.cat([_logits(c) for c in (c_bad, c_half, c_good)], dim=1)   # [1,3,4,4]
    ious = torch.tensor([[0.9, 0.5, 0.1]])                       # model prefers the bad one
    kf = torch.tensor([0.0, 0.0, 1.0])
    w = 0.25 * kf + 0.75 * ious
    o = _mc("observe", [gt])
    assert int(o.choose(ious, kf, lr, "stable", w)) == 0
    assert o.rows[0]["gt_score_2"] == 1.0 and o.rows[0]["chosen_idx"] == 0
    r = _mc("oracle", [gt])
    assert int(r.choose(ious, kf, lr, "stable", w)) == 2
    assert r.rows[0]["default_idx"] == 0 and r.rows[0]["chosen_idx"] == 2
    # absent object: an empty candidate wins; ties keep the model's choice
    empty = np.zeros((4, 4), bool)
    lr2 = torch.cat([_logits(c) for c in (c_bad, empty, empty)], dim=1)
    r2 = _mc("oracle", [np.zeros((4, 4), np.uint8)])
    assert int(r2.choose(torch.tensor([[0.9, 0.5, 0.6]]), None, lr2, "sam2", None)) == 2
    # unannotated frame: model's choice
    r3 = _mc("oracle", [None])
    assert int(r3.choose(ious, None, lr, "sam2", None)) == 0
