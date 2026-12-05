"""Unit tests for the memory-bank analysis (CPU tests + one GPU logging test).

Run:  CUDA_VISIBLE_DEVICES=3 python -m pytest experiments/memory_bank_analysis/tests -q
"""
import os
import sys

import numpy as np
import pytest
import torch

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(EXP))
sys.path.insert(0, EXP)
sys.path.insert(0, os.path.join(REPO, "sam2"))

from utils.feature_extractor import (global_average_pool, mask_guided_average_pool, l2_normalize,  # noqa: E402
                                     extract_frame_vectors)
from utils.memory_logger import TracedDict, _Recorder, build_selection_rows  # noqa: E402
from utils.metrics import mask_iou, db_eval_iou, drift_curves, contamination_rate  # noqa: E402
from utils import datasets as D  # noqa: E402


# ------------------------------------------------------------------ pooling
def test_gap_shape_not_hardcoded():
    for shape in [(1, 64, 64, 64), (2, 32, 16, 8)]:
        x = torch.randn(*shape)
        v = global_average_pool(x)
        assert v.shape == shape[:2]
        assert torch.allclose(v, x.mean(dim=(-2, -1)))


def test_gap_from_bf16():
    x = torch.randn(1, 64, 8, 8).to(torch.bfloat16)
    v = global_average_pool(x)
    assert v.dtype == torch.float32


def test_mask_guided_pooling_selects_region():
    f = torch.zeros(1, 4, 8, 8)
    f[:, :, :4, :] = 1.0   # top half value 1
    f[:, :, 4:, :] = -1.0  # bottom half value -1
    logits = torch.full((1, 1, 32, 32), -20.0)
    logits[:, :, :16, :] = 20.0  # object = top half at 4x resolution
    v, empty = mask_guided_average_pool(f, logits)
    assert not empty[0]
    assert torch.allclose(v, torch.ones(1, 4), atol=1e-4)


def test_mask_guided_soft_weights():
    f = torch.arange(4.0).view(1, 1, 2, 2)
    logits = torch.tensor([[[[20.0, -20.0], [-20.0, -20.0]]]])  # only top-left
    v, empty = mask_guided_average_pool(f, logits)
    assert abs(float(v) - 0.0) < 1e-3 and not empty[0]


def test_empty_mask_is_flagged_and_nan():
    f = torch.randn(1, 8, 4, 4)
    logits = torch.full((1, 1, 16, 16), -1024.0)  # NO_OBJ_SCORE
    v, empty = mask_guided_average_pool(f, logits)
    assert bool(empty[0])
    assert torch.isnan(v).all()
    n = l2_normalize(v.numpy())
    assert np.isnan(n).all()


def test_l2_normalize():
    x = np.array([[3.0, 4.0], [0.0, 2.0]])
    n = l2_normalize(x)
    assert np.allclose(np.linalg.norm(n, axis=1), 1)


def test_extract_frame_vectors_keys():
    out = {"maskmem_features": torch.randn(1, 64, 16, 16).to(torch.bfloat16),
           "pred_masks": torch.randn(1, 1, 64, 64), "obj_ptr": torch.randn(1, 256)}
    r = extract_frame_vectors(out)
    assert r["maskmem_gap"].shape == (64,) and r["obj_ptr"].shape == (256,)
    assert r["feature_shape"] == (1, 64, 16, 16)
    assert "maskmem_spatial" not in r
    assert extract_frame_vectors(out, save_spatial=True)["maskmem_spatial"].shape == (64, 16, 16)


# ------------------------------------------------------------------ GT IoU
def test_gt_iou():
    a = np.zeros((10, 10), bool); a[:5] = True
    b = np.zeros((10, 10), bool); b[:5, :5] = True
    assert mask_iou(a, b) == pytest.approx(0.5)
    assert mask_iou(np.zeros((3, 3)), np.zeros((3, 3))) is None
    assert mask_iou(a, np.zeros_like(a)) == 0.0
    void = np.zeros_like(a); void[:, 5:] = True
    assert mask_iou(a, b, void) == pytest.approx(1.0)
    assert db_eval_iou(np.zeros((3, 3)), np.zeros((3, 3))) == 1.0  # DAVIS convention


def test_drift_and_contamination():
    v = np.array([[1, 0], [1, 0], [0, 1], [np.nan, np.nan], [0, 1]], float)
    valid = ~np.isnan(v).any(1)
    d = drift_curves(v, valid)
    assert np.allclose(d["reference"][[0, 1, 2, 4]], [0, 0, 1, 1])
    assert np.isnan(d["reference"][3]) and d["stepwise"][4] == pytest.approx(0)  # compares with last valid
    c = contamination_rate([0.9, 0.1, None, 0.4], 0.3)
    assert c["n_evaluable"] == 3 and c["n_low"] == 1 and c["n_excluded"] == 1


def test_tracking_states():
    ious = np.array([0.9, 0.2, 0.4, 0.8, 0.9, np.nan, 0.9])
    present = np.array([1, 1, 1, 1, 1, 0, 1], bool)
    st = D.tracking_states(ious, present, 0.3, 0.5, recovery_window=1)
    assert list(st) == ["normal_tracking", "tracking_failure", "partial_recovery", "tracking_recovery",
                        "normal_tracking", "gt_absent", "normal_tracking"]


# ------------------------------------------------------------------ memory selection logging (CPU)
def test_traced_dict_records_only_during_query():
    rec = _Recorder()
    d = TracedDict({"maskmem_features": 1, "obj_ptr": 2, "best_iou_score": 3, "x": 4}, 7, rec)
    _ = d["maskmem_features"]  # inactive -> not recorded
    rec.start(10)
    _ = d["maskmem_features"]; _ = d["x"]; _ = d.get("obj_ptr")
    rec.stop(False)
    assert rec.per_query[10] == {"spatial": [7], "ptr": [7], "scanned": [], "is_init_cond": False}
    assert isinstance(d, dict) and d["x"] == 4 and dict(d) == {"maskmem_features": 1, "obj_ptr": 2, "best_iou_score": 3, "x": 4}


def test_selection_rows_reasons():
    per_query = {0: {"spatial": [], "ptr": [], "scanned": [], "is_init_cond": True},
                 5: {"spatial": [0, 2, 4], "ptr": [0, 1, 2, 3, 4], "scanned": [2, 3, 4], "is_init_cond": False}}
    info = {f: {"feature_id": f"id{f}", "ground_truth_iou": 0.5, "gt_present": True} for f in range(5)}
    rows = build_selection_rows(per_query, info, [0], {2: True, 3: False, 4: False}, "samurai_memsel", {"model_name": "m"})
    r = {x["memory_frame_index"]: x for x in rows}
    assert len(rows) == 5  # candidates 0..4 for query 5, none for init frame
    assert r[0]["selection_reason"] == "conditioning" and r[0]["is_conditioning_frame"]
    assert r[2]["selection_reason"] == "score_selected"
    assert r[4]["selection_reason"] == "forced_recent" and r[4]["is_recent_frame"]
    assert not r[3]["is_selected"] and r[3]["is_scanned_by_score_filter"]
    assert r[1]["is_selected_obj_ptr"] and not r[1]["is_selected"]
    assert r[2]["temporal_distance"] == 3


# ------------------------------------------------------------------ GPU: logging on a real model
CFG = os.path.join(EXP, "configs", "pilot.yaml")
DAVIS = "/4T_2/GB_datasets/DAVIS2017/DAVIS"


@pytest.mark.skipif(not torch.cuda.is_available() or not os.path.isdir(DAVIS), reason="needs GPU + DAVIS")
def test_real_selection_logging_and_alignment(tmp_path):
    """SAM2 logs exactly its recency rule; SAMURAI's logged spatial set obeys its filter; features align."""
    import yaml
    sys.path.insert(0, os.path.join(EXP, "scripts"))
    import run_inference as RI
    from sam2.build_sam import build_sam2_video_predictor
    from utils.memory_logger import MemoryBankLogger, samurai_filter_pass
    cfg = yaml.safe_load(open(CFG))
    spec = D.make_spec("davis2017", DAVIS, "blackswan", "JPEGImages/480p", "Annotations/480p")
    gt = D.load_gt(spec)
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    for name in ["sam2", "samurai"]:
        v = cfg["model"]["variants"][name]
        p = build_sam2_video_predictor(cfg["model"][v["config"]], cfg["model"]["checkpoint"], apply_postprocessing=False,
                                       hydra_overrides_extra=list(v["overrides"]))
        lg = MemoryBankLogger(p).install()
        with torch.inference_mode(), ac():
            st = p.init_state(video_path=spec.frames_dir)
        RI.run_object(p, lg, st, 1, gt["labels"][0] == 1, ac)
        pq = lg.per_query
        od = st["output_dict"]
        T = st["num_frames"]
        assert set(pq) == set(range(1, T))  # frame 0 = mask prompt, output directly (no memory read)
        for q in range(1, T):
            sp = pq[q]["spatial"]
            assert 0 in sp and (q - 1) in sp            # conditioning frame + previous frame always used
            assert len(sp) <= p.num_maskmem
            if name == "sam2":
                assert sp == sorted({0} | set(range(max(1, q - 6), q)))
                assert pq[q]["scanned"] == []
            else:
                for m in sp:
                    if m not in (0, q - 1):
                        assert samurai_filter_pass(p, od["non_cond_frame_outputs"][m])
            assert pq[q]["ptr"] == sorted({0} | set(range(max(1, q - 15), q)))
        # feature-metadata alignment: pooled vector of frame f equals pooling of the stored bank tensor
        for f in [0, 10, T - 1]:
            out = od["cond_frame_outputs"].get(f) or od["non_cond_frame_outputs"][f]
            r = extract_frame_vectors(out)
            assert np.allclose(r["maskmem_gap"], out["maskmem_features"].float().mean(dim=(-2, -1))[0].cpu().numpy())
