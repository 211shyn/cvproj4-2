"""End-to-end GPU tests.  Run with:

    SAMPLE_FRAMES_DIR=<dir of jpg frames> CUDA_VISIBLE_DEVICES=2 pytest tests/test_gpu_pipeline.py

They are skipped when no CUDA device, checkpoint or sample frames are available.
"""
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from real_fixture import BOY, GIRL, frames_available, make_real_sequence  # noqa: E402

from sambench.inference.modes import ModelSpec, build_predictor, effective_hparams  # noqa: E402
from sambench.inference.runner import (RunPaths, RunSettings, is_done, read_prediction,  # noqa: E402
                                       run_sequences, track_sequence)
from sambench.dataset.lasot import load_sequence  # noqa: E402
from sambench.logging.debug_hooks import SamuraiDebugLogger, load_jsonl  # noqa: E402

CKPT_DIR = Path(__file__).resolve().parents[2] / "sam2" / "checkpoints"
pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and frames_available()
         and (CKPT_DIR / "sam2.1_hiera_tiny.pt").is_file()),
    reason="needs CUDA, SAMPLE_FRAMES_DIR and the tiny checkpoint")

SETTINGS = RunSettings()


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic_lasot_like")
    make_real_sequence(root, "girl-1", GIRL, n_frames=45)
    make_real_sequence(root, "boy-1", BOY, n_frames=45)
    return root


@pytest.fixture(scope="module")
def predictors():
    out = {}
    for m in ("sam2", "samurai"):
        out[m] = build_predictor(ModelSpec(m, "tiny", CKPT_DIR))
    return out


def test_mode_flags(predictors):
    s2, sm = effective_hparams(predictors["sam2"]), effective_hparams(predictors["samurai"])
    assert s2["samurai_mode"] is False and s2["min_obj_score_logits"] == 0.0
    assert sm["samurai_mode"] is True and sm["min_obj_score_logits"] == -1
    # everything that is not a SAMURAI switch is identical between the two builds
    same = {"num_maskmem", "max_obj_ptrs_in_encoder", "memory_temporal_stride_for_eval",
            "max_cond_frames_in_attn", "multimask_output_in_sam", "fill_hole_area", "image_size"}
    for k in same:
        assert s2[k] == sm[k], k


@pytest.mark.parametrize("mode", ["sam2", "samurai"])
def test_debug_logging_does_not_change_output(predictors, data_root, mode):
    pred = predictors[mode]
    seq = load_sequence(data_root, "girl-1")
    base = track_sequence(pred, seq, SETTINGS).boxes
    logger = SamuraiDebugLogger(pred).attach()
    try:
        dbg = track_sequence(pred, seq, SETTINGS, logger).boxes
        recs = list(logger.records)
    finally:
        logger.detach()
    after = track_sequence(pred, seq, SETTINGS).boxes   # detach really restores the model
    assert np.array_equal(base, dbg), "debug hooks changed the predictions"
    assert np.array_equal(base, after)
    assert len(recs) == seq.num_frames
    assert [r["frame_idx"] for r in recs] == list(range(seq.num_frames))
    assert not any("debug_error" in r for r in recs)


def test_deterministic_repeat(predictors, data_root):
    seq = load_sequence(data_root, "girl-1")
    a = track_sequence(predictors["samurai"], seq, SETTINGS).boxes
    b = track_sequence(predictors["samurai"], seq, SETTINGS).boxes
    assert np.array_equal(a, b)


def test_state_reset_equals_fresh_model(predictors, data_root):
    """Tracking B after A on one model must equal tracking B on a fresh model."""
    seq_a, seq_b = load_sequence(data_root, "girl-1"), load_sequence(data_root, "boy-1")
    shared = predictors["samurai"]
    track_sequence(shared, seq_a, SETTINGS)                       # leaves Kalman state behind
    after_a = track_sequence(shared, seq_b, SETTINGS).boxes
    fresh = build_predictor(ModelSpec("samurai", "tiny", CKPT_DIR))
    assert np.array_equal(after_a, track_sequence(fresh, seq_b, SETTINGS).boxes)


def test_samurai_debug_record_contents(predictors, data_root):
    pred = predictors["samurai"]
    seq = load_sequence(data_root, "girl-1")
    logger = SamuraiDebugLogger(pred).attach()
    try:
        track_sequence(pred, seq, SETTINGS, logger)
        recs = logger.records
    finally:
        logger.detach()
    assert recs[0]["is_init_cond_frame"] and recs[0]["multimask_output"] is False
    later = recs[1:]
    assert all(r["multimask_output"] and len(r["ious"]) == 3 for r in later)
    assert all(0 <= r["selected_idx"] < 3 for r in later)
    assert all(r["kf_branch"] in {"init", "warmup", "kf_weighted"} for r in later)
    # once past the warm-up the KF scores must have been computed for all 3 candidates
    kf = [r for r in later if r["kf_branch"] == "kf_weighted"]
    assert kf, "sequence too short to leave the Kalman warm-up"
    assert all(len(r["kf_ious_candidates"]) == 3 and r["kf_predicted_xyxy_1024"] for r in kf)


@pytest.mark.parametrize("mode", ["sam2", "samurai"])
def test_logged_memory_frames_match_model(predictors, data_root, mode):
    """The mirrored memory-frame selection must agree with what the model actually attends to."""
    pred = predictors[mode]
    seq = load_sequence(data_root, "girl-1")
    seen = []
    orig = pred.memory_attention.forward

    def spy(*a, **k):
        seen.append(k["memory"].shape[0] - k.get("num_obj_ptr_tokens", 0))
        return orig(*a, **k)

    pred.memory_attention.forward = spy
    logger = SamuraiDebugLogger(pred).attach()
    try:
        track_sequence(pred, seq, SETTINGS, logger)
        recs = [r for r in logger.records if not r["is_init_cond_frame"]]
    finally:
        logger.detach()
        pred.memory_attention.__dict__.pop("forward", None)
    tokens_per_frame = 64 * 64
    assert len(seen) == len(recs)
    for r, spatial_tokens in zip(recs, seen):
        mf = r["memory_frames"]
        assert spatial_tokens == tokens_per_frame * (len(mf["cond"]) + len(mf["mem"])), r["frame_idx"]


def test_failure_isolation_and_resume(predictors, data_root, tmp_path):
    spec = ModelSpec("samurai", "tiny", CKPT_DIR)
    paths = RunPaths(tmp_path / "run", spec.tag)
    names = ["boy-1", "ghost-9", "girl-1"]                 # ghost-9 does not exist
    logs = []
    s = run_sequences(predictors["samurai"], spec, names, data_root, paths, SETTINGS, log=logs.append)
    assert s["done"] == ["boy-1", "girl-1"]
    assert [f["sequence"] for f in s["failed"]] == ["ghost-9"] and not s["aborted"]
    assert is_done(paths, "boy-1") and not is_done(paths, "ghost-9")
    fl = (paths.logs / f"failures_{spec.tag}.jsonl").read_text().splitlines()
    assert json.loads(fl[0])["sequence"] == "ghost-9"
    pred = read_prediction(paths.pred_file("girl-1"))
    assert pred.shape == (45, 4)
    meta = json.loads(paths.meta_file("girl-1").read_text())
    assert meta["times"]["fps"] > 0 and meta["peak_mem_allocated_mb"] > 0

    # simulate an interrupted run: remove one finished marker, rerun, only that one is redone
    paths.meta_file("boy-1").unlink()
    s2 = run_sequences(predictors["samurai"], spec, ["boy-1", "girl-1"], data_root, paths, SETTINGS,
                       log=logs.append)
    assert s2["done"] == ["boy-1"] and s2["skipped_resume"] == ["girl-1"]
