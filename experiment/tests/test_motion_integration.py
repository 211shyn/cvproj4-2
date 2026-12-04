"""CPU integration tests: Hydra configs -> SAM2Base motion model wiring (no checkpoint, no GPU).

The network is randomly initialised (Tiny config) only to check the configuration plumbing and the
Kalman-observation helper; tracking quality is evaluated on GPU with the real checkpoint.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sam2.build_sam import build_sam2_video_predictor
from sam2.utils.kalman_filter import KalmanFilter
from sam2.utils.motion_models import CVKalmanFilter, MotionKalmanFilter

CFG = "configs/samurai/sam2.1_hiera_t.yaml"


@pytest.fixture(scope="module")
def build():
    cache = {}

    def _b(*overrides):
        key = tuple(overrides)
        if key not in cache:
            cache[key] = build_sam2_video_predictor(CFG, None, device="cpu",
                                                    hydra_overrides_extra=list(overrides))
        return cache[key]
    return _b


def test_default_config_is_original_cv(build):
    m = build()
    assert m.samurai_mode and m.motion_model == "cv"
    assert type(m.kf) is CVKalmanFilter and isinstance(m.kf, KalmanFilter)
    assert m.motion_skip_invalid_obs is False
    assert m.kf_score_weight == 0.25                      # unchanged SAMURAI hyper-parameters


@pytest.mark.parametrize("mode,order,adaptive", [("ca", 3, False), ("adaptive_cv", 2, True),
                                                 ("adaptive_ca", 3, True)])
def test_motion_model_override(build, mode, order, adaptive):
    m = build(f"++model.motion_model={mode}")
    assert m.motion_model == mode
    assert isinstance(m.kf, MotionKalmanFilter)
    assert m.kf.order == order and m.kf.is_adaptive == adaptive
    assert m.motion_skip_invalid_obs is adaptive          # auto: only adaptive modes skip empty masks
    assert m.kf.params["lambda_r"] == 4.0 and m.kf.params["nis_threshold"] == pytest.approx(9.4877)
    # SAMURAI selection hyper-parameters are untouched by the motion model choice
    base = build()
    for k in ("kf_score_weight", "stable_frames_threshold", "stable_ious_threshold",
              "memory_bank_iou_threshold", "memory_bank_obj_score_threshold",
              "memory_bank_kf_score_threshold", "num_maskmem", "min_obj_score_logits"):
        assert getattr(m, k) == getattr(base, k), k


def test_yaml_hyperparameters_reach_the_filter(build):
    m = build("++model.motion_model=adaptive_ca", "++model.adaptive_lambda_r=2.5",
              "++model.motion_std_weight_acceleration=0.001", "++model.motion_skip_invalid_obs=false")
    assert m.kf.params["lambda_r"] == 2.5
    assert m.kf.params["std_weight_acceleration"] == 0.001
    assert m.motion_skip_invalid_obs is False


def test_invalid_motion_model_raises():
    with pytest.raises(Exception):
        build_sam2_video_predictor(CFG, None, device="cpu",
                                   hydra_overrides_extra=["++model.motion_model=ukf"])


def _arm(m):
    m.kf_mean, m.kf_covariance = m.kf.initiate(np.asarray(m.kf.xyxy_to_xyah([100, 100, 200, 300]), float))
    m.kf_mean, m.kf_covariance = m.kf.predict(m.kf_mean, m.kf_covariance)


def test_kf_observe_cv_is_the_original_update(build):
    m = build()
    _arm(m)
    ref = KalmanFilter().update(m.kf_mean, m.kf_covariance, KalmanFilter().xyxy_to_xyah([102, 98, 205, 301]))
    m._kf_observe([102, 98, 205, 301], torch.tensor([0.9]), torch.tensor([[3.0]]))
    np.testing.assert_array_equal(m.kf_mean, ref[0])
    np.testing.assert_array_equal(m.kf_covariance, ref[1])
    # an empty mask is still used by cv (original behaviour kept on purpose)
    before = m.kf_mean.copy()
    m._kf_observe([0, 0, 0, 0], torch.tensor([0.9]), torch.tensor([[3.0]]))
    assert not np.array_equal(m.kf_mean, before)


def test_kf_observe_adaptive_passes_scores_and_skips_empty_masks(build):
    m = build("++model.motion_model=adaptive_cv")
    _arm(m)
    m._kf_observe([102, 98, 205, 301], torch.tensor([0.6], dtype=torch.float16), torch.tensor([[0.0]]))
    assert m.kf.last_info["valid"] is True
    assert m.kf.last_info["confidence"] == pytest.approx(0.6 * 0.5, rel=1e-3)
    assert m.kf.last_info["r_scale"] == pytest.approx(1 + 4.0 * (1 - 0.3), rel=1e-3)
    mean, cov = m.kf_mean.copy(), m.kf_covariance.copy()
    m._kf_observe([0, 0, 0, 0], torch.tensor([0.9]), torch.tensor([[3.0]]))
    np.testing.assert_array_equal(m.kf_mean, mean)
    np.testing.assert_array_equal(m.kf_covariance, cov)
    assert m.kf.last_info["valid"] is False


def test_reset_motion_state(build):
    m = build("++model.motion_model=adaptive_ca")
    _arm(m)
    m.stable_frames, m.kf.q_scale = 20, 3.0
    m.reset_motion_state()
    assert m.kf_mean is None and m.kf_covariance is None and m.stable_frames == 0
    assert m.kf.q_scale == 1.0
