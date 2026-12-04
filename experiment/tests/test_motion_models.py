"""CPU unit tests for the selectable SAMURAI motion models (sam2/sam2/utils/motion_models.py).

Synthetic scenarios check *properties* of the filters; they do not replace tracking benchmarks.
The numbers behind the synthetic comparison are produced by scripts/synthetic_motion_eval.py.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from sam2.utils.kalman_filter import KalmanFilter
from sam2.utils.motion_models import (DEFAULTS, MOTION_MODELS, CVKalmanFilter, MotionKalmanFilter,
                                      build_motion_model, observation_confidence)

MODES = list(MOTION_MODELS)


# --------------------------------------------------------------------------- helpers
def make_track(T=120, kind="cv", seed=0, noise=2.0, h=100.0, a=0.6, jump=40.0):
    """Ground-truth xyah track and noisy observations."""
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=float)
    if kind == "cv":
        x, y = 100 + 3 * t, 200 + 1.5 * t
    elif kind == "ca":
        x, y = 100 + 0.5 * t + 0.05 * t ** 2, 200 + 0.03 * t ** 2
    elif kind == "abrupt":                      # velocity reverses and turns at t = 60
        vx = np.where(t < 60, 2.0, 2.0 - jump)
        vy = np.where(t < 60, 0.0, jump / 2)
        x, y = 300 + np.cumsum(vx), 200 + np.cumsum(vy)
    else:
        raise ValueError(kind)
    truth = np.stack([x, y, np.full(T, a), np.full(T, h)], 1)
    obs = truth.copy()
    obs[:, :2] += rng.normal(0, noise, (T, 2))
    obs[:, 3] += rng.normal(0, noise, T)
    return truth, obs


def run_filter(kf, truth, obs, conf=None, obj=None, missing=()):
    """One-step-ahead prediction error (prediction made *before* the frame's update)."""
    mean, cov = kf.initiate(obs[0])
    errs, traces = [], []
    for t in range(1, len(truth)):
        mean, cov = kf.predict(mean, cov)
        errs.append(float(np.linalg.norm(mean[:2] - truth[t, :2])))
        traces.append(float(np.trace(cov[:4, :4])))
        if t in missing:
            kf.observe_missing()
            continue
        mean, cov = kf.update(mean, cov, obs[t],
                              mask_score=None if conf is None else conf[t],
                              object_score_logit=None if obj is None else obj[t])
    return np.asarray(errs), np.asarray(traces), mean, cov


def assert_psd(cov, tol=1e-8):
    assert np.all(np.isfinite(cov))
    np.testing.assert_allclose(cov, cov.T, atol=1e-9 * max(1.0, np.abs(cov).max()))
    w = np.linalg.eigvalsh(0.5 * (cov + cov.T))
    assert w.min() >= -tol * max(1.0, np.abs(w).max())


# --------------------------------------------------------------------------- interface
def test_factory_and_interface():
    for mode in MODES:
        kf = build_motion_model(mode)
        assert kf.motion_model == mode
        assert kf.is_adaptive == mode.startswith("adaptive")
        for name in ("initiate", "predict", "project", "update", "multi_predict", "gating_distance",
                     "compute_iou", "xyxy_to_xyah", "xyah_to_xyxy", "reset", "observe_missing"):
            assert callable(getattr(kf, name)), (mode, name)
    assert isinstance(build_motion_model("cv"), CVKalmanFilter)
    assert isinstance(build_motion_model("cv"), KalmanFilter)
    with pytest.raises(ValueError):
        build_motion_model("ukf")
    with pytest.raises(TypeError):
        MotionKalmanFilter(order=3, not_a_param=1)


def test_ca_matrices():
    kf = build_motion_model("ca", dt=1.0)
    I, O = np.eye(4), np.zeros((4, 4))
    F = np.block([[I, I, 0.5 * I], [O, I, I], [O, O, I]])
    np.testing.assert_array_equal(kf._motion_mat, F)
    np.testing.assert_array_equal(kf._update_mat, np.block([[I, O, O]]))
    mean, cov = kf.initiate(np.array([100.0, 50.0, 0.5, 80.0]))
    assert mean.shape == (12,) and cov.shape == (12, 12)
    np.testing.assert_array_equal(mean[4:], 0.0)                       # zero initial velocity/acc
    m2, c2 = kf.predict(mean, cov)
    assert m2.shape == (12,) and c2.shape == (12, 12)
    pm, S = kf.project(m2, c2)
    assert pm.shape == (4,) and S.shape == (4, 4)
    # dt != 1 follows p + v dt + a dt^2 / 2
    kf2 = build_motion_model("ca", dt=0.5)
    s = np.r_[0, 0, 1, 10, 2, 0, 0, 0, 4, 0, 0, 0].astype(float)
    nxt = np.dot(kf2._motion_mat, s)
    assert nxt[0] == pytest.approx(2 * 0.5 + 0.5 * 4 * 0.25)
    assert nxt[4] == pytest.approx(2 + 4 * 0.5)
    assert nxt[8] == pytest.approx(4)
    # CV block structure
    cv = build_motion_model("adaptive_cv")
    np.testing.assert_array_equal(cv._motion_mat, np.block([[I, I], [O, I]]))


# --------------------------------------------------------------------------- regression
def _fixed_sequence():
    truth, obs = make_track(T=80, kind="abrupt", seed=3, jump=8.0)
    obs[40] = [0.0, 0.0, 0.0, 1.0]                       # an "empty mask" measurement (original accepts it)
    return obs


def _trajectory(kf, obs, **upd):
    mean, cov = kf.initiate(obs[0])
    out = []
    for z in obs[1:]:
        mean, cov = kf.predict(mean, cov)
        out.append((mean.copy(), cov.copy()))
        mean, cov = kf.update(mean, cov, z, **upd)
        out.append((mean.copy(), cov.copy()))
    return out


def test_cv_mode_is_bit_identical_to_original():
    obs = _fixed_sequence()
    ref = _trajectory(KalmanFilter(), obs)
    got = _trajectory(build_motion_model("cv"), obs)
    got_kw = _trajectory(build_motion_model("cv"), obs, mask_score=0.1, object_score_logit=-5.0)
    for (rm, rc), (gm, gc), (km, kc) in zip(ref, got, got_kw):
        np.testing.assert_array_equal(rm, gm)
        np.testing.assert_array_equal(rc, gc)
        np.testing.assert_array_equal(rm, km)              # scores are ignored by cv
        np.testing.assert_array_equal(rc, kc)
    # vectorised / auxiliary methods
    kf0, kf1 = KalmanFilter(), build_motion_model("cv")
    m, c = kf0.initiate(obs[0])
    M, C = np.stack([m, m + 1]), np.stack([c, 2 * c])
    for a, b in zip(kf0.multi_predict(M, C), kf1.multi_predict(M, C)):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(kf0.gating_distance(m, c, obs[:5]), kf1.gating_distance(m, c, obs[:5]))
    boxes = [[90, 190, 160, 300], [0, 0, 0, 0]]
    assert kf0.compute_iou(m[:4], boxes) == kf1.compute_iou(m[:4], boxes)


def _valid_obs_sequence():
    truth, obs = make_track(T=80, kind="abrupt", seed=3, jump=8.0)
    return obs


def test_generic_cv_matches_original():
    """MotionKalmanFilter(order=2) re-implements the original maths (no adaptive terms)."""
    obs = _valid_obs_sequence()
    ref = _trajectory(KalmanFilter(), obs)
    got = _trajectory(MotionKalmanFilter(order=2, adaptive=False), obs)
    for (rm, rc), (gm, gc) in zip(ref, got):
        np.testing.assert_allclose(gm, rm, rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(gc, rc, rtol=1e-8, atol=1e-8)


def test_adaptive_cv_reduces_to_original_with_full_confidence_and_small_nis():
    obs = _valid_obs_sequence()
    kf = build_motion_model("adaptive_cv")
    got = _trajectory(kf, obs)                             # no scores -> confidence 1 -> R_t = R_base
    ref = _trajectory(KalmanFilter(), obs)
    assert kf.q_scale == pytest.approx(1.0)                # NIS never exceeded the threshold here
    for (rm, rc), (gm, gc) in zip(ref, got):
        np.testing.assert_allclose(gm, rm, rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(gc, rc, rtol=1e-8, atol=1e-8)


def test_ca_with_zero_acceleration_noise_reduces_to_cv():
    obs = _valid_obs_sequence()
    ca = MotionKalmanFilter(order=3, std_weight_acceleration=0.0, std_aspect_acceleration=0.0)
    got = _trajectory(ca, obs)
    ref = _trajectory(KalmanFilter(), obs)
    for (rm, rc), (gm, gc) in zip(ref, got):
        np.testing.assert_allclose(gm[:8], rm, rtol=1e-10, atol=1e-8)
        np.testing.assert_array_equal(gm[8:], 0.0)
        np.testing.assert_allclose(gc[:8, :8], rc, rtol=1e-8, atol=1e-8)


# --------------------------------------------------------------------------- scenarios
SEEDS = range(5)


def _mean_err(mode, kind, sl, **kw):
    vals = []
    for s in SEEDS:
        truth, obs = make_track(kind=kind, seed=s, **kw)
        e, *_ = run_filter(build_motion_model(mode), truth, obs)
        vals.append(e[sl].mean())
    return float(np.mean(vals))


def test_scenario1_constant_velocity_ca_not_much_worse():
    cv = _mean_err("cv", "cv", slice(20, None))
    ca = _mean_err("ca", "cv", slice(20, None))
    assert ca <= 1.3 * cv, (ca, cv)


def test_scenario2_constant_acceleration_ca_beats_cv():
    late = slice(40, None)
    cv = _mean_err("cv", "ca", late)
    ca = _mean_err("ca", "ca", late)
    assert ca < cv, (ca, cv)


def test_scenario3_abrupt_change_adaptive_q_mechanism():
    truth, obs = make_track(kind="abrupt", seed=0, jump=40.0)
    T = len(truth)
    hi = run_filter(build_motion_model("adaptive_cv"), truth, obs, conf=np.ones(T), obj=np.full(T, 20.0))
    kf_hi = build_motion_model("adaptive_cv")
    mean, cov = kf_hi.initiate(obs[0])
    q_hi = []
    for t in range(1, T):
        mean, cov = kf_hi.predict(mean, cov)
        mean, cov = kf_hi.update(mean, cov, obs[t], mask_score=1.0, object_score_logit=20.0)
        q_hi.append(kf_hi.q_scale)
    q_hi = np.asarray(q_hi)
    assert q_hi[:55].max() == pytest.approx(1.0)          # stable motion: no inflation
    assert q_hi[59:75].max() > 1.5                        # large consistent innovation, trusted mask
    assert q_hi[-1] < 1.1                                 # relaxes back after the change
    # same innovations but low confidence -> Q is never inflated
    kf_lo = build_motion_model("adaptive_cv")
    mean, cov = kf_lo.initiate(obs[0])
    for t in range(1, T):
        mean, cov = kf_lo.predict(mean, cov)
        mean, cov = kf_lo.update(mean, cov, obs[t], mask_score=0.3, object_score_logit=20.0)
        assert kf_lo.q_scale == pytest.approx(1.0)
    # the CA model reacts to the change much faster than CV (recorded, see synthetic report)
    post = slice(59, 79)
    assert _mean_err("ca", "abrupt", post, jump=40.0) < _mean_err("cv", "abrupt", post, jump=40.0)
    assert np.all(np.isfinite(hi[0]))


def test_scenario4_low_confidence_outliers_are_down_weighted():
    truth, obs = make_track(kind="cv", seed=1)
    T = len(truth)
    conf = np.full(T, 0.95)
    idx = np.arange(30, T, 10)
    obs[idx, :2] += 80.0                                   # wrong-mask jumps
    conf[idx] = 0.1
    e_cv, *_ = run_filter(build_motion_model("cv"), truth, obs, conf=conf, obj=np.full(T, 10.0))
    e_ad, *_ = run_filter(build_motion_model("adaptive_cv"), truth, obs, conf=conf, obj=np.full(T, 10.0))
    after = idx[:-1]                                       # prediction right after an outlier
    assert e_ad[after].mean() < 0.7 * e_cv[after].mean()
    kf = build_motion_model("adaptive_cv")
    m, c = kf.initiate(obs[0])
    m, c = kf.predict(m, c)
    kf.update(m, c, obs[1], mask_score=0.1, object_score_logit=10.0)
    assert kf.last_info["r_scale"] == pytest.approx(1 + DEFAULTS["lambda_r"] * (1 - 0.1 * 1 / (1 + math.exp(-10))))
    kf.update(m, c, obs[1], mask_score=1.0, object_score_logit=50.0)
    assert kf.last_info["r_scale"] == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("mode", MODES)
def test_scenario5_occlusion_recovery(mode):
    truth, obs = make_track(kind="cv", seed=2)
    missing = set(range(50, 65))
    e, tr, mean, cov = run_filter(build_motion_model(mode), truth, obs, missing=missing)
    assert np.all(np.isfinite(e))
    assert tr[63] > tr[48]                                  # uncertainty grows while occluded
    assert e[64] < 40.0                                     # first frame after re-appearance (index t-1)
    assert e[75:].mean() < 5.0                              # recovered
    assert_psd(cov)


# --------------------------------------------------------------------------- numerical stability
@pytest.mark.parametrize("mode", ["ca", "adaptive_cv", "adaptive_ca"])
def test_invalid_measurements_are_rejected(mode):
    kf = build_motion_model(mode)
    m, c = kf.initiate(np.array([100.0, 100.0, 0.5, 50.0]))
    m, c = kf.predict(m, c)
    empty = kf.xyxy_to_xyah([0, 0, 0, 0])                    # -> [0, 0, 0, 1] (aspect 0)
    for z in (empty, [np.nan, 1, 1, 1], [1, 1, 1, -5], [1, 1, np.inf, 1]):
        m2, c2 = kf.update(m, c, np.asarray(z, float), mask_score=0.9, object_score_logit=5.0)
        np.testing.assert_array_equal(m2, m)
        np.testing.assert_array_equal(c2, c)
        assert kf.last_info["valid"] is False


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("box", [[0, 0, 500, 10], [0, 0, 2, 600], [10, 10, 11, 11], [5, 5, 5.5, 6]])
def test_extreme_boxes_stay_finite(mode, box):
    kf = build_motion_model(mode)
    z = np.asarray(kf.xyxy_to_xyah(box), float)
    m, c = kf.initiate(z)
    rng = np.random.default_rng(0)
    for _ in range(50):
        m, c = kf.predict(m, c)
        zz = z * (1 + 0.05 * rng.normal(size=4))
        zz[2:] = np.abs(zz[2:])
        m, c = kf.update(m, c, zz, mask_score=0.8, object_score_logit=2.0)
    assert np.all(np.isfinite(m))
    assert_psd(c)
    assert all(np.isfinite(kf.xyah_to_xyxy(m[:4])))


@pytest.mark.parametrize("mode", MODES)
def test_large_innovation(mode):
    kf = build_motion_model(mode)
    m, c = kf.initiate(np.array([100.0, 100.0, 0.5, 50.0]))
    for z in ([1e5, -1e5, 0.5, 50.0], [100.0, 100.0, 40.0, 5000.0]):
        m, c = kf.predict(m, c)
        m, c = kf.update(m, c, np.asarray(z), mask_score=1.0, object_score_logit=10.0)
        assert np.all(np.isfinite(m))
        assert_psd(c)
    if kf.is_adaptive:
        assert 1.0 <= kf.q_scale <= DEFAULTS["q_scale_max"]


@pytest.mark.parametrize("mode", MODES)
def test_long_run_covariance_symmetric_psd(mode):
    rng = np.random.default_rng(1)
    kf = build_motion_model(mode)
    z = np.array([200.0, 300.0, 0.7, 120.0])
    m, c = kf.initiate(z)
    for t in range(5000):
        m, c = kf.predict(m, c)
        z = z + np.r_[rng.normal(0, 3, 2), 0, rng.normal(0, 1)]
        z[3] = max(z[3], 20.0)
        if t % 37 == 0:
            kf.observe_missing()
            continue
        m, c = kf.update(m, c, z, mask_score=rng.uniform(0, 1), object_score_logit=rng.normal(0, 5))
    assert np.all(np.isfinite(m))
    assert_psd(c, tol=1e-7)
    if kf.is_adaptive:
        assert 1.0 <= kf.q_scale <= DEFAULTS["q_scale_max"]


@pytest.mark.parametrize("mode", ["ca", "adaptive_ca"])
def test_ca_prediction_keeps_positive_size(mode):
    kf = build_motion_model(mode)
    m, c = kf.initiate(np.array([100.0, 100.0, 0.5, 20.0]))
    m[7], m[11] = -5.0, -2.0                                  # shrinking fast and decelerating
    m[6], m[10] = -0.1, -0.05
    for _ in range(30):
        m, c = kf.predict(m, c)
        assert m[3] >= DEFAULTS["min_height"] and m[2] >= DEFAULTS["min_aspect"]
    x1, y1, x2, y2 = kf.xyah_to_xyxy(m[:4])
    assert x2 >= x1 and y2 >= y1


def test_reset_between_videos():
    kf = build_motion_model("adaptive_ca")
    truth, obs = make_track(kind="abrupt", seed=0, jump=40.0)
    run_filter(kf, truth, obs, conf=np.ones(len(truth)), obj=np.full(len(truth), 20.0))
    kf.q_scale = 3.0
    m, c = kf.initiate(obs[0])                                # new video / KF re-initialisation
    assert kf.q_scale == 1.0 and kf.last_info is None
    kf.q_scale = 3.0
    kf.reset()
    assert kf.q_scale == 1.0
    # two filters used for two videos do not share state
    a, b = build_motion_model("adaptive_cv"), build_motion_model("adaptive_cv")
    a.q_scale = 2.0
    assert b.q_scale == 1.0


@pytest.mark.parametrize("mode", MODES)
def test_multi_predict_matches_predict(mode):
    kf = build_motion_model(mode)
    rng = np.random.default_rng(4)
    means, covs = [], []
    for k in range(4):
        m, c = kf.initiate(np.array([50.0 + k, 60.0, 0.4 + 0.1 * k, 30.0 + 10 * k]))
        m = m + rng.normal(0, 0.01, m.shape)
        means.append(m)
        covs.append(c)
    if kf.is_adaptive:
        kf.q_scale = 1.7
    M, C = kf.multi_predict(np.stack(means), np.stack(covs))
    for k in range(4):
        m1, c1 = kf.predict(means[k], covs[k])
        np.testing.assert_allclose(M[k], m1, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(C[k], c1, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("mode", MODES)
def test_kf_iou_uses_first_four_state_entries(mode):
    kf = build_motion_model(mode)
    m, c = kf.initiate(np.asarray(kf.xyxy_to_xyah([10, 20, 110, 220]), float))
    ious = kf.compute_iou(m[:4], [[10, 20, 110, 220], [0, 0, 0, 0], [500, 500, 600, 600]])
    assert ious[0] == pytest.approx(1.0) and ious[1] == 0 and ious[2] == 0


def test_observation_confidence():
    assert observation_confidence(None, None) == 1.0
    assert observation_confidence(1.7, None) == 1.0                    # clipped
    assert observation_confidence(-0.2, 10.0) == 0.0
    assert observation_confidence(0.5, 0.0) == pytest.approx(0.25)
    assert observation_confidence(float("nan"), 3.0) == 0.0
    assert observation_confidence(0.9, -1000.0) == pytest.approx(0.0, abs=1e-12)
    assert observation_confidence(0.9, 1000.0) == pytest.approx(0.9)


def test_gating_distance_shapes():
    for mode in MODES:
        kf = build_motion_model(mode)
        m, c = kf.initiate(np.array([10.0, 10.0, 1.0, 10.0]))
        d = kf.gating_distance(m, c, np.array([[10.0, 10.0, 1.0, 10.0], [20.0, 10.0, 1.0, 10.0]]))
        assert d.shape == (2,) and d[0] == pytest.approx(0.0) and d[1] > 0
