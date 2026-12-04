"""Selectable motion models for SAMURAI's motion-aware mask selection.

Four modes share one interface (that of the original ``KalmanFilter`` in
``kalman_filter.py``: ``initiate / predict / project / update / multi_predict /
gating_distance / compute_iou / xyxy_to_xyah / xyah_to_xyxy``):

=============  ===========================  ===============  ========================
mode           class                        state            adaptive Q / R
=============  ===========================  ===============  ========================
``cv``         ``CVKalmanFilter``           8  (x y a h + v) no  (== original SAMURAI)
``ca``         ``MotionKalmanFilter(3)``    12 (+ accel.)    no
``adaptive_cv````MotionKalmanFilter(2)``    8                yes
``adaptive_ca````MotionKalmanFilter(3)``    12               yes
=============  ===========================  ===============  ========================

The state keeps the repository's **xyah** box parameterisation (centre x, centre y,
aspect ratio a = w / h, height h) -- *not* the xywh of the paper's text.

``cv`` is the untouched original filter (it subclasses ``KalmanFilter`` and only accepts and
ignores the optional confidence arguments of ``update``), so selecting ``cv`` reproduces the
original SAMURAI numerically.

Both the constant-velocity and the constant-acceleration model are *linear* state-transition
models; the CA model only adds a (random-walk) acceleration term and cannot represent arbitrary
non-linear motion.  The adaptive confidence is a heuristic reliability indicator, not a
calibrated probability.  CA- and adaptive Kalman filters are well-known techniques; this module
only adapts them to SAMURAI's mask-affinity / object-score signals.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.linalg

from .kalman_filter import KalmanFilter, chi2inv95

MOTION_MODELS = ("cv", "ca", "adaptive_cv", "adaptive_ca")

# Defaults (see docs/motion_models.md for the rationale of each value).
DEFAULTS = dict(
    std_weight_position=1.0 / 20,         # original SAMURAI
    std_weight_velocity=1.0 / 160,        # original SAMURAI
    std_weight_acceleration=1.0 / 1280,   # velocity weight / 8 (same ratio as position -> velocity)
    std_aspect_acceleration=1.25e-6,      # aspect velocity std (1e-5) / 8; aspect is unit-less
    acc_init_scale=10.0,                  # initial/process std ratio, as the original uses for velocity
    lambda_r=4.0,
    lambda_q=1.0,
    q_scale_max=5.0,
    q_ema_beta=0.8,
    confidence_threshold=0.5,
    nis_threshold=chi2inv95[4],           # 9.4877; theoretical reference only
    min_height=1.0,
    min_aspect=1e-3,
)


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def observation_confidence(mask_score, object_score_logit) -> float:
    """Heuristic reliability in [0, 1]: ``clip(mask_affinity, 0, 1) * sigmoid(object_logit)``.

    ``None`` for an input means "unknown" and contributes a factor of 1 (fully trusted), so the
    filters keep the original behaviour when no score is passed.  Non-finite values give 0.
    """
    c = 1.0
    if mask_score is not None:
        m = float(mask_score)
        c *= min(max(m, 0.0), 1.0) if math.isfinite(m) else 0.0
    if object_score_logit is not None:
        o = float(object_score_logit)
        c *= _sigmoid(o) if math.isfinite(o) else 0.0
    return c


class CVKalmanFilter(KalmanFilter):
    """The original SAMURAI constant-velocity filter (mode ``cv``).

    All maths is inherited unchanged.  ``update`` additionally accepts the optional
    ``mask_score`` / ``object_score_logit`` keywords of the adaptive filters and ignores them.
    """

    motion_model = "cv"
    order = 2
    is_adaptive = False

    def __init__(self, dt: float = 1.0):
        super().__init__()
        self.dt = float(dt)
        if self.dt != 1.0:
            for i in range(4):
                self._motion_mat[i, 4 + i] = self.dt
        self.last_info = None
        self.q_scale = 1.0

    def reset(self):
        self.last_info = None

    def update(self, mean, covariance, measurement, mask_score=None, object_score_logit=None):
        return super().update(mean, covariance, measurement)

    def observe_missing(self):
        """No-op: the original filter has no adaptive state."""


class MotionKalmanFilter(KalmanFilter):
    """Linear Kalman filter of polynomial order 2 (CV) or 3 (CA), optionally with adaptive noise.

    State ``[x, y, a, h, vx, vy, va, vh(, ax, ay, aa, ah)]``; measurement ``[x, y, a, h]``.

    Noise follows the original height-proportional scheme (std = weight * h for x, y, h; small
    constants for the aspect ratio).  With ``adaptive=True``:

    * R_t = R_base * (1 + lambda_r * (1 - c_t)),  c_t = clip(mask, 0, 1) * sigmoid(obj_logit)
    * NIS_t = innov^T S^-1 innov  (Cholesky solve) drives a q_scale used by the *next* predict:
      q_target = clip(1 + lambda_q * c_t * max(0, NIS/nis_thr - 1), 1, q_scale_max) when
      c_t >= confidence_threshold, otherwise 1;  q_scale <- beta*q_scale + (1-beta)*q_target.
      Missing / invalid observations also relax q_scale towards 1.

    ``q_scale`` is the only adaptive state; it lives on the filter object (SAMURAI tracks one
    object per model) and is reset by ``initiate`` and ``reset``.
    """

    def __init__(self, order: int = 2, adaptive: bool = False, dt: float = 1.0, **params):
        if order not in (2, 3):
            raise ValueError("order must be 2 (constant velocity) or 3 (constant acceleration)")
        unknown = set(params) - set(DEFAULTS)
        if unknown:
            raise TypeError(f"unknown motion-model parameter(s): {sorted(unknown)}")
        p = dict(DEFAULTS)
        p.update({k: v for k, v in params.items() if v is not None})
        self.params = p
        self.order = order
        self.is_adaptive = bool(adaptive)
        self.motion_model = ("adaptive_" if adaptive else "") + ("cv" if order == 2 else "ca")
        self.dt = float(dt)
        if not (self.dt > 0 and math.isfinite(self.dt)):
            raise ValueError("dt must be a positive finite number")

        ndim = 4
        self.ndim = ndim
        self.state_dim = ndim * order
        # F = [[I, dt I, dt^2/2 I], [0, I, dt I], [0, 0, I]]  (top-left 2x2 block for CV)
        self._motion_mat = np.eye(self.state_dim)
        for blk in range(order):
            for k in range(1, order - blk):
                c = self.dt ** k / math.factorial(k)
                r0, c0 = blk * ndim, (blk + k) * ndim
                self._motion_mat[r0:r0 + ndim, c0:c0 + ndim] = c * np.eye(ndim)
        self._update_mat = np.eye(ndim, self.state_dim)              # H = [I, 0(, 0)]

        self._std_weight_position = p["std_weight_position"]
        self._std_weight_velocity = p["std_weight_velocity"]
        self._std_weight_acceleration = p["std_weight_acceleration"]
        self.q_scale = 1.0
        self.last_info = None

    # ------------------------------------------------------------------ noise
    def _h(self, h):
        """Height used for noise scaling (guards against h <= 0 / NaN)."""
        h = np.asarray(h, dtype=float)
        return np.where(np.isfinite(h), np.maximum(h, self.params["min_height"]), self.params["min_height"])

    def _process_std(self, h):
        """Per-step process-noise std, shape (state_dim,) or (state_dim, N)."""
        h = self._h(h)
        one = np.ones_like(h)
        wp, wv, wa = self._std_weight_position, self._std_weight_velocity, self._std_weight_acceleration
        std = [wp * h, wp * h, 1e-2 * one, wp * h,
               wv * h, wv * h, 1e-5 * one, wv * h]
        if self.order == 3:
            std += [wa * h, wa * h, self.params["std_aspect_acceleration"] * one, wa * h]
        return np.asarray(std)

    def _measurement_std(self, h):
        h = self._h(h)
        wp = self._std_weight_position
        return np.asarray([wp * h, wp * h, 1e-1 * np.ones_like(h), wp * h])

    # ------------------------------------------------------------------ helpers
    def reset(self):
        self.q_scale = 1.0
        self.last_info = None

    @staticmethod
    def _symmetrize(cov):
        return 0.5 * (cov + np.swapaxes(cov, -1, -2))

    def _clamp_mean(self, mean):
        """Keep a > 0 and h > 0 (a CA prediction can extrapolate them below zero)."""
        mean = np.array(mean, dtype=float, copy=True)
        a, h = mean[..., 2], mean[..., 3]
        mean[..., 2] = np.where(np.isfinite(a), np.maximum(a, self.params["min_aspect"]), self.params["min_aspect"])
        mean[..., 3] = np.where(np.isfinite(h), np.maximum(h, self.params["min_height"]), self.params["min_height"])
        return mean

    def _valid_measurement(self, z) -> bool:
        return z.shape == (4,) and bool(np.all(np.isfinite(z))) and z[2] > 0 and z[3] > 0

    def _robust_cholesky(self, S):
        S = self._symmetrize(S)
        jitter = 0.0
        for _ in range(6):
            try:
                return scipy.linalg.cho_factor(S + jitter * np.eye(len(S)), lower=True, check_finite=False), S
            except (np.linalg.LinAlgError, scipy.linalg.LinAlgError):
                jitter = 1e-9 if jitter == 0 else jitter * 100
        raise np.linalg.LinAlgError("innovation covariance is not positive definite")

    # ------------------------------------------------------------------ KF API
    def initiate(self, measurement):
        """New track: position = measurement, velocity (and acceleration) = 0. Resets q_scale."""
        z = np.asarray(measurement, dtype=float).reshape(4)
        self.reset()
        mean = np.r_[z, np.zeros(self.state_dim - 4)]
        h = self._h(z[3])
        wp, wv, wa = self._std_weight_position, self._std_weight_velocity, self._std_weight_acceleration
        std = [2 * wp * h, 2 * wp * h, 1e-2, 2 * wp * h,
               10 * wv * h, 10 * wv * h, 1e-5, 10 * wv * h]
        if self.order == 3:
            s = self.params["acc_init_scale"]
            std += [s * wa * h, s * wa * h, s * self.params["std_aspect_acceleration"], s * wa * h]
        return mean, np.diag(np.square(np.asarray(std, dtype=float)))

    def predict(self, mean, covariance):
        """x' = F x,  P' = F P F^T + q_scale * Q(h)."""
        mean = np.asarray(mean, dtype=float)
        motion_cov = np.diag(np.square(self._process_std(mean[3]))) * self.q_scale
        new_mean = self._clamp_mean(np.dot(mean, self._motion_mat.T))
        new_cov = np.linalg.multi_dot((self._motion_mat, covariance, self._motion_mat.T)) + motion_cov
        return new_mean, self._symmetrize(new_cov)

    def multi_predict(self, mean, covariance):
        """Vectorised ``predict`` (N states); uses the filter's current q_scale for every row."""
        mean = np.asarray(mean, dtype=float)
        sqr = np.square(self._process_std(mean[:, 3])).T                     # (N, n)
        motion_cov = np.einsum("ni,ij->nij", sqr, np.eye(self.state_dim)) * self.q_scale
        new_mean = self._clamp_mean(np.dot(mean, self._motion_mat.T))
        new_cov = np.einsum("ij,njk,lk->nil", self._motion_mat, covariance, self._motion_mat) + motion_cov
        return new_mean, self._symmetrize(new_cov)

    def project(self, mean, covariance, r_scale: float = 1.0):
        """Measurement-space mean and S = H P H^T + r_scale * R(h)."""
        mean = np.asarray(mean, dtype=float)
        innovation_cov = np.diag(np.square(self._measurement_std(mean[3]))) * r_scale
        proj_mean = np.dot(self._update_mat, mean)
        proj_cov = np.linalg.multi_dot((self._update_mat, covariance, self._update_mat.T))
        return proj_mean, proj_cov + innovation_cov

    def update(self, mean, covariance, measurement, mask_score=None, object_score_logit=None):
        """Correction step.  Invalid measurements (non-finite, a <= 0 or h <= 0) are rejected."""
        mean = np.asarray(mean, dtype=float)
        z = np.asarray(measurement, dtype=float).reshape(-1)
        if not self._valid_measurement(z):
            self.observe_missing(reason="invalid_measurement")
            return mean, covariance

        conf = observation_confidence(mask_score, object_score_logit) if self.is_adaptive else 1.0
        r_scale = 1.0 + self.params["lambda_r"] * (1.0 - conf) if self.is_adaptive else 1.0
        proj_mean, S = self.project(mean, covariance, r_scale)
        (chol, lower), S = self._robust_cholesky(S)
        PHt = np.dot(covariance, self._update_mat.T)
        kalman_gain = scipy.linalg.cho_solve((chol, lower), PHt.T, check_finite=False).T
        innovation = z - proj_mean
        nis = float(innovation @ scipy.linalg.cho_solve((chol, lower), innovation, check_finite=False))

        new_mean = mean + np.dot(innovation, kalman_gain.T)
        new_cov = self._symmetrize(covariance - np.linalg.multi_dot((kalman_gain, S, kalman_gain.T)))
        if not (np.all(np.isfinite(new_mean)) and np.all(np.isfinite(new_cov))):
            self.observe_missing(reason="non_finite_update")
            return mean, covariance
        new_mean = self._clamp_mean(new_mean)

        q_target = None
        if self.is_adaptive:
            q_target = self._adapt_q(nis, conf)
        self.last_info = {"valid": True, "confidence": conf, "r_scale": r_scale, "nis": nis,
                          "q_target": q_target, "q_scale": self.q_scale}
        return new_mean, new_cov

    def _adapt_q(self, nis: float, conf: float) -> float:
        p = self.params
        if conf < p["confidence_threshold"] or not math.isfinite(nis):
            q_target = 1.0                       # unreliable mask: never inflate Q, relax to 1
        else:
            motion_change = max(0.0, nis / p["nis_threshold"] - 1.0)
            q_target = min(max(1.0 + p["lambda_q"] * conf * motion_change, 1.0), p["q_scale_max"])
        b = p["q_ema_beta"]
        self.q_scale = b * self.q_scale + (1.0 - b) * q_target
        return q_target

    def observe_missing(self, reason: str = "missing"):
        """No usable observation this frame: relax q_scale towards 1 (adaptive modes only)."""
        if self.is_adaptive:
            b = self.params["q_ema_beta"]
            self.q_scale = b * self.q_scale + (1.0 - b) * 1.0
        self.last_info = {"valid": False, "reason": reason, "q_scale": self.q_scale}

    def gating_distance(self, mean, covariance, measurements, only_position=False, metric="maha"):
        mean, covariance = self.project(mean, covariance)
        measurements = np.asarray(measurements, dtype=float)
        if only_position:
            mean, covariance = mean[:2], covariance[:2, :2]
            measurements = measurements[:, :2]
        d = measurements - mean
        if metric == "gaussian":
            return np.sum(d * d, axis=1)
        if metric == "maha":
            L = np.linalg.cholesky(covariance)
            z = scipy.linalg.solve_triangular(L, d.T, lower=True, check_finite=False)
            return np.sum(z * z, axis=0)
        raise ValueError("invalid distance metric")


def build_motion_model(motion_model: str = "cv", dt: float = 1.0, **params):
    """Factory used by ``SAM2Base``.  ``params`` are ignored by ``cv`` (the original filter)."""
    if motion_model == "cv":
        return CVKalmanFilter(dt=dt)
    if motion_model == "ca":
        return MotionKalmanFilter(order=3, adaptive=False, dt=dt, **params)
    if motion_model == "adaptive_cv":
        return MotionKalmanFilter(order=2, adaptive=True, dt=dt, **params)
    if motion_model == "adaptive_ca":
        return MotionKalmanFilter(order=3, adaptive=True, dt=dt, **params)
    raise ValueError(f"unknown motion_model {motion_model!r}; choose one of {MOTION_MODELS}")
