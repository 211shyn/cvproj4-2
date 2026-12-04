# Motion models for SAMURAI (`cv`, `ca`, `adaptive_cv`, `adaptive_ca`)

Implementation: [`sam2/sam2/utils/motion_models.py`](../sam2/sam2/utils/motion_models.py); wiring in
`SAM2Base.__init__`, `SAM2Base._kf_observe`, `SAM2Base.reset_motion_state`
([`sam2/sam2/modeling/sam2_base.py`](../sam2/sam2/modeling/sam2_base.py)); config keys in
`sam2/sam2/configs/samurai/*.yaml`. Baseline analysis: [`baseline_analysis.md`](baseline_analysis.md).

| mode | class | state | adaptive Q / R | empty-mask observation |
|---|---|---|---|---|
| `cv` (default) | `CVKalmanFilter` = original `KalmanFilter` (subclass, maths inherited) | 8 | no | used (original behaviour) |
| `ca` | `MotionKalmanFilter(order=3)` | 12 | no | used (`a = 0` measurement is numerically safe; clamped) |
| `adaptive_cv` | `MotionKalmanFilter(order=2, adaptive=True)` | 8 | yes | skipped |
| `adaptive_ca` | `MotionKalmanFilter(order=3, adaptive=True)` | 12 | yes | skipped |

All four expose `initiate / predict / project / update / multi_predict / gating_distance / compute_iou /
xyxy_to_xyah / xyah_to_xyxy` plus `reset()` and `observe_missing()`. `update(mean, cov, z,
mask_score=None, object_score_logit=None)` -- the two extra arguments are optional, so the original
call `kf.update(mean, cov, z)` still works for every mode (`cv` ignores them). The box state stays
**xyah**.

## Guarantees checked by tests (`experiment/tests/test_motion_models.py`)

* `cv` is **bit-identical** to the original `KalmanFilter` (trajectory incl. an empty-mask observation,
  `multi_predict`, `gating_distance`, `compute_iou`), with or without the extra score arguments.
* The generic `MotionKalmanFilter(order=2)` reproduces the original maths (rtol 1e-10).
* `adaptive_cv` with confidence 1 and NIS below the threshold reduces to the original filter.
* `ca` with zero acceleration noise reduces to `cv` (acceleration stays exactly 0).

## Constant-acceleration model

State `[x, y, a, h, vx, vy, va, vh, ax, ay, aa, ah]`,

    F = [[I4, dt I4, dt^2/2 I4],      H = [I4, O4, O4]
         [O4,   I4,      dt I4],
         [O4,   O4,         I4]]

i.e. p' = p + v dt + a dt^2 / 2, v' = v + a dt, a' = a (random-walk acceleration via Q). dt = 1 frame
(`motion_dt`). It is still a **linear** state-transition model: it can follow a constant (or slowly
changing) acceleration, not arbitrary non-linear motion, and it extrapolates more aggressively than CV
when the motion stops or the measurements are noisy.

Noise (diagonal, same structure as the original; h = current height, clamped to >= 1):

| block | process std (Q) | initial std (P0) |
|---|---|---|
| x, y, h position | h/20 | 2 h/20 |
| x, y, h velocity | h/160 | 10 h/160 |
| x, y, h acceleration | **h/1280** (`motion_std_weight_acceleration`) | **10 x h/1280** (`motion_acc_init_scale`) |
| aspect a: position / velocity | 1e-2 / 1e-5 | 1e-2 / 1e-5 |
| aspect a: acceleration | **1.25e-6** (`motion_std_aspect_acceleration`) | 10 x 1.25e-6 |

Rationale for the defaults (not tuned on any test data):

* The original filter divides the position weight by 8 to get the velocity weight (1/20 -> 1/160). The
  acceleration weight continues the same progression (1/160 / 8 = 1/1280), so the CA model is the CV
  model plus one more derivative with the same relative scale.
* The aspect ratio is unit-less, so height scaling is not applied to it; its acceleration std continues
  the aspect progression of the original (1e-5 / 8 = 1.25e-6), which keeps the aspect ratio essentially
  constant-velocity, as in the original.
* The initial acceleration std uses the same 10x initial/process ratio as the original velocity.
* Setting both acceleration stds to 0 recovers CV exactly (tested), so the CA effect is controlled by one
  scale.

Safety: after prediction and update `a >= 1e-3` and `h >= 1` (a CA extrapolation can push them below 0);
non-finite or `a <= 0` / `h <= 0` measurements are rejected (state unchanged); a non-finite update result is
discarded; S is factorised with a jittered Cholesky fallback; covariances are symmetrised. For valid states
these guards are no-ops, which is why the equivalences above hold.

## Adaptive noise

Observation confidence of the **selected** mask (after mask selection; unselected candidates are never
used):

    c_t = clip(mask_affinity, 0, 1) * sigmoid(object_score_logit)

This is a heuristic reliability indicator, **not** a calibrated probability. Object-score logits of
SAMURAI are usually large (sigmoid ~ 1), so in practice c_t is dominated by the mask affinity (~0.8-0.95).

Measurement noise: `R_t = R_base(h) * (1 + lambda_r * (1 - c_t))` -- R is inflated whenever c_t < 1, not
only for bad masks (at c_t = 0.9, R x 1.4).

Process noise (causal: frame t's innovation scales the prediction of frame t + 1):

    S = H P_pred H^T + R_t,   NIS = innov^T S^-1 innov          (Cholesky solve, no explicit inverse)
    if c_t < confidence_threshold:  q_target = 1               (unreliable mask: never inflate Q)
    else: q_target = clip(1 + lambda_q * c_t * max(0, NIS / nis_threshold - 1), 1, q_scale_max)
    q_scale <- beta * q_scale + (1 - beta) * q_target
    Q_next = Q_base(h) * q_scale

Frames without a usable observation (affinity below `stable_ious_threshold`, empty mask, invalid box) call
`observe_missing()`, which relaxes q_scale towards 1. `initiate()` (first frame and every SAMURAI KF re-init)
and `reset()` set q_scale = 1. q_scale is stored on the filter object (SAMURAI tracks one object per model);
`multi_predict` applies the filter's current q_scale to every row.

NIS threshold 9.4877 is the chi-square 95% quantile for 4 degrees of freedom -- a theoretical reference only;
mask-derived boxes are not Gaussian.

| parameter (YAML key) | value | note |
|---|---:|---|
| `adaptive_lambda_r` | 4.0 | initial value from the task description |
| `adaptive_lambda_q` | 1.0 | " |
| `adaptive_q_scale_max` | 5.0 | " |
| `adaptive_q_ema_beta` | 0.8 | " |
| `adaptive_confidence_threshold` | 0.5 | " |
| `adaptive_nis_threshold` | 9.4877 | chi2(4) 95% |
| `motion_skip_invalid_obs` | null (auto) | true for adaptive modes, false for cv / ca |

These are untuned experiment values. No validation split was available, and none of them was tuned on the
LaSOT test set.

## What the synthetic scenarios show (CPU)

`python experiment/scripts/synthetic_motion_eval.py` (20 seeds, one-step prediction centre error in px of a
1024-px frame, target height 100 px, measurement noise 2 px; lower is better):

| scenario | cv | ca | adaptive_cv | adaptive_ca |
|---|---:|---:|---:|---:|
| S1 constant velocity (late frames) | 1.96 | 2.19 | 1.90 | 2.14 |
| S2 constant acceleration (late frames) | 2.47 | 2.20 | 2.48 | 2.14 |
| S3 velocity jump 10 px/frame (20 frames after) | 7.26 | 5.32 | 7.59 | 5.50 |
| S3 velocity jump 40 px/frame | 28.07 | 18.80 | 29.40 | 19.07 |
| S3 jump 40, confidence 1 | 28.07 | 18.80 | 28.18 | 18.31 |
| S4 low-confidence outliers (frame after outlier) | 81.86 | 91.59 | 38.74 | 45.94 |
| S5 occlusion 15 frames: first frame after | 4.93 | 10.80 | 4.75 | 10.43 |
| S5 occlusion: recovered | 1.98 | 2.21 | 1.92 | 2.15 |

Reading:

* CA is better under acceleration and after velocity changes, slightly worse for constant velocity, and
  clearly worse right after an occlusion (it extrapolates the estimated acceleration).
* Confidence-aware R roughly halves the effect of low-confidence outlier masks.
* Innovation-aware Q almost never activates with the original noise levels: NIS stays well below 9.49 even
  for a 10 px/frame velocity jump, and when it does activate (>= ~20 px/frame jumps) the EMA reacts after
  most of the change has been absorbed. With confidence < 1 the R inflation makes adaptive_cv slightly
  *slower* than cv. Synthetic evidence for "adaptive Q adapts faster" is therefore **not** found with the
  initial hyper-parameters.

Synthetic data does not replace tracking benchmarks; LaSOT results are in
`experiment/results/motion_ablation/<run_id>/report.md`.
