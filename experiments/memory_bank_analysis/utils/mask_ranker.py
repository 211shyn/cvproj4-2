"""GT-free mask-candidate rankers (trained by ``scripts/train_mask_ranker.py``, used by
``MaskChoiceSelector(mode="ranker")``).

Input of every ranker: raw candidate features X[N, M, F] in ``mask_choice.FEATURE_NAMES`` order
(N frames, M=3 candidates).  ``score(X)`` returns [N, M]; the candidate with the highest score is
chosen.  ``expand`` adds within-frame relative features (gap to the frame's max / min, rank), so a
per-candidate model can compare a candidate with its siblings.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from utils.mask_choice import FEATURE_NAMES

RELATIVE = ["pred_iou", "kf_iou", "area", "iou_prev", "cover_prev", "box_iou_prev", "centroid_shift",
            "stability", "conf", "boundary_ratio", "iou_other_max", "log_area_ratio_prev",
            "emb_cos_prev", "emb_cos_ema", "ptr_cos_prev", "ptr_cos_ema", "fg_bg_cos", "feat_norm"]


def expand(X, names=FEATURE_NAMES):
    """[N,M,F] -> [N,M,F + 3*R]: for each RELATIVE feature present in ``names``: gap to the frame's
    max, gap to its min, rank (0 = largest)."""
    idx = {n: i for i, n in enumerate(names)}
    extra = []
    for n in [r for r in RELATIVE if r in idx]:
        v = X[:, :, idx[n]]
        extra += [v - v.max(1, keepdims=True), v - v.min(1, keepdims=True),
                  np.argsort(np.argsort(-v, axis=1, kind="stable"), axis=1).astype(np.float32)]
    return np.concatenate([X, np.stack(extra, 2)], 2).astype(np.float32)


def expanded_names(names=FEATURE_NAMES):
    return list(names) + [f"{n}_{s}" for n in RELATIVE if n in names for s in ("gapmax", "gapmin", "rank")]


def _hgb(cls, **kw):
    p = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=100,
             l2_regularization=1.0, random_state=0)
    p.update(kw)
    return cls(**p)


class PointwiseRanker:
    """Regress each candidate's GT IoU (``target="abs"``) or its deviation from the frame mean
    (``"rel"``); or classify 'is the best candidate' (``"best"``, frames with a real spread only)."""

    def __init__(self, target="abs", names=FEATURE_NAMES, **hgb):
        self.target, self.hgb, self.names = target, hgb, list(names)

    def fit(self, X, Y):
        Z = expand(X, getattr(self, "names", FEATURE_NAMES))
        N, M, Fd = Z.shape
        if self.target == "best":
            spread = (Y.max(1) - Y.min(1)) > 1e-6
            lab = (Y >= Y.max(1, keepdims=True) - 1e-9).astype(int)
            self.m = _hgb(HistGradientBoostingClassifier, **self.hgb).fit(Z[spread].reshape(-1, Fd), lab[spread].reshape(-1))
        else:
            y = Y - Y.mean(1, keepdims=True) if self.target == "rel" else Y
            self.m = _hgb(HistGradientBoostingRegressor, **self.hgb).fit(Z.reshape(-1, Fd), y.reshape(-1))
        return self

    def score(self, X):
        Z = expand(X, getattr(self, "names", FEATURE_NAMES))
        N, M, Fd = Z.shape
        f = self.m.predict_proba if self.target == "best" else self.m.predict
        s = f(Z.reshape(-1, Fd))
        s = s[:, 1] if s.ndim == 2 else s
        return s.reshape(N, M)


class PairwiseRanker:
    """P(candidate i has higher GT IoU than j) from [z_i, z_j, z_i - z_j]; pairs weighted by the
    GT IoU difference (cost-sensitive: mistakes on large differences cost more).  Score of i is
    the sum over j of P(i > j)."""

    def __init__(self, min_diff=0.01, names=FEATURE_NAMES, **hgb):
        self.min_diff, self.hgb, self.names = min_diff, hgb, list(names)

    @staticmethod
    def _pairs(Z):
        N, M, Fd = Z.shape
        I, J = np.array([(i, j) for i in range(M) for j in range(M) if i != j]).T
        P = np.concatenate([Z[:, I], Z[:, J], Z[:, I] - Z[:, J]], 2)   # [N, M(M-1), 3F]
        return P, I, J

    def fit(self, X, Y):
        Z = expand(X, getattr(self, "names", FEATURE_NAMES))
        P, I, J = self._pairs(Z)
        D = Y[:, I] - Y[:, J]
        keep = np.abs(D) > self.min_diff
        self.m = _hgb(HistGradientBoostingClassifier, **self.hgb).fit(
            P[keep], (D[keep] > 0).astype(int), sample_weight=np.abs(D[keep]))
        return self

    def score(self, X):
        Z = expand(X, getattr(self, "names", FEATURE_NAMES))
        P, I, J = self._pairs(Z)
        N, K, Fd = P.shape
        p = self.m.predict_proba(P.reshape(-1, Fd))[:, 1].reshape(N, K)
        S = np.zeros((N, Z.shape[1]), np.float32)
        for c in range(K):
            S[:, I[c]] += p[:, c]
        return S / (Z.shape[1] - 1)
