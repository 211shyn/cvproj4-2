"""Unit tests for the LaSOT metrics + cross-check against pytracking's reference code.

The reference cross-check imports ``calc_seq_err_robust`` & friends from a local
pytracking checkout (GPL-3.0; not copied into this repo).  Set ``PYTRACKING_REF`` to
the checkout root; the test is skipped when it is unavailable.
"""
import ast
import os
from pathlib import Path

import numpy as np
import pytest

from sambench.evaluation import metrics as M
from sambench.evaluation.occlusion import (absence_segments, reappearance_accuracy,
                                            reappearance_frames)


def _rand_seq(rng, n=120, vis_p=0.85):
    gt = np.stack([rng.uniform(0, 300, n), rng.uniform(0, 200, n),
                   rng.uniform(10, 80, n), rng.uniform(10, 80, n)], 1).round()
    pred = gt + rng.normal(0, 6, gt.shape)
    pred[:, 2:] = np.clip(pred[:, 2:], 0, None)
    pred[rng.random(n) < 0.05, 2:] = 0          # some empty predictions
    vis = rng.random(n) < vis_p
    vis[0] = True
    return pred, gt, vis


def test_perfect_prediction():
    gt = np.array([[10, 10, 20, 20]] * 5, float)
    err = M.sequence_errors(gt.copy(), gt, np.ones(5, bool))
    c = M.sequence_curves(err)
    assert np.all(err.iou == 1.0)
    assert M.sequence_auc(c) == pytest.approx(100.0 * 20 / 21)  # IoU=1 is not > threshold 1.0
    agg = M.aggregate([c])
    assert agg["precision"] == pytest.approx(100.0)
    assert agg["norm_precision"] == pytest.approx(100.0)


def test_first_frame_is_replaced_by_gt():
    gt = np.array([[10, 10, 20, 20]] * 3, float)
    pred = np.array([[0, 0, 5, 5], [10, 10, 20, 20], [10, 10, 20, 20]], float)
    err = M.sequence_errors(pred, gt)
    assert err.iou[0] == 1.0


def test_absent_frames_are_misses_and_stay_in_denominator():
    gt = np.array([[10, 10, 20, 20]] * 4, float)
    vis = np.array([True, True, False, False])
    c = M.sequence_curves(M.sequence_errors(gt.copy(), gt, vis))
    assert c.success[0] == pytest.approx(0.5)       # 2 of 4 frames count at threshold 0
    assert c.precision[20] == pytest.approx(0.5)
    c2 = M.sequence_curves(M.sequence_errors(gt.copy(), gt, vis), exclude_invalid_frames=True)
    assert c2.success[0] == pytest.approx(1.0)


def test_zero_size_prediction_inherits_previous():
    gt = np.array([[10, 10, 20, 20]] * 3, float)
    pred = np.array([[10, 10, 20, 20], [11, 10, 20, 20], [0, 0, 0, 0]], float)
    err = M.sequence_errors(pred, gt)
    assert np.allclose(err.pred[2], [11, 10, 20, 20])


def test_length_mismatch_handling():
    gt = np.array([[10, 10, 20, 20]] * 3, float)
    with pytest.raises(M.EvaluationError):
        M.sequence_errors(gt[:2], gt)
    longer = np.vstack([gt, gt[:1]])
    assert M.sequence_errors(longer, gt).iou.shape[0] == 3


def test_invalid_prediction_rejected():
    gt = np.array([[10, 10, 20, 20]] * 2, float)
    with pytest.raises(M.EvaluationError):
        M.sequence_errors(np.array([[1, 1, 5, 5], [np.nan, 1, 5, 5]]), gt)
    with pytest.raises(M.EvaluationError):
        M.sequence_errors(np.array([[1, 1, 5, 5], [1, 1, -5, 5]]), gt)


def test_invalid_gt_rows_are_misses():
    gt = np.array([[10, 10, 20, 20], [0, 0, 0, 0], [10, 10, 20, 20]], float)
    err = M.sequence_errors(gt.copy(), gt, np.ones(3, bool))
    assert err.valid.tolist() == [True, False, True]
    assert err.iou[1] == -1.0


def test_aggregate_requires_sequences():
    with pytest.raises(M.EvaluationError):
        M.aggregate([])


# ----------------------------------------------------------------------- reference
def _load_reference():
    root = os.environ.get("PYTRACKING_REF")
    if not root:
        return None
    path = Path(root) / "pytracking" / "analysis" / "extract_results.py"
    if not path.is_file():
        return None
    torch = pytest.importorskip("torch")
    tree = ast.parse(path.read_text())
    wanted = {"calc_err_center", "calc_iou_overlap", "calc_seq_err_robust"}
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    ns = {"torch": torch, "np": np}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)
    return ns


@pytest.mark.skipif(not os.environ.get("PYTRACKING_REF"), reason="set PYTRACKING_REF to run")
@pytest.mark.parametrize("seed", range(8))
def test_matches_pytracking_reference(seed):
    ref = _load_reference()
    if ref is None:
        pytest.skip("reference checkout not found")
    import torch
    rng = np.random.default_rng(seed)
    pred, gt, vis = _rand_seq(rng)
    r_iou, r_c, r_n, r_valid = ref["calc_seq_err_robust"](
        torch.tensor(pred), torch.tensor(gt), "lasot", torch.tensor(vis, dtype=torch.uint8))
    mine = M.sequence_errors(pred, gt, vis)
    assert np.allclose(mine.iou, r_iou.numpy(), atol=1e-9)
    assert np.allclose(mine.center, r_c.numpy(), atol=1e-9, equal_nan=True)
    assert np.allclose(mine.norm_center, r_n.numpy(), atol=1e-9, equal_nan=True)
    assert mine.valid.tolist() == r_valid.numpy().tolist()

    # curve construction (replicates the loops in extract_results)
    thr_o = torch.arange(0.0, 1.0 + 0.05, 0.05, dtype=torch.float64)
    thr_c = torch.arange(0, 51, dtype=torch.float64)
    thr_n = torch.arange(0, 51, dtype=torch.float64) / 100.0
    n = gt.shape[0]
    r_succ = ((r_iou.view(-1, 1) > thr_o.view(1, -1)).sum(0).float() / n).numpy()
    r_prec = ((r_c.view(-1, 1) <= thr_c.view(1, -1)).sum(0).float() / n).numpy()
    r_nprec = ((r_n.view(-1, 1) <= thr_n.view(1, -1)).sum(0).float() / n).numpy()
    c = M.sequence_curves(mine)
    assert np.allclose(c.success, r_succ, atol=1e-6)
    assert np.allclose(c.precision, r_prec, atol=1e-6)
    assert np.allclose(c.norm_precision, r_nprec, atol=1e-6)


# ----------------------------------------------------------------------- occlusion
def test_absence_segments_and_reappearance():
    vis = np.array([1, 1, 0, 0, 1, 1, 0, 1, 0, 0], bool)
    assert absence_segments(vis) == [(2, 4), (6, 7), (8, 10)]
    assert reappearance_frames(vis) == [4, 7]       # last absence never ends -> no event


def test_reappearance_accuracy_windows():
    vis = np.array([1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1], bool)
    iou = np.array([1, -1, -1, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    out = reappearance_accuracy(iou, vis, windows=(3, 6))
    assert out["n_events"] == 1
    assert out["w3"]["success_50"] == pytest.approx(1.0)
    assert out["w6"]["success_50"] == pytest.approx(0.5)


def test_reappearance_window_stops_at_next_absence():
    vis = np.array([1, 0, 1, 1, 0, 1, 1, 1], bool)
    iou = np.array([1, -1, 0.9, 0.9, -1, 0.0, 0.0, 0.0])
    out = reappearance_accuracy(iou, vis, windows=(10,))
    # events at frames 2 and 5; window of first event ends at frame 4
    assert out["n_events"] == 2
    assert out["w10"]["n_frames"] == 2 + 3
