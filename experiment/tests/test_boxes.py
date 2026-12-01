import numpy as np
import pytest

from sambench.boxes import mask_to_xywh, prompt_box_from_gt, xywh_to_xyxy, xyxy_to_xywh


def test_xywh_xyxy_roundtrip_and_values():
    xywh = np.array([[10, 20, 30, 40], [0, 0, 5, 7]], dtype=float)
    xyxy = xywh_to_xyxy(xywh)
    assert xyxy.tolist() == [[10, 20, 40, 60], [0, 0, 5, 7]]
    assert np.allclose(xyxy_to_xywh(xyxy), xywh)


def test_single_box_shapes():
    assert xywh_to_xyxy([1, 2, 3, 4]).tolist() == [1, 2, 4, 6]
    assert xyxy_to_xywh([1, 2, 4, 6]).tolist() == [1, 2, 3, 4]


def test_xywh_and_xyxy_are_not_interchangeable():
    # the classic bug: feeding xywh where xyxy is expected changes the box
    gt = [100, 50, 40, 30]
    assert xywh_to_xyxy(gt).tolist() == [100, 50, 140, 80]
    assert xywh_to_xyxy(gt).tolist() != gt


def test_prompt_box_matches_official_load_lasot_gt():
    # official: (x, y, x + w, y + h) with integer cast
    assert prompt_box_from_gt([100, 50, 40, 30]) == (100, 50, 140, 80)
    assert prompt_box_from_gt(np.array([1.0, 2.0, 3.0, 4.0])) == (1, 2, 4, 6)


@pytest.mark.parametrize("bad", [[1, 2, 0, 5], [1, 2, 5, 0], [1, 2, -3, 5]])
def test_prompt_box_rejects_degenerate(bad):
    with pytest.raises(ValueError):
        prompt_box_from_gt(bad)


def test_mask_to_xywh_official_semantics():
    m = np.zeros((20, 30), bool)
    m[5:10, 7:15] = True            # rows 5..9, cols 7..14
    # official: [x_min, y_min, x_max - x_min, y_max - y_min] (no +1)
    assert mask_to_xywh(m) == [7, 5, 7, 4]


def test_mask_to_xywh_empty_and_single_pixel():
    assert mask_to_xywh(np.zeros((4, 4), bool)) == [0, 0, 0, 0]
    m = np.zeros((4, 4), bool)
    m[2, 3] = True
    assert mask_to_xywh(m) == [3, 2, 0, 0]


def test_mask_to_xywh_rejects_non_2d():
    with pytest.raises(ValueError):
        mask_to_xywh(np.zeros((1, 4, 4), bool))
