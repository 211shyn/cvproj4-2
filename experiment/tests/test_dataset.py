import pytest

from sambench.dataset.lasot import DatasetError, category_of, load_sequence, read_split
from synth import make_sequence, make_split


def test_load_valid_sequence(tmp_path):
    make_sequence(tmp_path, "airplane-1", n=10, occlude={3, 4}, oov={7})
    make_split(tmp_path, ["airplane-1"])
    seq = load_sequence(tmp_path, "airplane-1")
    assert seq.num_frames == 10 and seq.category == "airplane"
    assert seq.frame_size == (96, 128)
    assert seq.target_visible.tolist() == [True, True, True, False, False, True, True, False, True, True]
    assert seq.gt.shape == (10, 4) and seq.issues == []
    assert seq.frame_path(0).name == "00000001.jpg"


def test_split_is_sorted_and_unique(tmp_path):
    make_split(tmp_path, ["bear-2", "airplane-1", "bear-1"])
    assert read_split(tmp_path) == ["airplane-1", "bear-1", "bear-2"]
    make_split(tmp_path, ["bear-2", "bear-2"])
    with pytest.raises(DatasetError):
        read_split(tmp_path)


def test_missing_split_file(tmp_path):
    with pytest.raises(DatasetError):
        read_split(tmp_path)


def test_missing_frame_is_error(tmp_path):
    make_sequence(tmp_path, "airplane-1", n=6, drop_frame=3)
    with pytest.raises(DatasetError, match="missing"):
        load_sequence(tmp_path, "airplane-1")


def test_gt_frame_count_mismatch_reported(tmp_path):
    # 6 frames on disk but only 5 GT rows: usable (extra trailing frame) yet must be flagged
    make_sequence(tmp_path, "airplane-1", n=6, gt_rows=[(10, 20, 30, 24)] * 5)
    seq = load_sequence(tmp_path, "airplane-1")
    assert seq.num_frames == 5
    assert any("6 frames on disk" in i for i in seq.issues)


def test_missing_flag_files_are_noted(tmp_path):
    make_sequence(tmp_path, "airplane-1", n=5, with_flags=False)
    seq = load_sequence(tmp_path, "airplane-1")
    assert seq.target_visible.all()
    assert any("full_occlusion" in i for i in seq.issues)


def test_flag_length_mismatch_noted(tmp_path):
    d = make_sequence(tmp_path, "airplane-1", n=5)
    (d / "out_of_view.txt").write_text("0,0,1")
    seq = load_sequence(tmp_path, "airplane-1")
    assert any("out_of_view.txt has 3" in i for i in seq.issues)


def test_first_frame_gt_must_be_positive(tmp_path):
    make_sequence(tmp_path, "airplane-1", n=4, gt_rows=[(10, 10, 0, 0)] * 4)
    with pytest.raises(DatasetError, match="non-positive"):
        load_sequence(tmp_path, "airplane-1")


def test_bad_gt_line(tmp_path):
    d = make_sequence(tmp_path, "airplane-1", n=3)
    (d / "groundtruth.txt").write_text("1,2,3\n")
    with pytest.raises(DatasetError, match="expected 4"):
        load_sequence(tmp_path, "airplane-1")


def test_missing_sequence(tmp_path):
    with pytest.raises(DatasetError):
        load_sequence(tmp_path, "airplane-9")


def test_category_of():
    assert category_of("airplane-12") == "airplane"
    assert category_of("rubik'scube-3") == "rubik'scube"
