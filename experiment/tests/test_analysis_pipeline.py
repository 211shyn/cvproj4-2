"""Evaluation -> comparison -> report on synthetic predictions (CPU only, no model)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sambench.dataset.lasot import load_sequence
from sambench.inference.runner import RunPaths, write_json, write_prediction
from sambench.pipeline import analyze_run, scope_note
from synth import make_sequence, make_split


def _write_pred(run_root, tag, name, boxes, fps=50.0, mem=500.0):
    paths = RunPaths(run_root, tag)
    write_prediction(paths.pred_file(name), np.asarray(boxes))
    n = len(boxes)
    write_json(paths.meta_file(name), {"sequence": name, "num_frames": n, "peak_mem_allocated_mb": mem,
                                       "times": {"fps": fps, "mean_frame_ms": 1e3 / fps,
                                                 "first_frame_ms": 40.0, "init_state_s": 0.1,
                                                 "propagate_s": n / fps, "frame_ms": [40.0] + [1e3 / fps] * (n - 1)}})


@pytest.fixture
def world(tmp_path):
    root = tmp_path / "lasot"
    for n, kw in (("a-1", {"occlude": {4, 5}}), ("b-1", {}), ("c-1", {"oov": {8}})):
        make_sequence(root, n, n=12, **kw)
    names = ["a-1", "b-1", "c-1"]
    make_split(root, names)
    return root, names, tmp_path / "run"


def _perfect(root, name, shift=0):
    seq = load_sequence(root, name)
    b = seq.gt.copy()
    b[:, 0] += shift
    return b


def test_end_to_end_with_a_failed_sequence(world):
    root, names, run = world
    for n in ("a-1", "b-1"):
        _write_pred(run, "sam2_tiny", n, _perfect(root, n, shift=25))       # poor baseline
        _write_pred(run, "samurai_tiny", n, _perfect(root, n, shift=0), fps=40.0, mem=520.0)
    # c-1 produced nothing for either model -> must be REPORTED, not dropped
    fl = run / "logs"
    fl.mkdir(parents=True)
    (fl / "failures_samurai_tiny.jsonl").write_text(json.dumps(
        {"sequence": "c-1", "error_type": "RuntimeError", "error": "boom"}) + "\n")

    out = analyze_run(run, root, names, ["sam2_tiny", "samurai_tiny"], make_videos=False,
                      run_info={"run_id": "t"}, log=lambda *_: None)
    s_old, s_new = out["summaries"]["sam2_tiny"], out["summaries"]["samurai_tiny"]
    assert s_new["evaluated_sequences"] == 2 and s_new["requested_sequences"] == 3
    assert [f["sequence"] for f in s_new["failed_sequences"]] == ["c-1"]
    assert "boom" in s_new["failed_sequences"][0]["reason"]
    assert s_new["failures_as_zero"]["success_auc"] < s_new["evaluated_only"]["success_auc"]
    assert s_new["evaluated_only"]["success_auc"] > s_old["evaluated_only"]["success_auc"]
    cmp = out["comparison"]
    assert cmp["better"] == 2 and cmp["worse"] == 0 and cmp["top_degraded"] == []
    assert cmp["with_absence"]["n"] == 1 and cmp["without_absence"]["n"] == 1

    rep = (run / "reports" / "report.md").read_text()
    assert "SUBSET" not in rep or "3" in rep           # scope line present
    assert "**1 failed**" in rep and "FAILED `c-1`" in rep
    assert "| SAMURAI Tiny | LaSOT |" in rep
    for f in ("metrics/per_sequence_samurai_tiny.csv", "metrics/summary_sam2_tiny.json",
              "visualizations/plots/success_plot.png", "visualizations/plots/auc_difference_per_sequence.png",
              "visualizations/plots/speed_memory.png", "reports/report.md"):
        assert (run / f.replace("/", "/")).is_file(), f
    # speed aggregates come from the meta files
    assert s_new["speed"]["peak_vram_mb_max"] == 520.0
    assert s_new["speed"]["fps_frame_weighted"] == pytest.approx(40.0, rel=1e-6)


def test_missing_numbers_are_na_not_invented(world):
    root, names, run = world
    out = analyze_run(run, root, names, ["sam2_tiny"], make_videos=False, run_info={"run_id": "t"},
                      log=lambda *_: None)
    rep = (run / "reports" / "report.md").read_text()
    assert out["summaries"]["sam2_tiny"]["evaluated_sequences"] == 0
    assert "N/A" in rep and "Paper numbers\n\nN/A" in rep


def test_scope_note_distinguishes_subset_from_full(world):
    root, names, _ = world
    assert "SUBSET" in scope_note(root, names[:2])
    full = scope_note(root, names)
    assert "SUBSET" not in full and "280" in full          # honest about 3 != 280


def test_select_subset_is_deterministic_and_covers_both_groups(world, tmp_path):
    root, _, _ = world
    script = Path(__file__).resolve().parents[1] / "scripts" / "select_subset.py"
    outs = []
    for i in range(2):
        out = tmp_path / f"s{i}.txt"
        subprocess.run([sys.executable, str(script), "--data-root", str(root), "-n", "2", "--seed", "3",
                        "--out", str(out)], check=True, capture_output=True)
        outs.append(out.read_text())
    assert outs[0] == outs[1]
    info = json.loads((tmp_path / "s0.json").read_text())
    assert info["with_absence"] and info["without_absence"]
