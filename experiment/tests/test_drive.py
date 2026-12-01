"""Uploader behaviour against an in-memory fake Drive (no network, no credentials)."""
import json
from pathlib import Path

import pytest

pytest.importorskip("googleapiclient")
from fake_drive import FakeDrive, http_error  # noqa: E402

from sambench.drive.uploader import DriveUploader, folder_url  # noqa: E402
from sambench.repro import file_md5  # noqa: E402


def make_results(root: Path):
    (root / "metrics").mkdir(parents=True)
    (root / "predictions" / "sam2_tiny").mkdir(parents=True)
    (root / "metrics" / "summary.json").write_text('{"auc": 1}')
    (root / "predictions" / "sam2_tiny" / "a-1.csv").write_text("frame_id,x,y,width,height\n0,1,2,3,4\n")
    (root / "empty.txt").write_text("")
    (root / "model.pt").write_bytes(b"0" * 100)                   # must be excluded
    return root


def uploader(fake, **kw):
    logs = []
    up = DriveUploader(fake, "ROOT", sleep=lambda s: None, log=logs.append, **kw)
    return up, logs


def test_full_upload_is_verified_and_layout_mirrors_local(tmp_path):
    res = make_results(tmp_path / "exp_1")
    fake = FakeDrive()
    up, _ = uploader(fake)
    rep = up.upload_tree(res, ["SAM2_vs_SAMURAI", "exp_1"])
    assert rep.status == "success" and not rep.failed
    assert {u["path"] for u in rep.uploaded} == {"metrics/summary.json", "predictions/sam2_tiny/a-1.csv", "empty.txt"}
    assert [e["path"] for e in rep.skipped_excluded] == ["model.pt"]
    # the folder URL is built from the id that Drive actually returned
    assert rep.run_folder_url == folder_url(rep.run_folder_id)
    run = fake.items[rep.run_folder_id]
    assert run["name"] == "exp_1" and fake.items[run["parents"][0]]["name"] == "SAM2_vs_SAMURAI"
    for u in rep.uploaded:
        meta = fake.items[u["id"]]
        local = res / u["path"]
        assert meta["md5Checksum"] == file_md5(local)
    assert not fake.deleted


def test_second_run_deduplicates(tmp_path):
    res = make_results(tmp_path / "exp_1")
    fake = FakeDrive()
    up, _ = uploader(fake)
    up.upload_tree(res, ["SAM2_vs_SAMURAI", "exp_1"])
    n_create = sum(1 for c in fake.calls if c[0] in ("create", "update"))
    rep = uploader(fake)[0].upload_tree(res, ["SAM2_vs_SAMURAI", "exp_1"])
    assert rep.status == "success" and not rep.uploaded and len(rep.skipped_unchanged) == 3
    assert sum(1 for c in fake.calls if c[0] in ("create", "update")) == n_create


def test_changed_file_is_updated_in_place(tmp_path):
    res = make_results(tmp_path / "exp_1")
    fake = FakeDrive()
    rep1 = uploader(fake)[0].upload_tree(res, ["B", "exp_1"])
    old_id = next(u["id"] for u in rep1.uploaded if u["path"] == "metrics/summary.json")
    (res / "metrics" / "summary.json").write_text('{"auc": 2}')
    rep2 = uploader(fake)[0].upload_tree(res, ["B", "exp_1"])
    assert [u["path"] for u in rep2.uploaded] == ["metrics/summary.json"]
    assert rep2.uploaded[0]["id"] == old_id                         # same Drive object, no duplicate
    assert fake.content[old_id] == b'{"auc": 2}'


def test_lost_state_file_adopts_existing_remote_file(tmp_path):
    res = make_results(tmp_path / "exp_1")
    fake = FakeDrive()
    uploader(fake)[0].upload_tree(res, ["B", "exp_1"])
    (res / ".upload_state.json").unlink()
    n = sum(1 for c in fake.calls if c[0] in ("create", "update"))
    rep = uploader(fake)[0].upload_tree(res, ["B", "exp_1"])
    assert not rep.uploaded and len(rep.skipped_unchanged) == 3
    assert sum(1 for c in fake.calls if c[0] in ("create", "update")) == n


def test_transient_errors_are_retried(tmp_path):
    res = make_results(tmp_path / "exp_1")
    fake = FakeDrive()
    fake.fail_plan["a-1.csv"] = [http_error(503), http_error(429), None]
    up, logs = uploader(fake)
    rep = up.upload_tree(res, ["B", "exp_1"])
    assert rep.status == "success"
    assert sum("transient" in line for line in logs) == 2


def test_permanent_error_is_reported_not_swallowed(tmp_path):
    res = make_results(tmp_path / "exp_1")
    fake = FakeDrive()
    fake.fail_plan["a-1.csv"] = [http_error(403, "insufficientFilePermissions")] * 10
    rep = uploader(fake)[0].upload_tree(res, ["B", "exp_1"])
    assert rep.status == "partial"
    assert rep.needs_reupload == ["predictions/sam2_tiny/a-1.csv"]
    assert "403" in rep.failed[0]["reason"]
    assert (res / "predictions" / "sam2_tiny" / "a-1.csv").exists()          # local copy intact
    assert {u["path"] for u in rep.uploaded} == {"metrics/summary.json", "empty.txt"}
    # failed file is not recorded as done: the next run retries it
    state = json.loads((res / ".upload_state.json").read_text())
    assert "predictions/sam2_tiny/a-1.csv" not in state["files"]


def test_unverifiable_upload_is_not_success(tmp_path):
    res = make_results(tmp_path / "exp_1")
    fake = FakeDrive()
    fake.corrupt_names.add("summary.json")                  # Drive "stores" the wrong bytes
    rep = uploader(fake)[0].upload_tree(res, ["B", "exp_1"])
    assert rep.status == "partial"
    assert any("verification failed" in f["reason"] for f in rep.failed)
    assert "metrics/summary.json" not in {u["path"] for u in rep.uploaded}


def test_inaccessible_target_folder_reports_guidance_and_creates_nothing(tmp_path):
    res = make_results(tmp_path / "exp_1")
    fake = FakeDrive(accessible=False)
    rep = uploader(fake)[0].upload_tree(res, ["B", "exp_1"])
    assert rep.status == "failed" and rep.run_folder_url is None
    assert "Editor" in rep.message
    assert not [c for c in fake.calls if c[0] in ("create", "update")]


def test_read_only_folder_is_rejected(tmp_path):
    res = make_results(tmp_path / "exp_1")
    fake = FakeDrive(root_caps=False)
    rep = uploader(fake)[0].upload_tree(res, ["B", "exp_1"])
    assert rep.status == "failed" and "Editor" in rep.message


def test_nothing_is_ever_deleted_and_uploader_has_no_delete_api():
    assert not [m for m in dir(DriveUploader) if "delete" in m.lower() or "trash" in m.lower()]


def test_quote_in_names_is_escaped(tmp_path):
    res = tmp_path / "exp_1"
    (res / "x").mkdir(parents=True)
    (res / "x" / "it's.txt").write_text("hi")
    fake = FakeDrive()
    rep = uploader(fake)[0].upload_tree(res, ["B", "exp_1"])
    assert rep.status == "success"


def test_report_text_contains_required_fields(tmp_path):
    res = make_results(tmp_path / "exp_1")
    rep = uploader(FakeDrive())[0].upload_tree(res, ["B", "exp_1"])
    txt = rep.render()
    for key in ("status", "Target folder", "Result folder", "Verified on Drive", "Failed", "uploaded "):
        assert key.lower() in txt.lower()
    assert "https://drive.google.com/drive/folders/" in txt
