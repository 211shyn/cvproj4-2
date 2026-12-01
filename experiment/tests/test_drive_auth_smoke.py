"""Smoke-upload logic (fake Drive) and the "never commit secrets" guard (real git, tmp repos)."""
import subprocess

import pytest

pytest.importorskip("googleapiclient")
from fake_drive import FakeDrive  # noqa: E402

from sambench.drive.auth import AuthError, ensure_not_committable  # noqa: E402
from sambench.drive.smoke import render, run_smoke  # noqa: E402


def test_smoke_upload_round_trip_ok():
    fake = FakeDrive()
    res = run_smoke(fake, "ROOT", log=lambda *_: None)
    assert res["ok"] and res["sha256_local"] == res["sha256_remote"]
    assert res["file_name"].startswith("sambench_drive_smoke_")
    names = {v["name"] for v in fake.items.values()}
    assert {"SAM2_vs_SAMURAI", "_auth_check", res["file_name"]} <= names
    assert ("get_media", res["file_id"]) in fake.calls          # content really fetched back
    assert "SUCCESS" in render(res, "ROOT") and not fake.deleted


def test_smoke_fails_when_drive_returns_different_bytes():
    fake = FakeDrive()
    orig = fake.get_media

    def tampered(fileId, supportsAllDrives=None):
        req = orig(fileId)
        req.fn = lambda: b"something else"
        return req
    fake.get_media = tampered
    res = run_smoke(fake, "ROOT", log=lambda *_: None)
    assert not res["ok"] and "MISMATCH" in res["detail"]
    assert "FAILED" in render(res, "ROOT")


def test_smoke_reports_inaccessible_folder():
    res = run_smoke(FakeDrive(accessible=False), "ROOT", log=lambda *_: None)
    assert not res["ok"] and "Editor" in res["detail"]


def _git(cwd, *a):
    subprocess.run(["git", "-C", str(cwd), *a], check=True, capture_output=True)


def test_guard_allows_paths_outside_any_repo(tmp_path):
    ensure_not_committable(tmp_path / "cfg" / "token.json")        # tmp_path is not a git repo


def test_guard_blocks_unignored_file_inside_repo(tmp_path):
    _git(tmp_path, "init", "-q")
    with pytest.raises(AuthError, match="not ignored"):
        ensure_not_committable(tmp_path / "token.json")


def test_guard_allows_ignored_file_inside_repo(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("token*.json\n")
    ensure_not_committable(tmp_path / "token.json")


def test_guard_blocks_already_tracked_file(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "client_secret.json").write_text("{}")
    _git(tmp_path, "add", "-f", "client_secret.json")
    (tmp_path / ".gitignore").write_text("client_secret*.json\n")
    with pytest.raises(AuthError, match="tracked"):
        ensure_not_committable(tmp_path / "client_secret.json")


def test_repo_gitignore_covers_typical_secret_names():
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[2]
    for name in ("client_secret_123.apps.googleusercontent.com.json", "drive_token.json", "token.json",
                 "my_service_account_key.json", "experiment/credentials.json"):
        r = subprocess.run(["git", "-C", str(root), "check-ignore", "-q", "--no-index", name])
        assert r.returncode == 0, f"{name} is not git-ignored"
