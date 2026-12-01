"""High-level "upload this run directory" used by both CLIs."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from ..repro import file_sha256, write_json
from .auth import SETUP_HELP, AuthError, build_service, get_credentials
from .uploader import DEFAULT_EXCLUDE, DriveError, DriveUploader, UploadReport

REMOTE_PARENT = "SAM2_vs_SAMURAI"


def write_run_manifest(run_root: Path) -> Path:
    """``manifest.json``: run identity + the file inventory with sha256 (excludes itself/state)."""
    run_root = Path(run_root)
    info = {}
    for p in sorted((run_root / "configs").glob("run_info*.json")):
        info = json.loads(p.read_text())          # latest wins
    files = []
    for p in sorted(run_root.rglob("*")):
        rel = p.relative_to(run_root).as_posix()
        if p.is_file() and rel not in ("manifest.json", ".upload_state.json") and not p.name.endswith(".tmp") \
                and not rel.endswith(".pt"):
            files.append({"path": rel, "size": p.stat().st_size, "sha256": file_sha256(p)})
    manifest = {"run_id": run_root.name, "generated": datetime.now().astimezone().isoformat(timespec="seconds"),
                "run_info": info, "n_files": len(files), "files": files}
    out = run_root / "manifest.json"
    write_json(out, manifest)
    return out


def upload_run(run_root: Path, drive_folder_id: str, *, client_secret=None, token_file=None,
               service_account=None, auth_port: int = 0, max_file_mb: float = 1024.0,
               extra_exclude=(), exclude=None, service=None, log=print) -> UploadReport:
    """Never raises: every failure ends up in the returned report (and local files are untouched)."""
    run_root = Path(run_root)
    rep = UploadReport(target_folder_id=drive_folder_id)
    try:
        write_run_manifest(run_root)
        if service is None:
            creds = get_credentials(client_secret, token_file, service_account, auth_port)
            service = build_service(creds)
        up = DriveUploader(service, drive_folder_id, log=log)
        rep = up.upload_tree(run_root, [REMOTE_PARENT, run_root.name],
                             exclude=tuple(exclude) if exclude is not None else tuple(DEFAULT_EXCLUDE) + tuple(extra_exclude),
                             max_file_mb=max_file_mb)
    except AuthError as e:
        rep.status, rep.message = "failed", str(e)
    except Exception as e:                                  # noqa: BLE001
        rep.status, rep.message = "failed", f"{type(e).__name__}: {e}"
    try:
        write_json(run_root / "logs" / f"upload_report_{datetime.now():%Y%m%d_%H%M%S}.json", rep.to_dict())
    except Exception:
        pass
    return rep
