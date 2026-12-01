"""End-to-end Drive check: upload ONE tiny file and prove it is really there.

Proof = (1) the uploader's own md5/size/parent verification, then (2) an independent round trip:
the file is downloaded back from Drive and its sha256 must equal the local one.
The file is left in place (this code has no delete operation) under
``<target>/SAM2_vs_SAMURAI/_auth_check/`` -- delete it by hand in Drive if you like.
"""
from __future__ import annotations

import hashlib
import secrets
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .uploader import DriveUploader, folder_url


def run_smoke(service, folder_id: str, *, log=print) -> dict:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"sambench_drive_smoke_{stamp}.txt"
    nonce = secrets.token_hex(8)
    content = (f"sambench Google Drive upload check\nutc: {stamp}\nnonce: {nonce}\n"
               "safe to delete.\n").encode()
    out = {"ok": False, "file_name": name, "folder_url": None, "file_id": None,
           "sha256_local": hashlib.sha256(content).hexdigest(), "sha256_remote": None, "detail": ""}
    with tempfile.TemporaryDirectory(prefix="drive_smoke_") as td:
        (Path(td) / name).write_bytes(content)
        up = DriveUploader(service, folder_id, log=log)
        rep = up.upload_tree(Path(td), ["SAM2_vs_SAMURAI", "_auth_check"], state_file=Path(td) / ".state.json")
    out["report"] = rep.to_dict()
    out["folder_url"] = rep.run_folder_url
    if rep.status != "success" or len(rep.uploaded) != 1:
        out["detail"] = rep.message or "; ".join(f["reason"] for f in rep.failed) or f"status={rep.status}"
        return out
    out["file_id"] = rep.uploaded[0]["id"]
    try:
        remote = service.files().get_media(fileId=out["file_id"], supportsAllDrives=True).execute()
        out["sha256_remote"] = hashlib.sha256(remote).hexdigest()
    except Exception as e:  # noqa: BLE001
        out["detail"] = f"uploaded but could not download back: {type(e).__name__}: {e}"
        return out
    out["ok"] = out["sha256_remote"] == out["sha256_local"]
    out["detail"] = "round-trip sha256 matches" if out["ok"] else "round-trip sha256 MISMATCH"
    out["file_url"] = f"https://drive.google.com/file/d/{out['file_id']}/view"
    return out


def render(res: dict, folder_id: str) -> str:
    lines = [f"Drive smoke test : {'SUCCESS' if res['ok'] else 'FAILED'}",
             f"Target folder    : {folder_url(folder_id)}",
             f"Test folder      : {res.get('folder_url') or 'N/A'}",
             f"Test file        : {res['file_name']}  id={res.get('file_id')}",
             f"sha256 local     : {res['sha256_local']}",
             f"sha256 from Drive: {res.get('sha256_remote')}",
             f"Detail           : {res['detail']}"]
    if res.get("file_url"):
        lines.append(f"Open in browser  : {res['file_url']}")
    return "\n".join(lines)
