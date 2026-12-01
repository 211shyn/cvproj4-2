"""Verified, resumable, de-duplicating upload of a results directory to Google Drive.

Guarantees
----------
* Only creates/updates objects **inside** ``root_folder_id``; no delete/trash call exists.
* An upload counts as successful only after the file is re-read from the Drive API and its
  ``md5Checksum`` (and size) equal the local file's and its parent is the expected folder.
* Files already uploaded with an identical md5 (local manifest + live re-check) are skipped.
* Transient failures (HTTP 429/5xx, rate limits, network errors) are retried with backoff;
  permanent failures are collected in the report -- they never raise away the local results.
* Local files are never modified or removed.
"""
from __future__ import annotations

import fnmatch
import json
import os
import random
import socket
import ssl
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..repro import file_md5, file_sha256, write_json

FOLDER_MIME = "application/vnd.google-apps.folder"
DEFAULT_EXCLUDE = ("*.pt", "*.pth", "*.ckpt", "*.safetensors", "*.tmp", "*.pyc", "__pycache__/*",
                   ".upload_state.json", "*.npy")
FIELDS = "id,name,size,md5Checksum,parents,trashed,mimeType,webViewLink"
RETRY_STATUS = {429, 500, 502, 503, 504}


class DriveError(RuntimeError):
    pass


def folder_url(folder_id: str) -> str:
    return f"https://drive.google.com/drive/folders/{folder_id}"


def _q(s: str) -> str:
    return s.replace("\\", "\\\\").replace("'", "\\'")


@dataclass
class UploadReport:
    status: str = "not_attempted"        # success | partial | failed | not_attempted
    target_folder_id: str = ""
    run_folder_id: str | None = None
    run_folder_url: str | None = None
    uploaded: list[dict] = field(default_factory=list)       # {path, id, size}
    skipped_unchanged: list[str] = field(default_factory=list)
    skipped_excluded: list[dict] = field(default_factory=list)
    failed: list[dict] = field(default_factory=list)         # {path, reason}
    message: str = ""

    @property
    def needs_reupload(self) -> list[str]:
        return [f["path"] for f in self.failed]

    def render(self) -> str:
        n_ok = len(self.uploaded) + len(self.skipped_unchanged)
        lines = [f"Drive upload status : {self.status.upper()}",
                 f"Target folder       : {folder_url(self.target_folder_id) if self.target_folder_id else 'N/A'}",
                 f"Result folder       : {self.run_folder_url or 'N/A (not created)'}",
                 f"Verified on Drive   : {n_ok} files ({len(self.uploaded)} newly uploaded, "
                 f"{len(self.skipped_unchanged)} already present & md5-verified)",
                 f"Failed              : {len(self.failed)}",
                 f"Excluded by filter  : {len(self.skipped_excluded)}"]
        if self.message:
            lines.append(f"Note                : {self.message}")
        for f in self.failed:
            lines.append(f"  FAILED {f['path']}: {f['reason']}")
        if self.needs_reupload:
            lines.append("Re-upload needed    : " + ", ".join(self.needs_reupload[:20])
                         + (" ..." if len(self.needs_reupload) > 20 else ""))
        for u in self.uploaded[:50]:
            lines.append(f"  uploaded {u['path']}  ({u['size']} B)  id={u['id']}")
        if len(self.uploaded) > 50:
            lines.append(f"  ... and {len(self.uploaded) - 50} more (see upload report JSON)")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["needs_reupload"] = self.needs_reupload
        return d


class DriveUploader:
    def __init__(self, service, root_folder_id: str, *, retries: int = 5, chunk_mb: int = 16,
                 log=print, sleep=time.sleep):
        self.svc = service
        self.root = root_folder_id
        self.retries = retries
        self.chunk = chunk_mb * 1024 * 1024
        self.log = log
        self.sleep = sleep
        self._folder_cache: dict[tuple, str] = {}

    # ------------------------------------------------------------ retry plumbing
    def _retryable(self, e: Exception) -> bool:
        try:
            from googleapiclient.errors import HttpError
        except Exception:                                    # pragma: no cover
            HttpError = ()
        if HttpError and isinstance(e, HttpError):
            status = getattr(getattr(e, "resp", None), "status", None)
            if status in RETRY_STATUS:
                return True
            if status == 403 and any(k in str(e) for k in ("rateLimitExceeded", "userRateLimitExceeded")):
                return True
            return False
        if isinstance(e, (FileNotFoundError, PermissionError, IsADirectoryError)):
            return False                                     # local problems are not transient
        return isinstance(e, (ConnectionError, TimeoutError, socket.timeout, ssl.SSLError, OSError)) \
            or type(e).__name__ in {"HttpLib2Error", "ServerNotFoundError", "RetryableError"}

    def _call(self, fn, what: str):
        last = None
        for attempt in range(self.retries + 1):
            try:
                return fn()
            except Exception as e:                           # noqa: BLE001
                last = e
                if not self._retryable(e) or attempt == self.retries:
                    break
                delay = min(60.0, 2.0 ** attempt) * (0.5 + random.random() / 2)
                self.log(f"[drive] {what}: transient error ({type(e).__name__}); retry {attempt + 1}/{self.retries} in {delay:.1f}s")
                self.sleep(delay)
        raise DriveError(f"{what}: {self._explain(last)}") from last

    @staticmethod
    def _explain(e: Exception) -> str:
        status = getattr(getattr(e, "resp", None), "status", None)
        if status == 404:
            return ("HTTP 404 - folder/file not found OR not visible to the authenticated account "
                    "(share the folder with this account as Editor)")
        if status == 403:
            return f"HTTP 403 - permission denied / quota ({str(e)[:160]})"
        if status == 401:
            return "HTTP 401 - credentials invalid or expired; re-authenticate"
        return f"{type(e).__name__}: {str(e)[:200]}"

    # ------------------------------------------------------------ Drive primitives
    def verify_root(self) -> dict:
        meta = self._call(lambda: self.svc.files().get(
            fileId=self.root, fields="id,name,mimeType,trashed,capabilities(canAddChildren)",
            supportsAllDrives=True).execute(), "open target folder")
        if meta.get("mimeType") != FOLDER_MIME:
            raise DriveError(f"{self.root} is not a folder (mimeType={meta.get('mimeType')})")
        if meta.get("trashed"):
            raise DriveError("target folder is in the trash")
        caps = meta.get("capabilities") or {}
        if caps.get("canAddChildren") is False:
            raise DriveError("the authenticated account cannot add files to the target folder "
                             "(needs Editor access)")
        return meta

    def _list(self, q: str) -> list[dict]:
        out, token = [], None
        while True:
            resp = self._call(lambda: self.svc.files().list(
                q=q, fields=f"nextPageToken,files({FIELDS})", pageSize=200, pageToken=token,
                supportsAllDrives=True, includeItemsFromAllDrives=True, spaces="drive").execute(), "list")
            out.extend(resp.get("files", []))
            token = resp.get("nextPageToken")
            if not token:
                return out

    def ensure_folder(self, name: str, parent: str) -> str:
        key = (parent, name)
        if key in self._folder_cache:
            return self._folder_cache[key]
        found = self._list(f"'{_q(parent)}' in parents and name = '{_q(name)}' and "
                           f"mimeType = '{FOLDER_MIME}' and trashed = false")
        if found:
            fid = found[0]["id"]
        else:
            body = {"name": name, "mimeType": FOLDER_MIME, "parents": [parent]}
            fid = self._call(lambda: self.svc.files().create(
                body=body, fields="id", supportsAllDrives=True).execute(), f"create folder {name}")["id"]
        self._folder_cache[key] = fid
        return fid

    def ensure_path(self, parts: list[str], base: str | None = None) -> str:
        cur = base or self.root
        for p in parts:
            cur = self.ensure_folder(p, cur)
        return cur

    def _get(self, file_id: str) -> dict | None:
        try:
            return self._call(lambda: self.svc.files().get(
                fileId=file_id, fields=FIELDS, supportsAllDrives=True).execute(), "get file")
        except DriveError as e:
            if "404" in str(e):
                return None
            raise

    def _find_child(self, name: str, parent: str) -> dict | None:
        found = self._list(f"'{_q(parent)}' in parents and name = '{_q(name)}' and trashed = false "
                           f"and mimeType != '{FOLDER_MIME}'")
        return found[0] if found else None

    def _send(self, request_factory, what: str) -> dict:
        """Run a (resumable) upload request to completion, retrying individual chunks."""
        def start():
            return request_factory()
        req = self._call(start, f"start {what}")
        if not hasattr(req, "next_chunk"):
            return self._call(req.execute, what)
        response = None
        while response is None:
            _, response = self._call(req.next_chunk, what)
        return response

    @staticmethod
    def _matches(remote: dict | None, local_md5: str, size: int, parent: str | None) -> bool:
        if not remote or remote.get("trashed"):
            return False
        if parent is not None and parent not in (remote.get("parents") or []):
            return False
        if remote.get("md5Checksum"):
            return remote["md5Checksum"] == local_md5
        return int(remote.get("size", -1)) == size and size == 0

    def upload_file(self, local: Path, parent: str, name: str, known: dict | None) -> tuple[dict, bool]:
        """Returns (verified remote metadata, was_skipped_as_unchanged)."""
        from googleapiclient.http import MediaFileUpload

        size = local.stat().st_size
        md5 = file_md5(local)
        # 1) already uploaded and still intact?
        if known and known.get("md5") == md5:
            remote = self._get(known["drive_id"])
            if self._matches(remote, md5, size, parent):
                return remote, True
        # 2) exists by name in this folder (e.g. a previous run died before saving state)?
        remote = self._find_child(name, parent)
        if remote and self._matches(remote, md5, size, parent):
            return remote, True

        media = MediaFileUpload(str(local), resumable=size > 0, chunksize=self.chunk)
        if remote:        # same name, different content -> update OUR previously uploaded file
            meta = self._send(lambda: self.svc.files().update(
                fileId=remote["id"], media_body=media, fields=FIELDS, supportsAllDrives=True), f"update {name}")
        else:
            body = {"name": name, "parents": [parent]}
            meta = self._send(lambda: self.svc.files().create(
                body=body, media_body=media, fields=FIELDS, supportsAllDrives=True), f"upload {name}")
        # 3) verify by re-reading from the API -- the only thing that counts as success
        check = self._get(meta["id"])
        if not self._matches(check, md5, size, parent):
            raise DriveError(f"verification failed for {name}: remote md5/size/parent do not match local")
        return check, False

    # ------------------------------------------------------------ tree upload
    @staticmethod
    def collect(local_root: Path, exclude=DEFAULT_EXCLUDE, max_file_mb: float = 1024.0):
        files, excluded = [], []
        for p in sorted(local_root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(local_root).as_posix()
            if any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(p.name, pat) for pat in exclude):
                excluded.append({"path": rel, "reason": "excluded by pattern"})
            elif p.stat().st_size > max_file_mb * 2**20:
                excluded.append({"path": rel, "reason": f"larger than {max_file_mb:g} MB"})
            else:
                files.append(p)
        return files, excluded

    def upload_tree(self, local_root: Path, remote_base: list[str], *, exclude=DEFAULT_EXCLUDE,
                    max_file_mb: float = 1024.0, state_file: Path | None = None) -> UploadReport:
        local_root = Path(local_root)
        rep = UploadReport(target_folder_id=self.root)
        state_file = state_file or (local_root / ".upload_state.json")
        state = {}
        if state_file.is_file():
            try:
                state = json.loads(state_file.read_text())
            except Exception:
                state = {}
        if state.get("target_folder_id") not in (None, self.root):
            state = {}                    # different destination -> do not trust old ids
        entries: dict = state.get("files", {})

        try:
            self.verify_root()
            run_id = self.ensure_path(remote_base)
        except DriveError as e:
            rep.status, rep.message = "failed", str(e)
            return rep
        rep.run_folder_id, rep.run_folder_url = run_id, folder_url(run_id)

        files, rep.skipped_excluded = self.collect(local_root, exclude, max_file_mb)
        total = len(files)
        for k, p in enumerate(files, 1):
            rel = p.relative_to(local_root).as_posix()
            try:
                parent = self.ensure_path(rel.split("/")[:-1], base=run_id)
                meta, skipped = self.upload_file(p, parent, p.name, entries.get(rel))
                entries[rel] = {"md5": file_md5(p), "sha256": file_sha256(p), "size": p.stat().st_size,
                                "drive_id": meta["id"], "parent_id": parent,
                                "verified": datetime.now().astimezone().isoformat(timespec="seconds")}
                (rep.skipped_unchanged if skipped else rep.uploaded).append(
                    rel if skipped else {"path": rel, "id": meta["id"], "size": p.stat().st_size})
                self.log(f"[drive] [{k}/{total}] {'= ' if skipped else '^ '}{rel}")
            except Exception as e:                           # noqa: BLE001 - reported, never fatal
                rep.failed.append({"path": rel, "reason": str(e)})
                entries.pop(rel, None)
                self.log(f"[drive] [{k}/{total}] FAILED {rel}: {e}")
            finally:                                         # persist progress after every file
                write_json(state_file, {"target_folder_id": self.root, "run_folder_id": run_id,
                                        "remote_base": remote_base, "files": entries})
        rep.status = "success" if not rep.failed else ("partial" if (rep.uploaded or rep.skipped_unchanged) else "failed")
        return rep
