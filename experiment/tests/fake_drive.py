"""In-memory stand-in for the Drive v3 ``files()`` API (just what the uploader calls).

Raises real ``googleapiclient.errors.HttpError`` objects so the uploader's retry/explain
logic is exercised exactly as with the live API.  This is a TEST double: results obtained with
it say nothing about real Drive access.
"""
import hashlib
import itertools
import re

import httplib2
from googleapiclient.errors import HttpError

FOLDER = "application/vnd.google-apps.folder"


def http_error(status, text="boom"):
    return HttpError(httplib2.Response({"status": status}), text.encode())


class _Req:
    def __init__(self, fn, chunked=False, plan=None):
        self.fn, self.chunked, self.plan = fn, chunked, plan

    def _maybe_fail(self):
        if self.plan:
            exc = self.plan.pop(0)
            if exc is not None:
                raise exc

    def execute(self):
        self._maybe_fail()
        return self.fn()

    def next_chunk(self):
        self._maybe_fail()
        return None, self.fn()


class FakeDrive:
    def __init__(self, root_id="ROOT", root_caps=True, accessible=True):
        self.items = {}
        self.content = {}
        self.ids = itertools.count(1)
        self.calls = []
        self.fail_plan = {}            # name -> list of exceptions (None = succeed) for upload attempts
        self.corrupt_names = set()     # store wrong md5 for these names
        self.deleted = []
        self.accessible = accessible
        self.items[root_id] = {"id": root_id, "name": "target", "mimeType": FOLDER, "parents": [],
                               "trashed": False, "capabilities": {"canAddChildren": root_caps}}

    def files(self):
        return self

    # --- API surface -------------------------------------------------------------------
    def get(self, fileId, fields=None, supportsAllDrives=None):
        self.calls.append(("get", fileId))

        def fn():
            if not self.accessible or fileId not in self.items:
                raise http_error(404, "File not found")
            return dict(self.items[fileId])
        return _Req(fn)

    def list(self, q, fields=None, pageSize=None, pageToken=None, **kw):
        self.calls.append(("list", q))

        def fn():
            m = re.match(r"'(.*?)' in parents and name = '(.*?)' and (?:mimeType = '(.*?)' and )?trashed = false"
                         r"(?: and mimeType != '(.*?)')?$", q)
            parent, name = m.group(1), m.group(2).replace("\\'", "'")
            want_folder, not_folder = m.group(3), m.group(4)
            out = []
            for it in self.items.values():
                if parent in it["parents"] and it["name"] == name and not it["trashed"]:
                    if want_folder and it["mimeType"] != FOLDER:
                        continue
                    if not_folder and it["mimeType"] == FOLDER:
                        continue
                    out.append(dict(it))
            return {"files": out}
        return _Req(fn)

    def _store(self, meta, media):
        data = media.getbytes(0, media.size()) if media is not None and media.size() else b""
        md5 = hashlib.md5(data).hexdigest()
        if meta["name"] in self.corrupt_names:
            md5 = "0" * 32
        meta.update({"md5Checksum": md5, "size": str(len(data)), "trashed": False})
        self.content[meta["id"]] = data
        self.items[meta["id"]] = meta
        return dict(meta)

    def create(self, body, media_body=None, fields=None, supportsAllDrives=None):
        self.calls.append(("create", body["name"]))
        plan = self.fail_plan.get(body["name"])

        def fn():
            meta = {"id": f"id{next(self.ids)}", "name": body["name"], "parents": list(body["parents"]),
                    "mimeType": body.get("mimeType", "application/octet-stream"), "trashed": False}
            if meta["mimeType"] == FOLDER:
                self.items[meta["id"]] = meta
                return dict(meta)
            return self._store(meta, media_body)
        return _Req(fn, chunked=media_body is not None and media_body.resumable(), plan=plan)

    def update(self, fileId, media_body=None, fields=None, supportsAllDrives=None):
        self.calls.append(("update", fileId))
        name = self.items[fileId]["name"]

        def fn():
            return self._store(self.items[fileId], media_body)
        return _Req(fn, chunked=True, plan=self.fail_plan.get(name))

    def get_media(self, fileId, supportsAllDrives=None):
        self.calls.append(("get_media", fileId))
        return _Req(lambda: self.content[fileId])

    def delete(self, *a, **k):          # the uploader must never call this
        self.deleted.append((a, k))
        raise AssertionError("delete must never be called")
