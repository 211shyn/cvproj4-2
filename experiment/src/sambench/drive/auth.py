"""Google Drive authentication (OAuth user flow preferred, service account supported).

Secrets never live in this repository.  Defaults (all outside the repo / overridable):

* OAuth client secret JSON : ``--client-secret`` or ``$GDRIVE_CLIENT_SECRET``
* OAuth token cache        : ``--token-file``    or ``$GDRIVE_TOKEN_FILE`` (default
  ``~/.config/sambench/drive_token.json``, created with mode 0600)
* Service-account key      : ``--service-account`` or ``$GOOGLE_APPLICATION_CREDENTIALS``

Remote (headless) Ubuntu: run the OAuth flow with a fixed port and forward it from your
laptop, then open the printed URL in the laptop's browser::

    ssh -L 8765:localhost:8765 <user>@<server>
    python upload_results.py ... --auth-port 8765

Scope: ``https://www.googleapis.com/auth/drive``.  The narrower ``drive.file`` scope cannot
write into a folder that this app did not create, so it is not sufficient for uploading into an
existing shared folder.  The code only ever creates/updates objects *inside* the target folder
and implements no delete operation.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

SCOPES = ["https://www.googleapis.com/auth/drive"]
DEFAULT_TOKEN = Path.home() / ".config" / "sambench" / "drive_token.json"
DEFAULT_PORT = 8765          # fixed so that `ssh -L 8765:localhost:8765` works; port 0 would be random

SETUP_HELP = """\
Google Drive credentials are not configured, so NOTHING was uploaded.

Option A - OAuth (your own Google account):
  1. https://console.cloud.google.com/ -> create/select a project -> enable "Google Drive API".
  2. APIs & Services -> OAuth consent screen (External, add yourself as test user).
  3. Credentials -> Create credentials -> OAuth client ID -> "Desktop app" -> download JSON.
  4. Save it OUTSIDE the repo, e.g. ~/.config/sambench/client_secret.json, then run with
       --client-secret ~/.config/sambench/client_secret.json   (or export GDRIVE_CLIENT_SECRET=...)
     On a remote machine add --auth-port 8765 and run:  ssh -L 8765:localhost:8765 <user>@<server>
     then open the URL printed by the command in your laptop's browser.
  5. Your account needs Editor access to the target folder.

Option B - service account:
  1. Create a service account + JSON key in the same Cloud project (Drive API enabled).
  2. Share the target Drive folder with the service account's e-mail address as *Editor*.
  3. Pass --service-account /path/key.json (or export GOOGLE_APPLICATION_CREDENTIALS=...).

A folder URL alone grants no upload permission; the account used must have been given access.
"""


class AuthError(RuntimeError):
    pass


def ensure_not_committable(path: str | Path, what: str = "credential file") -> None:
    """Refuse to read/write secrets that Git could pick up.

    Outside any Git work tree -> fine.  Inside one -> the path must be ignored by Git and must
    not already be tracked; otherwise raise ``AuthError`` (nothing is written).
    """
    path = Path(path).expanduser().resolve()
    probe = path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        top = subprocess.run(["git", "-C", str(probe), "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True, timeout=15)
    except Exception:
        return                                              # git unavailable -> cannot be committed by it
    if top.returncode != 0:
        return                                              # not inside a work tree
    tracked = subprocess.run(["git", "-C", top.stdout.strip(), "ls-files", "--error-unmatch", str(path)],
                             capture_output=True, text=True).returncode == 0
    ignored = subprocess.run(["git", "-C", top.stdout.strip(), "check-ignore", "-q", "--no-index", str(path)],
                             capture_output=True, text=True).returncode == 0
    if tracked or not ignored:
        raise AuthError(
            f"refusing to use {what} {path}: it is inside the Git work tree {top.stdout.strip()} and is "
            f"{'tracked' if tracked else 'not ignored by .gitignore'}. Keep secrets outside the repository, "
            f"e.g. ~/.config/sambench/ (chmod 700 directory, chmod 600 files).")


def _is_service_account(path: str) -> bool:
    try:
        return json.loads(Path(path).read_text()).get("type") == "service_account"
    except Exception:
        return False


def get_credentials(client_secret: str | None = None, token_file: str | None = None,
                    service_account: str | None = None, auth_port: int = 0, open_browser: bool = False):
    from google.oauth2 import service_account as sa
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request

    sa_path = service_account or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if sa_path and Path(sa_path).is_file() and _is_service_account(sa_path):
        ensure_not_committable(sa_path, "service-account key")
        return sa.Credentials.from_service_account_file(sa_path, scopes=SCOPES)

    token_path = Path(token_file or os.environ.get("GDRIVE_TOKEN_FILE") or DEFAULT_TOKEN).expanduser()
    ensure_not_committable(token_path, "OAuth token file")
    creds = None
    if token_path.is_file():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
    if creds and creds.valid:
        return creds
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            _save_token(token_path, creds)
            return creds
        except Exception as e:  # revoked / expired refresh token -> fall through to a new flow
            print(f"[drive] token refresh failed ({type(e).__name__}); re-authentication needed")

    secret = client_secret or os.environ.get("GDRIVE_CLIENT_SECRET")
    if not secret or not Path(secret).expanduser().is_file():
        raise AuthError(SETUP_HELP)
    ensure_not_committable(secret, "OAuth client secret")
    from google_auth_oauthlib.flow import InstalledAppFlow
    flow = InstalledAppFlow.from_client_secrets_file(str(Path(secret).expanduser()), SCOPES)
    creds = flow.run_local_server(host="localhost", port=auth_port or DEFAULT_PORT, open_browser=open_browser,
                                  authorization_prompt_message="Open this URL in a browser and approve access:\n{url}\n")
    _save_token(token_path, creds)
    return creds


def _save_token(path: Path, creds) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(creds.to_json())
    os.replace(tmp, path)


def build_service(creds):
    from googleapiclient.discovery import build
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def account_hint(service) -> str:
    """Masked identity of the authenticated account (e.g. ``a***@gmail.com``) for confirmation."""
    try:
        u = service.about().get(fields="user(emailAddress)").execute().get("user", {})
        mail = u.get("emailAddress") or ""
        if "@" in mail:
            name, dom = mail.split("@", 1)
            return f"{name[:1]}***@{dom}"
    except Exception as e:  # noqa: BLE001
        return f"(could not read account: {type(e).__name__})"
    return "(unknown)"
