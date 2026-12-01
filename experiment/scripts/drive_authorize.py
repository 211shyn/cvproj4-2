#!/usr/bin/env python
"""One-time Google Drive OAuth authorisation (works on a headless server).

Method A -- authorise ON THE SERVER through an SSH tunnel (nothing to install on the laptop):
    laptop : ssh -L 8765:localhost:8765 <user>@<server>
    server : python scripts/drive_authorize.py --client-secret ~/.config/sambench/client_secret.json
             -> prints a long https://accounts.google.com/... URL; open it in the LAPTOP browser.
             After you approve, the browser is redirected to http://localhost:8765/..., which the
             tunnel carries to the server; the script then saves the token and exits.

Method B -- authorise ON THE LAPTOP, then copy only the token (needs python + google-auth-oauthlib
there; the laptop opens the browser itself, no tunnel):
    laptop : pip install google-auth-oauthlib google-api-python-client
             python drive_authorize.py --client-secret client_secret.json --token-file drive_token.json --open-browser
    laptop : scp drive_token.json <user>@<server>:~/.config/sambench/drive_token.json
    server : chmod 600 ~/.config/sambench/drive_token.json

The token is stored with mode 0600, by default in ~/.config/sambench/drive_token.json, and the
script refuses to read/write secrets inside a Git work tree unless Git ignores them.
Scope requested: https://www.googleapis.com/auth/drive (needed to write into an existing shared folder).
"""
import argparse
import os
import stat
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from sambench.drive.auth import (DEFAULT_PORT, DEFAULT_TOKEN, AuthError, account_hint,  # noqa: E402
                                 build_service, get_credentials)
from sambench.drive.uploader import DriveError, DriveUploader, folder_url  # noqa: E402

DEFAULT_FOLDER_ID = "1d7JXDrDotWTjggFgjc9Ol84Oi1d-lPer"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--client-secret", default=os.environ.get("GDRIVE_CLIENT_SECRET"))
    ap.add_argument("--token-file", default=os.environ.get("GDRIVE_TOKEN_FILE", str(DEFAULT_TOKEN)))
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="fixed local port for the redirect")
    ap.add_argument("--open-browser", action="store_true", help="try to open a local browser (Method B)")
    ap.add_argument("--folder-id", default=DEFAULT_FOLDER_ID, help="check access to this folder afterwards")
    ap.add_argument("--no-folder-check", action="store_true")
    a = ap.parse_args()

    try:
        creds = get_credentials(a.client_secret, a.token_file, None, a.port, a.open_browser)
    except AuthError as e:
        print(e, file=sys.stderr)
        return 2
    except (ValueError, KeyError) as e:
        print(f"The client secret file is not a valid OAuth *Desktop app* client JSON ({e}).\n"
              "In Google Cloud Console create the client with Application type = 'Desktop app' and "
              "download that JSON again.", file=sys.stderr)
        return 2
    tf = Path(a.token_file).expanduser()
    if tf.is_file():
        mode = stat.S_IMODE(tf.stat().st_mode)
        print(f"token file      : {tf}  (mode {oct(mode)}; contents never printed)")
    svc = build_service(creds)
    print(f"authenticated as: {account_hint(svc)}")
    if not a.no_folder_check:
        try:
            meta = DriveUploader(svc, a.folder_id).verify_root()
            print(f"folder access   : OK - '{meta.get('name')}' {folder_url(a.folder_id)} (can add files)")
        except DriveError as e:
            print(f"folder access   : FAILED - {e}", file=sys.stderr)
            print("The token is valid, but this account cannot write to the folder. Ask the folder owner to "
                  "share it with the account above as Editor, then rerun with --folder-id to re-check.",
                  file=sys.stderr)
            return 3
    print("OK. Next: python scripts/drive_smoke_upload.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
