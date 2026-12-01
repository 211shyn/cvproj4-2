#!/usr/bin/env python
"""Upload one tiny test file to the Drive folder and verify it by downloading it back.

    python scripts/drive_smoke_upload.py [--folder-id 1d7JXDrDotWTjggFgjc9Ol84Oi1d-lPer]

Requires a token from ``drive_authorize.py`` (or a service account).  Exit code 0 only if the
round-trip sha256 matches; the test file stays in ``SAM2_vs_SAMURAI/_auth_check/`` (no deletion
is ever performed by this code).  Existing experiment results are not read or modified.
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from sambench.drive.auth import DEFAULT_PORT, AuthError, account_hint, build_service, get_credentials  # noqa: E402
from sambench.drive.smoke import render, run_smoke  # noqa: E402

DEFAULT_FOLDER_ID = "1d7JXDrDotWTjggFgjc9Ol84Oi1d-lPer"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder-id", default=DEFAULT_FOLDER_ID)
    ap.add_argument("--client-secret", default=os.environ.get("GDRIVE_CLIENT_SECRET"))
    ap.add_argument("--token-file", default=os.environ.get("GDRIVE_TOKEN_FILE"))
    ap.add_argument("--service-account", default=None)
    ap.add_argument("--auth-port", type=int, default=DEFAULT_PORT)
    a = ap.parse_args()
    try:
        creds = get_credentials(a.client_secret, a.token_file, a.service_account, a.auth_port)
    except AuthError as e:
        print(e, file=sys.stderr)
        print("\nDrive smoke test : NOT RUN (no valid credentials)", file=sys.stderr)
        return 2
    svc = build_service(creds)
    print(f"account: {account_hint(svc)}")
    res = run_smoke(svc, a.folder_id)
    print(render(res, a.folder_id))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
