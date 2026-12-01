#!/usr/bin/env python
"""Upload an existing results directory to Google Drive (verified, resumable, de-duplicated).

    python upload_results.py --results-dir results/experiment_001 \
        --drive-folder-id 1d7JXDrDotWTjggFgjc9Ol84Oi1d-lPer

Credentials: see ``sambench/drive/auth.py`` (OAuth client secret or service account; kept outside
the repo).  Without valid credentials/permission NOTHING is uploaded and the exit code is 2.
Exit codes: 0 all files verified on Drive; 1 partial; 2 failed / not attempted.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from sambench.drive.run_upload import upload_run  # noqa: E402
from sambench.drive.uploader import DEFAULT_EXCLUDE  # noqa: E402

DEFAULT_FOLDER_ID = "1d7JXDrDotWTjggFgjc9Ol84Oi1d-lPer"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--drive-folder-id", default=DEFAULT_FOLDER_ID)
    ap.add_argument("--client-secret", default=None)
    ap.add_argument("--token-file", default=None)
    ap.add_argument("--service-account", default=None)
    ap.add_argument("--auth-port", type=int, default=0,
                    help="fixed local port for the OAuth redirect (use with ssh -L on a remote machine)")
    ap.add_argument("--max-file-mb", type=float, default=1024.0)
    ap.add_argument("--exclude", nargs="*", default=[], help="extra glob patterns to skip")
    ap.add_argument("--include-checkpoints", action="store_true",
                    help="do not skip *.pt/*.pth/*.ckpt (large! off by default)")
    args = ap.parse_args(argv)

    run_root = Path(args.results_dir)
    if not run_root.is_dir():
        raise SystemExit(f"results dir not found: {run_root}")
    keep = tuple(p for p in DEFAULT_EXCLUDE if p not in ("*.pt", "*.pth", "*.ckpt", "*.safetensors")) + tuple(args.exclude)
    rep = upload_run(run_root, args.drive_folder_id, client_secret=args.client_secret,
                     token_file=args.token_file, service_account=args.service_account,
                     auth_port=args.auth_port, max_file_mb=args.max_file_mb, extra_exclude=args.exclude,
                     exclude=keep if args.include_checkpoints else None)
    print(rep.render())
    return {"success": 0, "partial": 1}.get(rep.status, 2)


if __name__ == "__main__":
    sys.exit(main())
