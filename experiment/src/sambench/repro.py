"""Reproducibility metadata: git SHA, checkpoint hashes, package versions, hardware."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

PACKAGES = ("torch", "torchvision", "numpy", "opencv-python", "matplotlib", "scipy", "pandas",
            "hydra-core", "omegaconf", "SAM-2", "google-api-python-client", "google-auth",
            "google-auth-oauthlib", "pytest")


def file_sha256(path: str | os.PathLike, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def file_md5(path: str | os.PathLike, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _run(cmd, cwd=None) -> str | None:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=30,
                              check=True).stdout.strip()
    except Exception:
        return None


def git_info(repo: str | os.PathLike) -> dict:
    sha = _run(["git", "rev-parse", "HEAD"], cwd=repo)
    status = _run(["git", "status", "--porcelain"], cwd=repo)
    return {
        "commit": sha,
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo),
        "remote": _run(["git", "config", "--get", "remote.origin.url"], cwd=repo),
        "dirty": bool(status) if status is not None else None,
        "dirty_files": status.splitlines()[:50] if status else [],
    }


def package_versions() -> dict:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def gpu_info() -> dict:
    info: dict = {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        import torch
        info["torch_cuda_available"] = torch.cuda.is_available()
        info["torch_cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["logical_device_0"] = {
                "name": p.name, "total_memory_mb": round(p.total_memory / 2**20),
                "capability": f"{p.major}.{p.minor}", "arch_list": torch.cuda.get_arch_list()}
    except Exception as e:  # pragma: no cover - informational only
        info["torch_error"] = repr(e)
    q = _run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total",
              "--format=csv,noheader"])
    info["nvidia_smi"] = q.splitlines() if q else None
    return info


def system_info() -> dict:
    mem = None
    try:
        with open("/proc/meminfo") as f:
            mem = int(f.readline().split()[1]) // 1024
    except Exception:
        pass
    return {"platform": platform.platform(), "python": sys.version.split()[0],
            "cpu_count": os.cpu_count(), "ram_mb": mem, "hostname_hash":
            hashlib.sha256(platform.node().encode()).hexdigest()[:12]}


def collect(repo: str | os.PathLike, checkpoints: dict[str, str | os.PathLike] | None = None,
            extra: dict | None = None) -> dict:
    ck = {}
    for tag, p in (checkpoints or {}).items():
        p = Path(p)
        ck[tag] = {"path": str(p), "exists": p.is_file(),
                   "size_bytes": p.stat().st_size if p.is_file() else None,
                   "sha256": file_sha256(p) if p.is_file() else None}
    d = {"created": datetime.now().astimezone().isoformat(timespec="seconds"),
         "command": " ".join(sys.argv), "git": git_info(repo), "packages": package_versions(),
         "gpu": gpu_info(), "system": system_info(), "checkpoints": ck}
    if extra:
        d.update(extra)
    return d


def write_json(path: str | os.PathLike, obj) -> None:
    """Atomic JSON write (temp file + rename) so an interrupted run never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)
