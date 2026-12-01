#!/usr/bin/env python
"""Download ONLY the LaSOT test split (280 sequences) from the HuggingFace mirror ``l-lt/LaSOT``.

The mirror stores one zip per category (train + test videos mixed, ~227 GB in total).  The zips are
uncompressed ("stored"), so we read each zip's central directory with HTTP range requests and
extract just the members that belong to ``testing_set.txt`` -- roughly the size of the official
testing archive (~50 GB) instead of the whole dataset.

Integrity: every extracted file is CRC32-checked by ``zipfile`` while being copied; files are
written to ``*.part`` and renamed only after the check passed; a finished sequence gets a
``.complete`` marker (member count), so an interrupted run resumes without re-downloading.

NOTE: this is a third-party mirror (not the official site).  Whole-zip MD5s cannot be compared
because the zips are never downloaded in full; ``validate_lasot.py`` / the loader checks that
frame counts, annotations and the 280 / 4-per-category structure are consistent.

    HF_HOME=/4T_2/GB_datasets/_hf_cache python scripts/download_lasot_test.py \
        --root /4T_2/GB_datasets/LaSOT --workers 4 [--dry-run]
"""
import argparse
import json
import os
import shutil
import sys
import threading
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

REPO = "l-lt/LaSOT"
LOCK = threading.Lock()


def log(msg):
    with LOCK:
        print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def safe_rel(name: str) -> PurePosixPath:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"unsafe path in archive: {name!r}")
    return p


def open_zip(cat: str):
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    f = fs.open(f"datasets/{REPO}/{cat}.zip", "rb", block_size=16 * 2**20, cache_type="readahead")
    return f, zipfile.ZipFile(f)


def plan_category(cat, seqs):
    """Return {seq: [ZipInfo]} for the wanted sequences of one category (central directory only)."""
    f, z = open_zip(cat)
    try:
        by = defaultdict(list)
        want = set(seqs)
        for info in z.infolist():
            top = info.filename.split("/", 1)[0]
            if top in want:
                by[top].append(info)
        missing = sorted(want - set(by))
        return {s: [(i.filename, i.file_size, i.header_offset, i.is_dir()) for i in v] for s, v in by.items()}, missing
    finally:
        f.close()


def extract_sequence(cat, seq, root: Path, attempts=5):
    dest = root / cat / seq
    marker = dest / ".complete"
    for attempt in range(1, attempts + 1):
        f = None
        try:
            f, z = open_zip(cat)
            infos = sorted((i for i in z.infolist() if i.filename.split("/", 1)[0] == seq),
                           key=lambda i: i.header_offset)
            if not infos:
                raise RuntimeError(f"{seq} not found in {cat}.zip")
            n_files = sum(1 for i in infos if not i.is_dir())
            if marker.is_file() and marker.read_text().strip() == str(n_files):
                return {"seq": seq, "files": n_files, "bytes": 0, "skipped": True}
            nbytes = 0
            for info in infos:
                rel = safe_rel(info.filename)
                out = root / cat / Path(*rel.parts)
                if info.is_dir():
                    out.mkdir(parents=True, exist_ok=True)
                    continue
                if out.is_file() and out.stat().st_size == info.file_size:
                    continue                                   # finished earlier (written atomically)
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_name(out.name + ".part")
                with z.open(info) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)       # CRC32 is verified at EOF
                os.replace(tmp, out)
                nbytes += info.file_size
            marker.write_text(str(n_files))
            return {"seq": seq, "files": n_files, "bytes": nbytes, "skipped": False}
        except Exception as e:                                  # noqa: BLE001
            log(f"  {seq}: attempt {attempt}/{attempts} failed: {type(e).__name__}: {e}")
            if attempt == attempts:
                raise
            time.sleep(min(60, 3 * 2 ** attempt))
        finally:
            if f is not None:
                try:
                    f.close()
                except Exception:
                    pass


def category_job(cat, seqs, root):
    res = []
    for s in seqs:
        r = extract_sequence(cat, s, root)
        res.append(r)
        log(f"[{cat}] {s}: {r['files']} files, {r['bytes'] / 2**20:.0f} MiB" + (" (already complete)" if r["skipped"] else ""))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="e.g. /4T_2/GB_datasets/LaSOT")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="only compute how much would be downloaded")
    ap.add_argument("--only-category", nargs="*", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    if not str(root.resolve()).startswith("/4T_2/"):
        sys.exit("refusing: datasets must live under /4T_2 (see AGENTS.md)")
    root.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download
    for t in ("testing_set.txt", "training_set.txt"):
        hf_hub_download(REPO, t, repo_type="dataset", local_dir=str(root))
    names = [l.strip() for l in (root / "testing_set.txt").read_text().splitlines() if l.strip()]
    assert len(names) == 280 == len(set(names)), f"expected 280 unique test sequences, got {len(names)}"
    by_cat = defaultdict(list)
    for n in names:
        by_cat[n.rsplit("-", 1)[0]].append(n)
    assert len(by_cat) == 70 and {len(v) for v in by_cat.values()} == {4}, "unexpected split structure"
    cats = sorted(by_cat) if not a.only_category else [c for c in sorted(by_cat) if c in a.only_category]

    if a.dry_run:
        total_b = total_f = 0
        problems = []
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(plan_category, c, by_cat[c]): c for c in cats}
            for fu in as_completed(futs):
                c = futs[fu]
                plan, missing = fu.result()
                if missing:
                    problems.append((c, missing))
                b = sum(sz for v in plan.values() for (_, sz, _, d) in v if not d)
                n = sum(1 for v in plan.values() for (_, _, _, d) in v if not d)
                total_b += b
                total_f += n
                log(f"[{c}] {len(plan)} seqs, {n} files, {b / 2**30:.2f} GiB")
        log(f"TOTAL to extract: {total_f} files, {total_b / 2**30:.1f} GiB ({total_b / 1e9:.1f} GB); problems: {problems or 'none'}")
        return

    t0 = time.time()
    done, failed = [], []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(category_job, c, by_cat[c], root): c for c in cats}
        for fu in as_completed(futs):
            c = futs[fu]
            try:
                done += fu.result()
            except Exception as e:                              # noqa: BLE001
                failed.append({"category": c, "error": f"{type(e).__name__}: {e}"})
                log(f"[{c}] FAILED: {e}")
    summary = {"sequences_done": len(done), "bytes_written": sum(d["bytes"] for d in done),
               "failed_categories": failed, "seconds": round(time.time() - t0)}
    (root / "_download_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"finished: {summary}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
