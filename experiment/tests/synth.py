"""Builders for *synthetic* LaSOT-style directory trees used by unit tests.

These sequences are fabricated test fixtures (a coloured rectangle moving over
noise) and must never be reported as benchmark data.
"""
from pathlib import Path

import cv2
import numpy as np


def make_sequence(root: Path, name: str, n: int = 12, size=(96, 128), *, occlude=(), oov=(),
                  with_flags=True, drop_frame=None, gt_rows=None):
    cat = name.rsplit("-", 1)[0]
    d = Path(root) / cat / name
    (d / "img").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    h, w = size
    rows = []
    for i in range(n):
        img = rng.integers(0, 40, (h, w, 3), dtype=np.uint8)
        x, y, bw, bh = 10 + 3 * i, 20 + i, 30, 24
        img[y:y + bh, x:x + bw] = (200, 60, 60)
        rows.append((x, y, bw, bh))
        if drop_frame is None or i != drop_frame:
            cv2.imwrite(str(d / "img" / f"{i + 1:08d}.jpg"), img)
    rows = gt_rows if gt_rows is not None else rows
    (d / "groundtruth.txt").write_text("\n".join(",".join(str(v) for v in r) for r in rows) + "\n")
    if with_flags:
        occ = ["1" if i in occlude else "0" for i in range(len(rows))]
        out = ["1" if i in oov else "0" for i in range(len(rows))]
        (d / "full_occlusion.txt").write_text(",".join(occ))
        (d / "out_of_view.txt").write_text(",".join(out))
    return d


def make_split(root: Path, names):
    (Path(root) / "testing_set.txt").write_text("\n".join(names) + "\n")
