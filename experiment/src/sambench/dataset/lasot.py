"""LaSOT loader with validation.

Expected layout (configurable through ``root``)::

    <root>/testing_set.txt
    <root>/<category>/<category>-<id>/img/00000001.jpg ...
    <root>/<category>/<category>-<id>/groundtruth.txt     (x,y,w,h per frame)
    <root>/<category>/<category>-<id>/full_occlusion.txt  (one line of 0/1)
    <root>/<category>/<category>-<id>/out_of_view.txt     (one line of 0/1)

Frame ``i`` (0-based) lives in ``img/{i+1:08d}.jpg`` -- the same convention as
``scripts/main_inference.py``.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


class DatasetError(RuntimeError):
    pass


@dataclass
class Sequence:
    name: str
    category: str
    seq_dir: Path
    gt: np.ndarray                    # (N, 4) float64, xywh
    full_occlusion: np.ndarray        # (N,) bool
    out_of_view: np.ndarray           # (N,) bool
    frame_size: tuple[int, int] | None = None   # (height, width) of the first frame
    issues: list[str] = field(default_factory=list)

    @property
    def frames_dir(self) -> Path:
        return self.seq_dir / "img"

    @property
    def num_frames(self) -> int:
        return int(self.gt.shape[0])

    @property
    def target_visible(self) -> np.ndarray:
        """Same definition as pytracking's LaSOT loader: not occluded and in view."""
        return ~(self.full_occlusion | self.out_of_view)

    def frame_path(self, i: int) -> Path:
        return self.frames_dir / f"{i + 1:08d}.jpg"


def _read_numbers(path: Path) -> np.ndarray:
    text = path.read_text().strip()
    if not text:
        return np.zeros((0,), dtype=np.float64)
    return np.asarray([float(t) for t in re.split(r"[,\s]+", text) if t], dtype=np.float64)


def load_gt(path: Path) -> np.ndarray:
    rows = []
    for ln, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = [p for p in re.split(r"[,\s]+", line) if p]
        if len(parts) != 4:
            raise DatasetError(f"{path}:{ln}: expected 4 values, got {len(parts)}: {line!r}")
        rows.append([float(p) for p in parts])
    return np.asarray(rows, dtype=np.float64).reshape(-1, 4)


def category_of(name: str) -> str:
    return name.rsplit("-", 1)[0]


def read_split(root: str | os.PathLike, split_file: str = "testing_set.txt") -> list[str]:
    """Sequence names of a split, sorted like the official script (``sorted``)."""
    p = Path(root) / split_file
    if not p.is_file():
        raise DatasetError(f"split file not found: {p}")
    names = [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
    if len(set(names)) != len(names):
        raise DatasetError(f"duplicate sequence names in {p}")
    return sorted(names)


def load_sequence(root: str | os.PathLike, name: str, *, deep_check: bool = False) -> Sequence:
    """Load one sequence and run consistency checks.

    Problems that make the sequence unusable raise :class:`DatasetError`;
    softer problems are appended to ``Sequence.issues``.
    """
    import cv2  # local import keeps the module importable without OpenCV

    root = Path(root)
    cat = category_of(name)
    seq_dir = root / cat / name
    if not seq_dir.is_dir():
        raise DatasetError(f"sequence directory not found: {seq_dir}")

    gt_path = seq_dir / "groundtruth.txt"
    if not gt_path.is_file():
        raise DatasetError(f"missing annotation: {gt_path}")
    gt = load_gt(gt_path)
    n = gt.shape[0]
    if n == 0:
        raise DatasetError(f"{gt_path} is empty")
    issues: list[str] = []
    if np.isnan(gt).any():
        raise DatasetError(f"{gt_path} contains NaN")

    def flags(fname: str) -> np.ndarray:
        p = seq_dir / fname
        if not p.is_file():
            issues.append(f"missing {fname}; assuming all frames visible")
            return np.zeros(n, dtype=bool)
        v = _read_numbers(p)
        if v.shape[0] != n:
            issues.append(f"{fname} has {v.shape[0]} entries but groundtruth has {n}")
            fixed = np.zeros(n, dtype=bool)
            k = min(n, v.shape[0])
            fixed[:k] = v[:k] > 0
            return fixed
        return v > 0

    occ = flags("full_occlusion.txt")
    oov = flags("out_of_view.txt")

    frames_dir = seq_dir / "img"
    if not frames_dir.is_dir():
        raise DatasetError(f"missing frame directory: {frames_dir}")
    jpgs = sorted(f for f in os.listdir(frames_dir) if f.lower().endswith(".jpg"))
    if len(jpgs) != n:
        issues.append(f"{len(jpgs)} frames on disk but groundtruth has {n} rows")
    expected = {f"{i + 1:08d}.jpg" for i in range(n)}
    missing = sorted(expected - set(jpgs))
    if missing:
        raise DatasetError(f"{name}: {len(missing)} expected frames missing (first: {missing[0]})")

    first = cv2.imread(str(frames_dir / "00000001.jpg"))
    if first is None:
        raise DatasetError(f"{name}: first frame unreadable")
    size = (int(first.shape[0]), int(first.shape[1]))

    last = cv2.imread(str(frames_dir / f"{n:08d}.jpg"))
    if last is None:
        raise DatasetError(f"{name}: last frame unreadable")
    if last.shape[:2] != first.shape[:2]:
        issues.append(f"first/last frame sizes differ: {first.shape[:2]} vs {last.shape[:2]}")

    if deep_check:
        for i in range(n):
            im = cv2.imread(str(frames_dir / f"{i + 1:08d}.jpg"))
            if im is None:
                raise DatasetError(f"{name}: frame {i + 1} unreadable")
            if im.shape[:2] != first.shape[:2]:
                issues.append(f"frame {i + 1} has size {im.shape[:2]} != {first.shape[:2]}")

    x, y, w, h = gt[0]
    if not (w > 0 and h > 0):
        raise DatasetError(f"{name}: first-frame GT has non-positive size {gt[0].tolist()}")
    if x < 0 or y < 0 or x + w > size[1] + 1 or y + h > size[0] + 1:
        issues.append(f"first-frame GT {gt[0].tolist()} lies (partly) outside the {size[1]}x{size[0]} image")

    invalid = int(((gt[:, 2:] <= 0).any(axis=1)).sum())
    if invalid:
        issues.append(f"{invalid} GT rows have non-positive size (treated as invalid by the evaluator)")

    return Sequence(name=name, category=cat, seq_dir=seq_dir, gt=gt, full_occlusion=occ,
                    out_of_view=oov, frame_size=size, issues=issues)
