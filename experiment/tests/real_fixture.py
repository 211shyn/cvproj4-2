"""Pipeline-sanity fixture built from real *non-LaSOT* frames (the SAM 2 demo clip).

Only the first-frame box is meaningful.  Remaining GT rows are placeholders, so results on
this fixture MUST NOT be interpreted as tracking accuracy -- it only exercises the code
path (model loading, prompting, propagation, file output, hooks).
"""
import os
import shutil
from pathlib import Path

DEFAULT_FRAMES = os.environ.get("SAMPLE_FRAMES_DIR", "")

GIRL = (305, 0, 215, 400)      # xywh in frame 0 of the bedroom clip
BOY = (150, 130, 145, 275)


def frames_available() -> bool:
    return bool(DEFAULT_FRAMES) and Path(DEFAULT_FRAMES).is_dir()


def make_real_sequence(root: Path, name: str, box, n_frames: int = 50, start: int = 0):
    cat = name.rsplit("-", 1)[0]
    d = Path(root) / cat / name
    (d / "img").mkdir(parents=True, exist_ok=True)
    src = sorted(Path(DEFAULT_FRAMES).glob("*.jpg"))[start:start + n_frames]
    assert len(src) == n_frames, "not enough sample frames"
    for i, p in enumerate(src):
        shutil.copyfile(p, d / "img" / f"{i + 1:08d}.jpg")
    (d / "groundtruth.txt").write_text("\n".join(",".join(map(str, box)) for _ in src) + "\n")
    (d / "full_occlusion.txt").write_text(",".join("0" for _ in src))
    (d / "out_of_view.txt").write_text(",".join("0" for _ in src))
    return d
