"""Per-sequence tracking and the fault-tolerant, resumable multi-sequence loop."""
from __future__ import annotations

import gc
import json
import os
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from ..boxes import mask_to_xywh, prompt_box_from_gt
from ..dataset.lasot import DatasetError, Sequence, load_sequence
from ..repro import write_json


@dataclass
class RunSettings:
    autocast: str = "float16"            # "float16" | "bfloat16" | "none"
    offload_video_to_cpu: bool = True    # same as the official script
    offload_state_to_cpu: bool = True
    async_loading_frames: bool = False   # False => frame loading is timed separately
    deep_check: bool = False

    def torch_dtype(self):
        import torch
        return {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(self.autocast)


@dataclass
class TrackOutput:
    boxes: np.ndarray                    # (N, 4) int, xywh, official mask->box semantics
    num_frames: int
    times: dict = field(default_factory=dict)
    peak_mem_allocated_mb: float = 0.0
    peak_mem_reserved_mb: float = 0.0


def reset_model_state(predictor) -> None:
    """Reset every piece of SAMURAI state that lives on the *model* object.

    ``predictor.reset_state(inference_state)`` only clears per-video tensors; the Kalman
    filter mean/covariance, ``stable_frames`` and the debug counters are attributes of the
    model itself (see ``SAM2Base.__init__``).  The official script avoids stale state by
    rebuilding the whole predictor for each video; we reset explicitly so one loaded model
    can serve many videos (equivalence is checked in ``tests/test_state_reset.py``).
    """
    predictor.kf_mean = None
    predictor.kf_covariance = None
    predictor.stable_frames = 0
    predictor.frame_cnt = 0
    predictor.history = {}
    reset = getattr(predictor.kf, "reset", None)        # adaptive motion-model state (q_scale)
    if reset is not None:
        reset()


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def track_sequence(predictor, seq: Sequence, settings: RunSettings, debug_logger=None) -> TrackOutput:
    """Track ``seq`` from its first-frame GT box only; GT of later frames is never read."""
    import torch

    prompt = prompt_box_from_gt(seq.gt[0])         # the ONLY use of GT during tracking
    reset_model_state(predictor)
    if debug_logger is not None:
        debug_logger.begin_sequence()
    torch.cuda.empty_cache()
    _sync()
    torch.cuda.reset_peak_memory_stats()

    boxes: list[list[int]] = []
    frame_ms: list[float] = []
    postproc_s = 0.0
    state = None
    try:
        with torch.inference_mode(), torch.autocast(
                "cuda", dtype=settings.torch_dtype(), enabled=settings.autocast != "none"):
            t = time.perf_counter()
            state = predictor.init_state(
                str(seq.frames_dir), offload_video_to_cpu=settings.offload_video_to_cpu,
                offload_state_to_cpu=settings.offload_state_to_cpu,
                async_loading_frames=settings.async_loading_frames)
            _sync()
            t_init = time.perf_counter() - t

            t = time.perf_counter()
            predictor.add_new_points_or_box(state, box=prompt, frame_idx=0, obj_id=0)
            _sync()
            t_prompt = time.perf_counter() - t

            it = predictor.propagate_in_video(state)
            t_prop0 = time.perf_counter()
            while True:
                _sync()
                t0 = time.perf_counter()
                try:
                    frame_idx, obj_ids, masks = next(it)
                except StopIteration:
                    break
                _sync()
                frame_ms.append((time.perf_counter() - t0) * 1e3)
                if len(masks) != 1 or len(obj_ids) != 1:
                    raise RuntimeError("only single-object tracking is supported")
                t1 = time.perf_counter()
                boxes.append(mask_to_xywh(masks[0][0].cpu().numpy() > 0.0))
                postproc_s += time.perf_counter() - t1
            t_prop = time.perf_counter() - t_prop0 - postproc_s

        peak_alloc = torch.cuda.max_memory_allocated() / 2**20
        peak_res = torch.cuda.max_memory_reserved() / 2**20
    finally:
        try:
            if state is not None:
                predictor.reset_state(state)
        except Exception:
            pass
        del state
        gc.collect()
        torch.cuda.empty_cache()

    n = len(boxes)
    steady = frame_ms[1:] if n > 1 else frame_ms
    times = {
        "init_state_s": t_init, "prompt_s": t_prompt, "propagate_s": t_prop,
        "postprocess_s": postproc_s,
        "first_frame_ms": frame_ms[0] if frame_ms else None,
        "mean_frame_ms": float(np.mean(steady)) if steady else None,
        "fps": float(1e3 / np.mean(steady)) if steady else None,        # excludes 1st frame
        "fps_incl_first": float(n / t_prop) if t_prop > 0 else None,
        "frame_ms": [round(v, 3) for v in frame_ms],
    }
    return TrackOutput(np.asarray(boxes, dtype=np.int64).reshape(-1, 4), n, times,
                       peak_alloc, peak_res)


# ------------------------------------------------------------------------ file formats
PRED_HEADER = "frame_id,x,y,width,height"


def write_prediction(path: Path, boxes: np.ndarray) -> None:
    """``frame_id,x,y,width,height`` (0-based frame ids), atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        f.write(PRED_HEADER + "\n")
        for i, (x, y, w, h) in enumerate(boxes):
            f.write(f"{i},{int(x)},{int(y)},{int(w)},{int(h)}\n")
    os.replace(tmp, path)


def read_prediction(path: Path) -> np.ndarray:
    rows = []
    with open(path) as f:
        head = f.readline().strip()
        if head != PRED_HEADER:
            raise ValueError(f"{path}: unexpected header {head!r}")
        for ln, line in enumerate(f, 2):
            line = line.strip()
            if not line:
                continue
            p = line.split(",")
            if len(p) != 5:
                raise ValueError(f"{path}:{ln}: expected 5 columns")
            rows.append([float(v) for v in p[1:]])
    return np.asarray(rows, dtype=np.float64).reshape(-1, 4)


@dataclass
class RunPaths:
    """Directory layout of one experiment run (mirrors the Google Drive layout)."""
    root: Path
    tag: str

    @property
    def predictions(self) -> Path: return self.root / "predictions" / self.tag
    @property
    def debug(self) -> Path: return self.root / "debug" / self.tag
    @property
    def metrics(self) -> Path: return self.root / "metrics"
    @property
    def logs(self) -> Path: return self.root / "logs"
    @property
    def configs(self) -> Path: return self.root / "configs"

    def pred_file(self, name: str) -> Path: return self.predictions / f"{name}.csv"
    def meta_file(self, name: str) -> Path: return self.predictions / f"{name}.meta.json"
    def debug_file(self, name: str) -> Path: return self.debug / f"{name}.jsonl"


def is_done(paths: RunPaths, name: str) -> bool:
    """A sequence is complete only if both the prediction and its meta marker exist."""
    return paths.pred_file(name).is_file() and paths.meta_file(name).is_file()


def _is_fatal_cuda_error(e: BaseException) -> bool:
    import torch
    if isinstance(e, torch.cuda.OutOfMemoryError):
        return False                       # recoverable: free memory and move on
    return isinstance(e, RuntimeError) and "CUDA" in str(e)


def run_sequences(predictor, spec, names, dataset_root, paths: RunPaths, settings: RunSettings,
                  *, debug_logger=None, resume: bool = True, log=print) -> dict:
    """Track ``names`` one by one.  A failing sequence is recorded, never silently dropped,
    and never aborts the run (except an unrecoverable CUDA error, which poisons the
    context -- in that case the run stops and can be resumed in a fresh process)."""
    paths.predictions.mkdir(parents=True, exist_ok=True)
    paths.logs.mkdir(parents=True, exist_ok=True)
    fail_log = paths.logs / f"failures_{paths.tag}.jsonl"
    summary = {"done": [], "skipped_resume": [], "failed": [], "aborted": False}

    for k, name in enumerate(names, 1):
        if resume and is_done(paths, name):
            summary["skipped_resume"].append(name)
            log(f"[{spec.tag}] [{k}/{len(names)}] {name}: already done, skipping")
            continue
        try:
            seq = load_sequence(dataset_root, name, deep_check=settings.deep_check)
            log(f"[{spec.tag}] [{k}/{len(names)}] {name}: {seq.num_frames} frames"
                + (f"  issues={seq.issues}" if seq.issues else ""))
            out = track_sequence(predictor, seq, settings, debug_logger)
            if out.num_frames < seq.num_frames:
                raise RuntimeError(
                    f"model returned {out.num_frames} frames for a {seq.num_frames}-frame sequence")
            write_prediction(paths.pred_file(name), out.boxes)
            if debug_logger is not None:
                debug_logger.save_jsonl(paths.debug_file(name), header={
                    "sequence": name, "model": spec.tag, "frame_size_hw": seq.frame_size,
                    "model_input_size": int(predictor.image_size)})
            meta = {
                "sequence": name, "model": spec.model, "size": spec.size, "tag": spec.tag,
                "num_frames": out.num_frames, "gt_frames": seq.num_frames,
                "frame_size_hw": seq.frame_size, "dataset_issues": seq.issues,
                "config": spec.config_file, "checkpoint": str(spec.checkpoint),
                "overrides": spec.hydra_overrides, "settings": settings.__dict__,
                "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
                "peak_mem_allocated_mb": out.peak_mem_allocated_mb,
                "peak_mem_reserved_mb": out.peak_mem_reserved_mb, "times": out.times,
                "debug_logged": debug_logger is not None,
            }
            write_json(paths.meta_file(name), meta)             # written last = done marker
            summary["done"].append(name)
            log(f"    -> {out.times['fps']:.1f} FPS, peak {out.peak_mem_allocated_mb:.0f} MB"
                if out.times["fps"] else "    -> done")
        except KeyboardInterrupt:
            summary["aborted"] = True
            log("interrupted; completed sequences are kept, rerun to resume")
            raise
        except Exception as e:                                   # noqa: BLE001 - recorded below
            rec = {"sequence": name, "model": spec.tag, "error_type": type(e).__name__,
                   "error": str(e), "traceback": traceback.format_exc(),
                   "time": datetime.now().astimezone().isoformat(timespec="seconds"),
                   "kind": "dataset" if isinstance(e, DatasetError) else "inference"}
            with open(fail_log, "a") as f:
                f.write(json.dumps(rec) + "\n")
            summary["failed"].append({"sequence": name, "error_type": rec["error_type"],
                                      "error": rec["error"]})
            log(f"    !! FAILED {name}: {type(e).__name__}: {e}")
            try:
                import torch
                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass
            if _is_fatal_cuda_error(e):
                summary["aborted"] = True
                log("unrecoverable CUDA error; stopping this run (rerun to resume)")
                break
    return summary
