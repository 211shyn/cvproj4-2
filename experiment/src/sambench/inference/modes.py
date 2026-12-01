"""Model / mode presets: how "SAM 2.1" and "SAMURAI" are built from the same code base.

Both variants use the **same** SAMURAI config file (``configs/samurai/sam2.1_hiera_*.yaml``,
identical to ``configs/sam2.1/*`` apart from the SAMURAI block) and the **same** SAM 2.1
checkpoint.  The only difference is a set of Hydra overrides:

``samurai``  -> config as shipped (``samurai_mode: true`` + the Kalman / memory-bank thresholds).
``sam2``     -> ``samurai_mode=false`` **and** ``min_obj_score_logits=0.0``.

Why the second override matters (found by diffing this fork against upstream
``facebookresearch/sam2``): the fork replaced the object-presence test
``object_score_logits > 0`` by ``object_score_logits > self.min_obj_score_logits`` whose
default is ``-1``.  Turning ``samurai_mode`` off alone therefore still uses the more
permissive -1 threshold; resetting it to 0.0 restores the original SAM 2.1 behaviour.
See ``docs/CODE_ANALYSIS.md`` for the full diff review.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# size -> (config letter, checkpoint file name)
SIZES: dict[str, tuple[str, str]] = {
    "tiny": ("t", "sam2.1_hiera_tiny.pt"),
    "small": ("s", "sam2.1_hiera_small.pt"),
    "base_plus": ("b+", "sam2.1_hiera_base_plus.pt"),
    "large": ("l", "sam2.1_hiera_large.pt"),
}

MODE_OVERRIDES: dict[str, list[str]] = {
    "samurai": ["++model.samurai_mode=true"],
    "sam2": ["++model.samurai_mode=false", "++model.min_obj_score_logits=0.0"],
}

# What the *built* model must report, checked after construction (guards against a
# silently ignored override).
EXPECTED_FLAGS: dict[str, dict] = {
    "samurai": {"samurai_mode": True},
    "sam2": {"samurai_mode": False, "min_obj_score_logits": 0.0},
}


@dataclass
class ModelSpec:
    model: str                      # "sam2" | "samurai"
    size: str                       # key of SIZES
    checkpoint_dir: Path
    overrides: list[str] = field(default_factory=list)   # extra ``++model.<key>=<value>`` overrides (ablations)
    suffix: str = ""                # appended to the tag so ablation runs never collide with the presets

    def __post_init__(self):
        if self.model not in MODE_OVERRIDES:
            raise ValueError(f"unknown model {self.model!r}; choose from {sorted(MODE_OVERRIDES)}")
        if self.size not in SIZES:
            raise ValueError(f"unknown size {self.size!r}; choose from {sorted(SIZES)}")
        self.checkpoint_dir = Path(self.checkpoint_dir)

    @property
    def tag(self) -> str:
        return f"{self.model}_{self.size}{self.suffix}"

    @property
    def config_file(self) -> str:
        return f"configs/samurai/sam2.1_hiera_{SIZES[self.size][0]}.yaml"

    @property
    def checkpoint(self) -> Path:
        return self.checkpoint_dir / SIZES[self.size][1]

    @property
    def hydra_overrides(self) -> list[str]:
        return list(MODE_OVERRIDES[self.model]) + list(self.overrides)


HPARAM_NAMES = (
    "samurai_mode", "min_obj_score_logits", "stable_frames_threshold", "stable_ious_threshold",
    "kf_score_weight", "memory_bank_iou_threshold", "memory_bank_obj_score_threshold",
    "memory_bank_kf_score_threshold", "num_maskmem", "max_obj_ptrs_in_encoder",
    "memory_temporal_stride_for_eval", "max_cond_frames_in_attn", "multimask_output_in_sam",
    "fill_hole_area", "image_size",
)


def normalize_override(text: str) -> str:
    """``kf_score_weight=0.0`` / ``model.kf_score_weight=0.0`` -> ``++model.kf_score_weight=0.0``.

    Only ``model.*`` keys are accepted; the key must be a known hyper-parameter so a typo cannot
    silently create a new (ignored) config entry.
    """
    t = text.strip().lstrip("+")
    t = t[len("model."):] if t.startswith("model.") else t
    key, sep, value = t.partition("=")
    if not sep or not value:
        raise ValueError(f"override {text!r} must look like key=value (e.g. kf_score_weight=0.0)")
    if key not in HPARAM_NAMES:
        raise ValueError(f"unknown model hyper-parameter {key!r}; allowed: {', '.join(HPARAM_NAMES)}")
    return f"++model.{key}={value}"


def _parse_value(value: str):
    low = value.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(value)
    except ValueError:
        return float(value)


def effective_hparams(model) -> dict:
    return {k: getattr(model, k, None) for k in HPARAM_NAMES}


def build_predictor(spec: ModelSpec, device: str = "cuda:0"):
    """Build the video predictor for ``spec`` and verify the requested mode took effect."""
    from sam2.build_sam import build_sam2_video_predictor  # heavy import, keep local

    if not spec.checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {spec.checkpoint}")
    predictor = build_sam2_video_predictor(
        spec.config_file, str(spec.checkpoint), device=device,
        hydra_overrides_extra=spec.hydra_overrides)
    expected = dict(EXPECTED_FLAGS[spec.model])
    for ov in spec.overrides:                       # explicit overrides win over the preset
        k, _, v = ov[len("++model."):].partition("=")
        expected[k] = _parse_value(v)
    for k, want in expected.items():
        got = getattr(predictor, k)
        if got != want and not (isinstance(want, float) and abs(got - want) < 1e-9):
            raise RuntimeError(
                f"{spec.tag}: expected model.{k}={want!r} but the built model has {got!r}")
    return predictor
