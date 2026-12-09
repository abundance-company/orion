"""Orion: stereo 2D/3D hand detection and tracking."""

from orion.constants import (
    DEFAULT_HF_REPO,
    FINGER_COLORS_BGR,
    HAND_EDGES,
    HAND_PARENTS,
    JOINT_NAMES,
    VARIANT_CONFIGS,
)
from orion.fitter import FitterConfig, fit_stereo_sequence
from orion.pipeline import (
    OrionConfig,
    OrionTracker,
    TrackResult,
    load_calib_json,
    load_video_frames,
    render_overlay,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_HF_REPO",
    "VARIANT_CONFIGS",
    "JOINT_NAMES",
    "HAND_PARENTS",
    "HAND_EDGES",
    "FINGER_COLORS_BGR",
    "FitterConfig",
    "OrionConfig",
    "OrionTracker",
    "TrackResult",
    "fit_stereo_sequence",
    "load_calib_json",
    "load_video_frames",
    "render_overlay",
]
