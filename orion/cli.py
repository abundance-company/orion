"""Command-line entry point for Orion stereo 3D hand tracking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from orion.constants import DEFAULT_HF_REPO, VARIANT_CONFIGS
from orion.pipeline import (
    OrionConfig,
    OrionTracker,
    load_calib_json,
    load_video_frames,
    render_overlay,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Orion stereo 3D hand tracking on synchronized stereo MP4s.")
    parser.add_argument("--left", required=True, help="Path to left-eye MP4 video.")
    parser.add_argument("--right", required=True, help="Path to right-eye MP4 video.")
    parser.add_argument("--calib", required=True, help="Path to camera calibration JSON.")
    parser.add_argument("--out", required=True, help="Output directory for tracks.npz and overlay.mp4.")
    parser.add_argument("--variant", default="orion-s", choices=list(VARIANT_CONFIGS), help="Model variant.")
    parser.add_argument("--weights", default=DEFAULT_HF_REPO, help="Local weights directory or Hugging Face repo id.")
    parser.add_argument("--device", default=None, help="Device override (cuda, mps, cpu).")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on frames to process.")
    parser.add_argument("--no-smooth", action="store_true", help="Disable One-Euro temporal smoothing.")
    parser.add_argument("--no-video", action="store_true", help="Skip writing overlay.mp4.")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames_l, fps_l = load_video_frames(args.left, max_frames=args.max_frames)
    frames_r, _ = load_video_frames(args.right, max_frames=args.max_frames)
    calib = load_calib_json(args.calib)
    fps = calib.get("fps", fps_l) or fps_l

    cfg = OrionConfig(variant=args.variant, smooth=not args.no_smooth)
    tracker = OrionTracker.from_pretrained(args.weights, variant=args.variant, device=args.device, config=cfg)
    result = tracker.track_clip(
        frames_l,
        frames_r,
        K_left=calib["K_left"],
        K_right=calib["K_right"],
        baseline=calib["baseline_m"],
        fps=fps,
    )

    npz_path = result.save_npz(out_dir / "tracks.npz")
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(result.stats, indent=2) + "\n")

    if not args.no_video:
        render_overlay(frames_l, result, out_path=out_dir / "overlay.mp4", fps=fps)

    print(f"Saved tracks -> {npz_path}")
    print(json.dumps(result.stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
