"""Run Orion-S stereo 3D hand tracking on a sample stereo clip."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from orion import (
    DEFAULT_HF_REPO,
    OrionTracker,
    load_calib_json,
    load_video_frames,
    render_overlay,
)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    default_clip = repo_root / "examples" / "handcraft"

    parser = argparse.ArgumentParser(description="Run Orion-S demo on stereo MP4 clips.")
    parser.add_argument("--clip", type=Path, default=default_clip, help="Directory with left.mp4, right.mp4, calib.json.")
    parser.add_argument("--out", type=Path, default=repo_root / "outputs" / "handcraft", help="Output directory.")
    parser.add_argument("--variant", default="orion-s", choices=["orion-s", "orion-tiny"], help="Model variant.")
    parser.add_argument("--weights", default=DEFAULT_HF_REPO, help="Local weights directory or Hugging Face repo id.")
    parser.add_argument("--device", default=None, help="Device override (cuda, mps, cpu).")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional limit on number of frames.")
    args = parser.parse_args()

    left_path = args.clip / "left.mp4"
    right_path = args.clip / "right.mp4"
    calib_path = args.clip / "calib.json"
    for needed in (left_path, right_path, calib_path):
        if not needed.is_file():
            parser.error(f"{needed} not found. Pass --clip a folder holding left.mp4, right.mp4 and calib.json.")

    frames_l, fps_l = load_video_frames(left_path, max_frames=args.max_frames)
    frames_r, _ = load_video_frames(right_path, max_frames=args.max_frames)
    calib = load_calib_json(calib_path)
    fps = calib.get("fps", fps_l) or fps_l

    tracker = OrionTracker.from_pretrained(args.weights, variant=args.variant, device=args.device)
    result = tracker.track_clip(
        frames_l,
        frames_r,
        K_left=calib["K_left"],
        K_right=calib["K_right"],
        baseline=calib["baseline_m"],
        fps=fps,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    result.save_npz(args.out / "tracks.npz")
    (args.out / "summary.json").write_text(json.dumps(result.stats, indent=2) + "\n")
    render_overlay(frames_l, result, out_path=args.out / "overlay.mp4", fps=fps)

    print(json.dumps(result.stats, indent=2))
    print(f"Wrote {args.out / 'tracks.npz'} and {args.out / 'overlay.mp4'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
