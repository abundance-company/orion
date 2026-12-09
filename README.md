<p align="center">
  <img src="assets/orion-banner.png" alt="Orion stereo hand tracking" width="100%" />
</p>

<p align="center">
  <a href="https://orion.abundance.company">Article</a> ·
  <a href="https://huggingface.co/abundancerobots/orion">Hugging Face</a>
</p>

# Orion

Orion tracks both of the wearer's hands in 3D from a head-worn stereo camera. You give it the left and right video and the camera calibration. It gives you 21 joints per hand, in metres, on every frame.

This repository holds the code to run two variants of the model, and a 4-second sample clip. The weights are on Hugging Face at [abundancerobots/orion](https://huggingface.co/abundancerobots/orion) and download on first use.

| Variant | Hand detector | Joint model | Total parameters |
|---|---|---|---:|
| `orion-s` (default) | RTMDet-s, 8.86M | StereoFTL3D, 32.0M | 40.9M |
| `orion-tiny` | RTMDet-tiny, 4.87M | StereoFTL3D, 32.0M | 36.9M |

Both variants use the same joint model. They differ only in the detector.

The [Orion post](https://orion.abundance.company) and its [methodology page](https://orion.abundance.company/methodology) explain how the model was built. The post's headline model is a 58M version with a larger detector. That version is not in this repository.

## How it works

1. **Hand detector.** Finds the wearer's left and right hands in both eyes and pairs the boxes that sit on the same row. A box with no pair in the other eye is kept only when its score is high.
2. **Joint model.** Reads the left and right crop of a hand together, lines the two views up in 3D using the camera calibration, and predicts 21 joints in each picture and in 3D.
3. **Fitter.** Triangulates the two views, links hands across frames, fills gaps of 5 frames or fewer, and smooths the track. This step runs on the CPU.

## Install

Clone this repository, then from its folder:

```bash
pip install -e .
```

Python 3.10 or newer and PyTorch 2.1 or newer.

## Run the sample clip

```bash
python scripts/demo.py
```

The clip is 4 seconds from a handcraft workshop, recorded with an Abundance A4 and rectified at its full frame (3008x1170). A second person at the edge of the picture is blurred.

Or run your own synchronized stereo videos:

```bash
orion-track \
  --left left.mp4 \
  --right right.mp4 \
  --calib calib.json \
  --out outputs/my_clip
```

This writes `tracks.npz` (the joints), `summary.json` and `overlay.mp4` (the joints drawn on the left video).

## Python

```python
from orion import OrionTracker, load_calib_json, load_video_frames, render_overlay

frames_l, fps = load_video_frames("examples/handcraft/left.mp4")
frames_r, _ = load_video_frames("examples/handcraft/right.mp4")
calib = load_calib_json("examples/handcraft/calib.json")

tracker = OrionTracker.from_pretrained("abundancerobots/orion", variant="orion-s")
result = tracker.track_clip(
    frames_l,
    frames_r,
    K_left=calib["K_left"],
    K_right=calib["K_right"],
    baseline=calib["baseline_m"],
    fps=calib["fps"],
)

print(result.joints_3d.shape)  # (N, 2, 21, 3): metres, left-camera frame; hand 0 is left, 1 is right
print(result.quat.shape)       # (N, 2, 21, 4): local joint rotations as [x, y, z, w]
render_overlay(frames_l, result, out_path="outputs/handcraft/overlay.mp4", fps=fps)
```

`from_pretrained` looks for the weight files in the folder you pass, then `$ORION_WEIGHTS_DIR`, then `./weights/`, then beside the installed package, and downloads them from Hugging Face if it finds none.

## What it needs

- **A rectified stereo pair.** The two videos must be undistorted and row-aligned, so a point sits on the same row in both eyes.
- **Calibration.** Focal length and principal point in pixels, and the distance between the cameras in metres:

```json
{
  "width": 3008,
  "height": 1170,
  "fps": 30.0,
  "fx": 775.2,
  "fy": 775.2,
  "cx": 1632.0,
  "cy": 607.02,
  "baseline_m": 0.06003
}
```

You can pass full 3x3 matrices as `K_left` and `K_right` instead.

## What it returns

Joints follow the usual 21-joint hand order: `0` is the wrist, `1` to `4` the thumb, `5` to `8` the index finger, `9` to `12` the middle, `13` to `16` the ring, `17` to `20` the little finger. See `orion.JOINT_NAMES` and `orion.HAND_PARENTS`.

`tracks.npz` also carries the 2D joints in each eye, a confidence per hand, and three flags per hand and frame: `valid` (a hand was tracked), `stereo` (both eyes saw it) and `filled` (the frame was bridged from its neighbours).

## Measurements

- **Hands found.** On 3,662 labelled hands in pictures from 20 work sites held out from training, the `orion-s` detector finds 94.8% (82.9% of the 164 gloved hands) and the `orion-tiny` detector 94.1% (83.5% of gloved).
- **Speed.** On one NVIDIA A100, live and one frame at a time with both eyes, `orion-s` runs at 89.4 stereo frames a second and `orion-tiny` at 91.6.

## Limits

- It tracks the wearer's hands only. Other people's hands are ignored by design.
- It leaves a gap when it is unsure. Gaps longer than 5 frames are not filled.

## Licence

The code is under the Apache License 2.0 ([LICENSE](LICENSE)).

The model weights are under CC BY-NC-SA 4.0 ([WEIGHTS_LICENSE](WEIGHTS_LICENSE)): non-commercial use, with credit, and anything built from them carries the same licence. The weights were trained with datasets and models whose own terms limit use; [NOTICE](NOTICE) lists them.

Questions: tejes@abundance.company
