"""Strip training checkpoints to clean inference-only `.safetensors` weights."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from orion.constants import VARIANT_CONFIGS
from orion.models.rtmdet import RTMDet
from orion.models.stereo_ftl import StereoFTL3D


def _strip_prefix(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k[7:] if k.startswith("module.") else k
        if not isinstance(v, torch.Tensor):
            continue
        out[nk] = v.detach().cpu().clone().contiguous()
    return out


def export_rtmdet(ckpt_path: Path, arch: str, out_path: Path) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd = ckpt.get("state_dict", ckpt.get("model", ckpt))
    sd = _strip_prefix(raw_sd)

    model = RTMDet(arch=arch, num_classes=2)
    model.load_state_dict(sd, strict=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(out_path))

    reloaded = load_file(str(out_path), device="cpu")
    assert set(reloaded.keys()) == set(sd.keys())
    max_diff = max(float((reloaded[k] - sd[k]).abs().max()) for k in sd)
    assert max_diff == 0.0, f"Weight diff mismatch for {out_path}: {max_diff}"
    print(f"Exported {out_path.name}: {len(sd)} tensors, {out_path.stat().st_size / 1e6:.2f} MB, max_diff={max_diff}")


def export_stereo_ftl(ckpt_path: Path, out_path: Path) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # Prefer EMA weights for inference when available
    raw_sd = ckpt.get("ema") or ckpt.get("model") or ckpt.get("state_dict") or ckpt
    sd = _strip_prefix(raw_sd)

    model = StereoFTL3D(backbone_type="cspnext_l")
    model.load_state_dict(sd, strict=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(out_path))

    reloaded = load_file(str(out_path), device="cpu")
    assert set(reloaded.keys()) == set(sd.keys())
    max_diff = max(float((reloaded[k] - sd[k]).abs().max()) for k in sd)
    assert max_diff == 0.0, f"Weight diff mismatch for {out_path}: {max_diff}"
    print(f"Exported {out_path.name}: {len(sd)} tensors, {out_path.stat().st_size / 1e6:.2f} MB, max_diff={max_diff}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Orion PyTorch checkpoints to stripped safetensors.")
    parser.add_argument("--rtmdet-s", type=Path, help="Path to RTMDet-s checkpoint (.pt).")
    parser.add_argument("--rtmdet-tiny", type=Path, help="Path to RTMDet-tiny checkpoint (.pt).")
    parser.add_argument("--stereo-ftl", type=Path, help="Path to StereoFTL3D checkpoint (.pt).")
    parser.add_argument("--out", type=Path, default=Path("weights"), help="Output directory for .safetensors files.")
    args = parser.parse_args()

    if args.rtmdet_s:
        export_rtmdet(args.rtmdet_s, "s", args.out / str(VARIANT_CONFIGS["orion-s"]["det_file"]))
    if args.rtmdet_tiny:
        export_rtmdet(args.rtmdet_tiny, "tiny", args.out / str(VARIANT_CONFIGS["orion-tiny"]["det_file"]))
    if args.stereo_ftl:
        export_stereo_ftl(args.stereo_ftl, args.out / str(VARIANT_CONFIGS["orion-s"]["pose_file"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
