"""Constants, 21-joint OpenPose/MANO skeleton topology, and calibrated Orion-S defaults."""

from __future__ import annotations

JOINT_NAMES = (
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "little_mcp",
    "little_pip",
    "little_dip",
    "little_tip",
)

# Parent index per joint along the kinematic chain (-1 for wrist).
HAND_PARENTS = (
    -1,
    0, 1, 2, 3,
    0, 5, 6, 7,
    0, 9, 10, 11,
    0, 13, 14, 15,
    0, 17, 18, 19,
)

# Child index toward each fingertip (-1 for fingertips; wrist points to middle MCP).
HAND_CHILDREN = (
    9,
    2, 3, 4, -1,
    6, 7, 8, -1,
    10, 11, 12, -1,
    14, 15, 16, -1,
    18, 19, 20, -1,
)

# 20 kinematic bones (parent, child) for skeleton rendering.
HAND_EDGES = tuple((HAND_PARENTS[j], j) for j in range(1, 21))

# Five finger color groups (thumb..little) in BGR for OpenCV drawing.
FINGER_COLORS_BGR = (
    (180, 210, 255),  # thumb
    (216, 208, 63),   # index
    (194, 208, 63),   # middle
    (160, 190, 95),   # ring
    (130, 165, 220),  # little
)

# Tight whole-hand detector box -> padded crop transform matching the 32M Stereo-FTL
# training distribution (~15% width, ~12% height expansion).
BOX_EXPAND_SW = 1.1523574
BOX_EXPAND_SH = 1.1193748
BOX_EXPAND_DX = -0.00785525
BOX_EXPAND_DY = -0.03276712

# Supported public release variants and A4-validation-calibrated thresholds.
VARIANT_CONFIGS = {
    "orion-s": {
        "det_arch": "s",
        "det_file": "orion_s_det_rtmdet_s.safetensors",
        "pose_file": "orion_32m_stereo_ftl.safetensors",
        "op_thr": 0.40,
        "pair_min": 0.35,
        "border_thr": 0.43,
        "interior_thr": 0.55,
    },
    "orion-tiny": {
        "det_arch": "tiny",
        "det_file": "orion_tiny_det_rtmdet_tiny.safetensors",
        "pose_file": "orion_32m_stereo_ftl.safetensors",
        "op_thr": 0.42,
        "pair_min": 0.35,
        "border_thr": 0.45,
        "interior_thr": 0.55,
    },
}

DEFAULT_HF_REPO = "abundancerobots/orion"
