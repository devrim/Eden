"""Wuji Hand 2 poses shared by the hand's tests and the retargeting tests that close it."""

# wuji-sim v2026.11.23 ``wuji_sim/scene.py`` ``_FIST``, per joint without the side prefix: the pose wuji-sim's tests
# close the hand into, on a straight path from the open hand that upstream keeps free of self-contact.
WUJI_SIM_FIST = {
    "thumb_cmc_flex": 0.625, "thumb_cmc_abd": -1.0, "thumb_mcp": 1.085, "thumb_ip": 1.085,
    "index_finger_mcp_flex": 1.3, "index_finger_mcp_abd": -0.15, "index_finger_pip": 1.9, "index_finger_dip": 1.1,
    "middle_finger_mcp_flex": 1.3, "middle_finger_mcp_abd": 0.0, "middle_finger_pip": 1.9, "middle_finger_dip": 1.1,
    "ring_finger_mcp_flex": 1.3, "ring_finger_mcp_abd": 0.075, "ring_finger_pip": 1.9, "ring_finger_dip": 1.1,
    "pinky_mcp_flex": 1.3, "pinky_mcp_abd": 0.15, "pinky_pip": 1.9, "pinky_dip": 1.1,
}  # fmt: skip
