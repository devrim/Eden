"""Wuji Hand 2 (hand2_2) dexterous hand configurations, left and right, with and without the cover.

The current revision of the Wuji Hand 2, and the model Wuji's ``wuji-sim`` simulates: twenty DOFs (5 fingers x
4), declared in the SDK's finger-major joint order.

``WujiHand2_2_*`` is the hand with its cover: 21 rigid cover pieces, each fixed to one link (palm pads on the wrist,
a pad on the thumb's and each finger's first link, sleeves on the thumb's middle segment and each finger's proximal
and middle segments), with their own collision meshes and 95.8 g in all (0.7836 kg with the hand), from Wuji's
weighing data. Upstream models no deformation, and its cover masses are not measurements of an assembled hand.
``WujiHand2_2Skeleton_*`` is the bare hand (0.6878 kg): the finger hardware, the palm and the fingertip sensor pads.

Both load upstream's MJCF, not its URDF, for its contact excludes, which a URDF cannot carry. On the bare hand they
are the 15 pairs that overlap by assembly. With the cover they are 344: 334 pair a cover piece or a fingertip sensor
pad with another part of the hand, and 237 of the 344 are more than 2 mm apart at the zero pose, so upstream lets the
cover pass through what it can reach and the hand's self-contact is mostly between its bare links, under the cover.
From the URDF, Genesis keeps every pair, and the covered hand self-collides within the first fifth of the way into
wuji-sim's fist pose. Assets (MJCF, URDF + STL meshes, MIT-licensed) live under
``hands/wuji_hand2_2`` in the ``Kashu7100/eden_assets`` dataset, converted from ``wuji-technology/wuji-description``
``hand2/hand2_2/body``: the bare hand from v2026.11.18, the release ``wuji-sim`` v2026.11.23 pins (unchanged in
v2026.11.26), and the cover from v2026.11.26, which replaced its provisional cover masses. Eden's MJCF wraps upstream's
fingertip and IMU sites in empty bodies of the same names, which Genesis keeps as links.

The model is rooted at the wrist adapter plate (``{r,l}_mount``): the root pose getters and ``default_root_pos``
refer to the plate, and ``{r,l}_wrist`` stays a link (an MJCF keeps every body), so lookups written against the
wrist still resolve. ``with_mount=False`` drops the plate at load and roots the hand at ``{r,l}_wrist``, which is
where a hand used on its own (a fixed hand over a task, a glove-driven hand) wants its root.

Like every Eden hand, the presets default to a free base, so a composite rig welds them to an arm or a humanoid
wrist. Upstream's MJCF has no free joint: :meth:`_WujiHand2_2.resolve_runtime_file` gives the root body one at load
for a free base and none for ``is_fixed_base=True``, and ``file`` stays upstream's either way.

The joint dynamics are wuji-sim's (``wuji_sim/model_overrides.toml`` and ``profiles/mujoco.toml``): per-joint
armature, the torque limit of a 1.5 A current through each motor's torque constant, and zero joint friction and
damping, which wuji-sim leaves unidentified. The gains are wuji-mjlab's pen-spin operating point, which wuji-sim's
pen-spin example also runs this model at. They replace the MJCF's own armature and position-actuator gains.
"""

from functools import partial
from typing import ClassVar

from eden.options.actuators import (
    ActuatorSpecOptions,
    WujiHand2Actuator,
    WujiHand2Finger,
    WujiHand2Flex,
    WujiHand2Pinky,
    WujiHand2PinkyFlex,
    WujiHand2ThumbAbd,
    WujiHand2ThumbIp,
    WujiHand2ThumbMcp,
)
from eden.options.catalog import ROBOT_REGISTRY
from eden.options.entities import MetadataOptions, RobotOptions
from eden.options.objects.mjcf_transforms import (
    add_freejoint_to_root_body,
    clone_collision_geoms_for_rendering,
    materialize_xml,
    remove_freejoint_from_root_body,
    root_at_child_body,
)


# The pen-spin operating point from wuji-mjlab v2026.10.22 ``pen_spin/config/wuji_hand2/hand2_constants.py``,
# per joint pattern: the motor, and the firmware MIT kd by joint position within the finger. Every joint runs
# at MIT kp 3.0 and a 1.5 A current limit.
_PEN_SPIN_MOTORS: dict[str, tuple[type[WujiHand2Actuator], float]] = {
    ".*_thumb_cmc_flex": (WujiHand2Flex, 0.075),
    ".*_thumb_cmc_abd": (WujiHand2ThumbAbd, 0.07),
    ".*_thumb_mcp": (WujiHand2ThumbMcp, 0.05),
    ".*_thumb_ip": (WujiHand2ThumbIp, 0.05),
    ".*_(index|middle|ring)_finger_mcp_flex": (WujiHand2Flex, 0.075),
    ".*_(index|middle|ring)_finger_mcp_abd": (WujiHand2Finger, 0.07),
    ".*_(index|middle|ring)_finger_(pip|dip)": (WujiHand2Finger, 0.05),
    ".*_pinky_mcp_flex": (WujiHand2PinkyFlex, 0.075),
    ".*_pinky_mcp_abd": (WujiHand2Pinky, 0.07),
    ".*_pinky_(pip|dip)": (WujiHand2Pinky, 0.05),
}
_MIT_KP = 3.0
_CURRENT_LIMIT_A = 1.5

# Finger-major, thumb first: the SDK's joint order, and upstream's ``WUJI_HAND2_TASK_NAMES``.
_JOINTS = tuple(
    f"{finger}_{joint}"
    for finger, joints in (
        ("thumb", ("cmc_flex", "cmc_abd", "mcp", "ip")),
        ("index_finger", ("mcp_flex", "mcp_abd", "pip", "dip")),
        ("middle_finger", ("mcp_flex", "mcp_abd", "pip", "dip")),
        ("ring_finger", ("mcp_flex", "mcp_abd", "pip", "dip")),
        ("pinky", ("mcp_flex", "mcp_abd", "pip", "dip")),
    )
    for joint in joints
)
_TIPS = ("thumb_tip", "index_finger_tip", "middle_finger_tip", "ring_finger_tip", "pinky_tip")

# Joint armature [kg*m^2] from wuji-sim v2026.11.23 ``wuji_sim/model_overrides.toml`` (source "estimate"; the left
# and right hands use the same values). They are the per-joint values the ``WujiHand2*`` motor specs average.
_ARMATURE = {
    "thumb_cmc_flex": 0.0001457162066834878,
    "thumb_cmc_abd": 0.00013663892981144644,
    "thumb_mcp": 0.00012735528418833324,
    "thumb_ip": 8.768902139971928e-05,
    "index_finger_mcp_flex": 0.00011304740105532539,
    "index_finger_mcp_abd": 5.1271605241470905e-05,
    "index_finger_pip": 4.843782959990254e-05,
    "index_finger_dip": 7.906192627320932e-05,
    "middle_finger_mcp_flex": 0.00020110478286346846,
    "middle_finger_mcp_abd": 7.106655434321573e-05,
    "middle_finger_pip": 6.05474605842666e-05,
    "middle_finger_dip": 5.659271669130923e-05,
    "ring_finger_mcp_flex": 0.00013938973043403448,
    "ring_finger_mcp_abd": 3.544107855351169e-05,
    "ring_finger_pip": 5.233973575843903e-05,
    "ring_finger_dip": 6.0479482928204684e-05,
    "pinky_mcp_flex": 9.70625901007757e-05,
    "pinky_mcp_abd": 3.8260542056944675e-05,
    "pinky_pip": 4.664456024117704e-05,
    "pinky_dip": 4.74377771614785e-05,
}


class _WujiHand2_2(RobotOptions):
    dofs_spec: ClassVar[dict[str, type[ActuatorSpecOptions]]] = {p: m for p, (m, _) in _PEN_SPIN_MOTORS.items()}

    # The current the force limits below are set at. ``WujiHandDeployment`` programs the force limits themselves as
    # MIT_V2's torque limit.
    current_limit_a: ClassVar[float] = _CURRENT_LIMIT_A

    # ``resolve_runtime_file`` writes ``is_fixed_base`` into the root body of whatever MJCF ``file`` names.
    mjcf_follows_is_fixed_base: ClassVar[bool] = True

    # Whether the model keeps the wrist adapter plate (``{r,l}_mount``, 69 g) as its root, the flange a rig welds to
    # an arm. False drops it at load and roots the hand at ``{r,l}_wrist``, with the root pose and
    # ``default_root_pos`` referring to the wrist, the frame the Wuji Glove reports its skeleton in.
    with_mount: bool = True

    default_dofs_pos: dict[str, float] = {"*": 0.0}

    default_dofs_kp: dict[str, float] = {p: m.JOINT_GAIN(_MIT_KP) for p, (m, _) in _PEN_SPIN_MOTORS.items()}
    default_dofs_kd: dict[str, float] = {p: m.JOINT_GAIN(kd) for p, (m, kd) in _PEN_SPIN_MOTORS.items()}
    # wuji-sim's ``joint_torque_limit``, "1.5 A current limit x torque constant", from the torque constants
    # themselves: wuji-sim's table agrees to its 1e-3 N*m except at thumb IP (0.200 there, 1.5 x 0.1329 = 0.19935).
    default_dofs_force_limits: dict[str, float] = {
        p: m.TORQUE_CONSTANT * _CURRENT_LIMIT_A for p, (m, _) in _PEN_SPIN_MOTORS.items()
    }

    # Per joint, so they replace the motor specs' means (armature and friction loss).
    default_dofs_armature: dict[str, float] = {f".*_{joint}": value for joint, value in _ARMATURE.items()}
    default_dofs_frictionloss: dict[str, float] = {"*": 0.0}
    default_dofs_damping: dict[str, float] = {"*": 0.0}

    def resolve_runtime_file(self) -> str:
        """``file`` as Genesis should load it: the root from ``with_mount``, the base from ``is_fixed_base``, and each
        surface drawn once.

        Without the mount, the plate's body goes and ``{r,l}_wrist`` becomes the root. Genesis has no ``fixed``
        switch for MJCF, so a free base (the default) puts a free joint on the root body and a fixed one removes any.
        The MJCF pairs each visual geom with a group-2 collision geom of the same mesh, and Genesis draws a collision
        geom of group 0-2 as a visual geom too, so each of those moves to group 3, where it still collides and is not
        drawn. ``groups=()``: no visual copies are made, as none is missing.
        """
        return materialize_xml(
            self.file,
            transforms=(
                partial(clone_collision_geoms_for_rendering, groups=()),
                *(() if self.with_mount else (root_at_child_body,)),
                remove_freejoint_from_root_body if self.is_fixed_base else add_freejoint_to_root_body,
            ),
            registry=self.registry,
            dataset=self.dataset,
            local_dir=self.resolve_local_dir(),
        )


@ROBOT_REGISTRY.register(name="wuji_hand2_2_r")
class WujiHand2_2_R(_WujiHand2_2):
    file: str = "hands/wuji_hand2_2/wuji_hand2_2_right_with_cover.xml"

    # The fingers extend along the model's -Z and the palm normal is +Y, so the hand spawns fingers-up, palm-forward.
    up: tuple[int, int, int] = (0, 0, -1)
    front: tuple[int, int, int] = (0, 1, 0)

    dofs_name: list[str] = [f"r_{joint}" for joint in _JOINTS]

    # No ``links_to_keep``: Genesis merges fixed links only when it loads a URDF, so ``r_wrist``, the IMU frame and
    # the tips (empty bodies in Eden's MJCF) stay links.

    metadata: ClassVar[MetadataOptions] = MetadataOptions(
        side="right",
        # NOTE: the order of ``target_hand_links`` matches the order of ``mano_hand_idx``.
        target_hand_links=[f"r_{tip}" for tip in _TIPS],
        mano_hand_idx=[16, 17, 18, 19, 20],
    )


@ROBOT_REGISTRY.register(name="wuji_hand2_2_l")
class WujiHand2_2_L(_WujiHand2_2):
    file: str = "hands/wuji_hand2_2/wuji_hand2_2_left_with_cover.xml"

    # The left hand mirrors the right about the palm plane: the palm normal flips to -Y.
    up: tuple[int, int, int] = (0, 0, -1)
    front: tuple[int, int, int] = (0, -1, 0)

    dofs_name: list[str] = [f"l_{joint}" for joint in _JOINTS]

    metadata: ClassVar[MetadataOptions] = MetadataOptions(
        side="left",
        # NOTE: the order of ``target_hand_links`` matches the order of ``mano_hand_idx``.
        target_hand_links=[f"l_{tip}" for tip in _TIPS],
        mano_hand_idx=[16, 17, 18, 19, 20],
    )


# --- bare (skeleton) variants ------------------------------------------------ #


@ROBOT_REGISTRY.register(name="wuji_hand2_2_skeleton_r")
class WujiHand2_2Skeleton_R(WujiHand2_2_R):
    file: str = "hands/wuji_hand2_2/wuji_hand2_2_right.xml"


@ROBOT_REGISTRY.register(name="wuji_hand2_2_skeleton_l")
class WujiHand2_2Skeleton_L(WujiHand2_2_L):
    file: str = "hands/wuji_hand2_2/wuji_hand2_2_left.xml"
