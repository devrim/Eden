# Portions Copyright 2025 Sharpa Group. Derived from sharpa-robotics/sharpa-tacmap
# (https://github.com/sharpa-robotics/sharpa-tacmap) and ExcitedButter/String
# (String_World/Tactile/mujoco/tacmap.py), licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Modified by the Eden authors for GPU-batched
# Quadrants execution on Genesis's shared RaycastContext.
"""Vision-based tactile deformation map sensor (Sharpa Tacmap VBTS).

Computes per-pixel penetration depth maps over a sensing surface (such as Sharpa Wave's 240x240
fingertip elastomer grids) by casting one ray per valid sensor pixel from the pad surface along its
inward normal against the scene's collision meshes, verifying inside/outside membership with the
two-pass reverse-ray check of Su et al. (arXiv:2602.21625), quantizing penetration depth to
``uint8`` (5 um/level below 0.5 mm, 30 um/level above), and applying a separable 9x9 Gaussian blur.

Provenance
----------
Sensor model, nonlinear quantization, and 9x9 Gaussian blur match ``sharpa-robotics/sharpa-tacmap``
(``tacmap_sensor/sharpa_tacmap_vbts.py``, Apache-2.0) and its NumPy/MuJoCo reference port in
``ExcitedButter/String`` (``String_World/Tactile/mujoco/tacmap.py``).

Deviations from upstream:

- Ray casting runs GPU-batched across all parallel environments and sensors inside Quadrants on
  Genesis's shared :class:`~genesis.engine.sensors.raycaster.RaycastContext` collision BVH rather
  than per-frame CPU/NumPy loops.
- Each ``(env, sensor)`` runs a world-space AABB broadphase against active, non-filtered collision
  geoms, then evaluates both the forward ray and the two-pass reverse-ray inside test directly on
  each overlapping geom's bottom-level BVH (taking the deepest valid penetration). Testing Pass 2 on
  the candidate geom's own BVH prevents false positives from objects behind the fingertip and
  prevents non-penetrating nearby geoms from occluding a penetrating geom.
- The Pass 2 backoff is ``min(cpd_eps, 0.5 * t1)`` and requires ``t_back >= (t1 - backoff) - eps``
  so ultra-thin meshes (< 0.1 mm) remain inside the hit geom and grazing front-face re-hits between
  ``q_local`` and ``o_local`` cannot pass the inside test.
- Sharpa's ``4F`` and ``TH`` 240x240 sensor maps are fetched on demand from Hugging Face (or loaded
  from a local directory / explicit ``.npy`` paths) instead of being committed as binary files in
  the repository. Inline ``points``/``normals`` grids are also accepted for custom pads and offline
  tests.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, Literal

import genesis as gs
import genesis.utils.geom as gu
import numpy as np
import quadrants as qd
import torch
import torch.nn.functional as F
from genesis.engine.bvh import PackedInstances, func_aabb_intersects_aabb, func_bvh_traverse
from genesis.engine.render_context import LinkKey, Points, Shape
from genesis.engine.sensors.base_sensor import (
    FieldSpec,
    RigidSensorArrayMixin,
    RigidSensorMixin,
    Sensor,
    SensorArray,
    SensorAttachmentInfo,
    func_sensor_link_pose,
)
from genesis.engine.sensors.contact_force import ContactFilterArrayMixin
from genesis.engine.sensors.raycaster import RaycastContext
from genesis.engine.solvers.rigid.data import DynState
from genesis.engine.state_change import StateChange
from genesis.options.sensors.options import ContactFilterOptionsMixin
from genesis.typing import NonNegativeFloat, PositiveFloat, PositiveInt
from genesis.utils.misc import indices_to_mask, qd_to_torch
from genesis.utils.raycast_qd import RaycastTarget, ray_projection
from pydantic import BeforeValidator, StrictBool

import eden as en
from eden.engine._surface import require_members
from eden.options.entities import DEFAULT_ASSET_DATASET, DEFAULT_ASSET_REGISTRY
from eden.options.sensors import SensorOptions
from eden.utils.assets import get_asset_path
from eden.utils.misc import resolve_local_dir

require_members(
    __name__,
    {
        Sensor: ("entity", "options"),
        SensorArray: ("_get_field_specs", "_update_cache", "_update_markers", "build", "reset", "destroy"),
        RigidSensorMixin: ("set_pos_offset", "set_quat_offset", "link_idx"),
        RigidSensorArrayMixin: ("build",),
        ContactFilterArrayMixin: ("build",),
        RaycastContext: ("activate", "collision_target"),
        RaycastTarget: ("update", "func_cast"),
        PackedInstances: ("trees_root_idx", "trees_leaf_offset", "instances_tree_idx", "instances_leaf_base", "tree"),
    },
)

#: Default Sharpa Wave 240x240 map paths inside the Hub asset dataset (mm in the elastomer link frame).
SHARPA_TACMAP_PRESETS: dict[str, tuple[str, str]] = {
    "4F": (
        "hands/sharpa_hand/tacmap/tactileSensor_map_4F_point_origin.npy",
        "hands/sharpa_hand/tacmap/tactileSensor_map_4F_normal_origin.npy",
    ),
    "TH": (
        "hands/sharpa_hand/tacmap/tactileSensor_map_TH_point.npy",
        "hands/sharpa_hand/tacmap/tactileSensor_map_TH_normal.npy",
    ),
}

#: Fixed rotation (deg, XYZ roll-pitch-yaw) from Sharpa ``*_DP`` to ``*_elastomer`` in both left and right URDFs.
SHARPA_DP_TO_ELASTOMER_EULER: tuple[float, float, float] = (90.0, -90.0, 0.0)

#: Five fingertip names on a Sharpa Wave hand, in thumb-to-pinky order.
SHARPA_FINGERS: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")

# Maximum overlapping candidate collision geoms tracked per (env, sensor) per step.
_MAX_CAND_GEOMS = 64

# Cached 1-D Gaussian kernels keyed by (kernel_size, sigma, device).
_GAUSSIAN_KERNEL_CACHE: dict[tuple[int, float, torch.device], torch.Tensor] = {}


def _coerce_grid3d(value: Any) -> Any:
    """Normalize an array-like ``(H, W, 3)`` grid to nested float tuples for JSON-safe Pydantic storage."""
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(
            f"Tacmap inline points/normals must have shape (H, W, 3) with H >= 1 and W >= 1; got shape {arr.shape}."
        )
    if not np.isfinite(arr).all():
        raise ValueError("Tacmap inline points/normals contain NaN or Inf values.")
    return tuple(tuple((float(v[0]), float(v[1]), float(v[2])) for v in row) for row in arr)


Grid3DInput = Annotated[
    tuple[tuple[tuple[float, float, float], ...], ...],
    BeforeValidator(_coerce_grid3d),
]


# ==================================== Quantization & Gaussian blur ====================================


def deform_quantize(depth_m: torch.Tensor) -> torch.Tensor:
    """Quantize penetration depth (meters) to Sharpa's nonlinear ``uint8`` deform levels.

    Matches ``sharpa-tacmap``'s ``torch_jit_utils.deform_quantize``:
    - below 0.5 mm: 1 level per 0.005 mm (levels 0..99)
    - at or above 0.5 mm: 1 level per 0.030 mm (levels 100..255, saturating at 5.15 mm)

    Parameters
    ----------
    depth_m : torch.Tensor
        Non-negative penetration depth in meters (any shape, float).

    Returns
    -------
    torch.Tensor
        Quantized ``torch.uint8`` tensor with the same shape as ``depth_m``.
    """
    d_mm = depth_m.to(torch.float32) * 1000.0
    q = torch.where(d_mm < 0.5, d_mm / 5e-3, (d_mm - 0.5) / 3e-2 + 100.0)
    return q.clamp(0.0, 255.0).to(torch.uint8)


def deform_dequantize(level: torch.Tensor) -> torch.Tensor:
    """Invert :func:`deform_quantize` to penetration depth (meters) at the lower edge of each level.

    Parameters
    ----------
    level : torch.Tensor
        Quantized deform map (``uint8`` or numeric tensor, any shape).

    Returns
    -------
    torch.Tensor
        Penetration depth in meters (``torch.float32``), same shape as ``level``.
    """
    q = level.to(torch.float32)
    return torch.where(q < 100.0, q * 5e-3, (q - 100.0) * 3e-2 + 0.5) * 1e-3


def _gaussian_kernel_1d(kernel_size: int, sigma: float, device: torch.device) -> torch.Tensor:
    key = (kernel_size, float(sigma), device)
    kernel = _GAUSSIAN_KERNEL_CACHE.get(key)
    if kernel is None:
        half = kernel_size // 2
        coords = torch.arange(-half, half + 1, dtype=torch.float32, device=device)
        k = torch.exp(-0.5 * (coords / float(sigma)) ** 2)
        kernel = k / k.sum()
        _GAUSSIAN_KERNEL_CACHE[key] = kernel
    return kernel


def blur_deform_map(img_u8: torch.Tensor, kernel_size: int = 9, sigma: float = 1.5) -> torch.Tensor:
    """Apply Sharpa's separable Gaussian blur to a ``uint8`` deform map and round back to ``uint8``.

    Matches ``torchvision.transforms.GaussianBlur(kernel_size=9, sigma=1.5)`` and
    ``scipy.ndimage.correlate1d(..., mode="mirror")`` (reflect padding without repeating edge pixels).

    Parameters
    ----------
    img_u8 : torch.Tensor
        Deform map tensor of shape ``(..., H, W)`` and dtype ``torch.uint8`` (or numeric).
    kernel_size : int, optional
        Odd positive kernel width in pixels. Default ``9``.
    sigma : float, optional
        Positive Gaussian standard deviation in pixels. Default ``1.5``.

    Returns
    -------
    torch.Tensor
        Blurred ``torch.uint8`` tensor with the same shape as ``img_u8``.
    """
    if img_u8.ndim < 2:
        raise ValueError(
            f"blur_deform_map expects a tensor with at least 2 dimensions (..., H, W); got {img_u8.shape}."
        )
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"blur_deform_map kernel_size must be an odd positive integer; got {kernel_size}.")
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"blur_deform_map sigma must be finite and positive; got {sigma}.")
    if kernel_size == 1:
        return img_u8.to(torch.uint8)
    orig_shape = img_u8.shape
    h, w = orig_shape[-2], orig_shape[-1]
    pad = kernel_size // 2
    x = img_u8.to(torch.float32).reshape(-1, 1, h, w)
    k = _gaussian_kernel_1d(kernel_size, sigma, x.device)
    # PyTorch's reflect padding requires pad < dim; fall back to replicate on tiny synthetic test grids.
    pad_mode = "reflect" if min(h, w) > pad else "replicate"
    x = F.pad(x, (pad, pad, pad, pad), mode=pad_mode)
    x = F.conv2d(x, k.view(1, 1, 1, kernel_size))
    x = F.conv2d(x, k.view(1, 1, kernel_size, 1))
    return torch.round(x).clamp(0.0, 255.0).to(torch.uint8).reshape(orig_shape)


# ==================================== Map loading & validation ====================================


def load_tacmap_files(
    points_path: str,
    normals_path: str,
    *,
    units: Literal["mm", "m"] = "mm",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a ``(H, W, 3)`` point/normal sensor map pair from ``.npy`` files.

    Parameters
    ----------
    points_path : str
        Path to ``.npy`` array of pixel surface origins, shape ``(H, W, 3)``.
    normals_path : str
        Path to ``.npy`` array of outward surface normals, shape ``(H, W, 3)``.
    units : {'mm', 'm'}, optional
        Units of ``points_path``. Sharpa's distributed maps are in millimeters (``'mm'``).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(points_m, normals_unit, valid_mask)`` with shapes ``(H, W, 3)``, ``(H, W, 3)``, ``(H, W)``.
    """
    for label, path in (("points_path", points_path), ("normals_path", normals_path)):
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Tacmap {label} does not exist: {path!r}.\n"
                "Fix: pass existing .npy files via points_path=/normals_path=, or point map_dir= at a directory "
                "containing Sharpa's tactileSensor_map_*.npy files."
            )
    points = np.load(points_path)
    normals = np.load(normals_path)
    scale = 1e-3 if units == "mm" else 1.0
    return _prepare_map_arrays(points, normals, scale=scale)


def _prepare_map_arrays(
    points: np.ndarray,
    normals: np.ndarray,
    *,
    scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and normalize ``(H, W, 3)`` sensor map arrays into meters and unit outward normals."""
    pts = np.asarray(points, dtype=np.float64) * scale
    nrm = np.asarray(normals, dtype=np.float64).copy()
    if pts.ndim != 3 or pts.shape[2] != 3 or pts.shape[0] < 1 or pts.shape[1] < 1:
        raise ValueError(f"Tacmap points must have shape (H, W, 3); got {pts.shape}.")
    if nrm.shape != pts.shape:
        raise ValueError(f"Tacmap normals shape {nrm.shape} does not match points shape {pts.shape}.")
    if not np.isfinite(pts).all() or not np.isfinite(nrm).all():
        raise ValueError("Tacmap points and normals must contain only finite values.")

    norm_len = np.linalg.norm(nrm, axis=-1)
    # Match sharpa-tacmap's validity mask: active pixels carry near-unit outward normals (||n|| > 0.5).
    # On Sharpa's 240x240 maps, masked border pixels have both P == 0 and N == 0.
    valid = norm_len > 0.5
    if not valid.any():
        raise ValueError(
            "Tacmap sensor map has zero valid pixels (every normal has length <= 0.5). "
            "Provide outward unit normals with ||n|| > 0.5 on active pixels."
        )
    nrm[valid] /= norm_len[valid, None]
    nrm[~valid] = 0.0
    pts[~valid] = 0.0
    return pts.astype(np.float32), nrm.astype(np.float32), valid


# ==================================== Quadrants GPU kernels ====================================


@qd.kernel(fastcache=True)
def _kernel_tacmap_broadphase(
    attachment_info: SensorAttachmentInfo,
    sensor_local_aabb_min: qd.types.ndarray(),
    sensor_local_aabb_max: qd.types.ndarray(),
    sensor_geom_allowed: qd.types.ndarray(),
    geom_aabbs_min: qd.types.ndarray(),
    geom_aabbs_max: qd.types.ndarray(),
    meshes_is_active: qd.types.ndarray(),
    sensor_cand_geoms: qd.types.ndarray(),
    sensor_n_cand_geoms: qd.types.ndarray(),
    overflow_flag: qd.types.ndarray(),
    dyn_state: DynState,
    eps: float,
    has_is_active: qd.template(),
):
    """Per-(env, sensor) AABB broadphase collecting active allowed collision geoms overlapping the pad."""
    n_envs = sensor_n_cand_geoms.shape[0]
    n_sensors = sensor_n_cand_geoms.shape[1]
    n_geoms = sensor_geom_allowed.shape[1]
    max_cand = sensor_cand_geoms.shape[2]
    slack = qd.Vector([eps, eps, eps], dt=gs.qd_float)

    for i_b, i_s in qd.ndrange(n_envs, n_sensors):
        link_pos, link_quat = func_sensor_link_pose(attachment_info.links_idx[i_s], i_b, dyn_state.links)
        off_pos = attachment_info.offsets_pos[i_s, i_b]
        off_quat = attachment_info.offsets_quat[i_s, i_b]
        s_pos = link_pos + gu.qd_transform_by_quat(off_pos, link_quat)
        s_quat = gu.qd_transform_quat_by_quat(off_quat, link_quat)

        loc_min = qd.Vector(
            [sensor_local_aabb_min[i_s, 0], sensor_local_aabb_min[i_s, 1], sensor_local_aabb_min[i_s, 2]]
        )
        loc_max = qd.Vector(
            [sensor_local_aabb_max[i_s, 0], sensor_local_aabb_max[i_s, 1], sensor_local_aabb_max[i_s, 2]]
        )
        w_min, w_max = gu.qd_transform_aabb(loc_min, loc_max, trans=s_pos, quat=s_quat)
        w_min = w_min - slack
        w_max = w_max + slack

        count = gs.qd_int(0)
        for i_k in range(n_geoms):
            if sensor_geom_allowed[i_s, i_k] != 0:
                is_active = True
                if qd.static(has_is_active):
                    is_active = meshes_is_active[i_k, i_b]
                if is_active:
                    g_min = geom_aabbs_min[i_b, i_k]
                    g_max = geom_aabbs_max[i_b, i_k]
                    if func_aabb_intersects_aabb(w_min, w_max, g_min, g_max):
                        if count < max_cand:
                            sensor_cand_geoms[i_b, i_s, count] = i_k
                            count = count + 1
                        else:
                            overflow_flag[0] = 1
        sensor_n_cand_geoms[i_b, i_s] = count


@qd.kernel
def _kernel_tacmap_cast(
    ray_sensor_idx: qd.types.ndarray(),
    ray_pixel_col: qd.types.ndarray(),
    ray_starts_local: qd.types.ndarray(),
    ray_dirs_local: qd.types.ndarray(),
    attachment_info: SensorAttachmentInfo,
    sensor_max_distance: qd.types.ndarray(),
    sensor_back_distance: qd.types.ndarray(),
    sensor_cpd_eps: qd.types.ndarray(),
    sensor_cand_geoms: qd.types.ndarray(),
    sensor_n_cand_geoms: qd.types.ndarray(),
    depth_out: qd.types.ndarray(),
    dyn_state: DynState,
    target: qd.template(),
    eps: float,
    is_env_first: qd.template(),
):
    """Two-pass Tacmap penetration depth raycast across all valid sensor pixels and environments.

    For each overlapping candidate geom ``i_k``:
    1. Reject pixels whose world ray origin lies outside ``i_k``'s world AABB.
    2. Cast forward ray ``(O, U)`` in ``i_k``'s local frame against ``i_k``'s bottom-level BVH up to ``max_distance``.
    3. On a hit at ``t1``, cast reverse ray ``(O + (t1 - backoff) * U, -U)`` against the *same* geom's BVH up to
       ``back_distance``. A reverse hit strictly behind ``O`` (``t_back >= (t1 - backoff) - eps``) confirms ``O`` lies
       inside the closed geom and records ``t1``.
    4. Keep the maximum verified depth across all overlapping candidate geoms.
    """
    n_rays = ray_starts_local.shape[0]
    n_envs = depth_out.shape[0] if qd.static(is_env_first) else depth_out.shape[1]

    for i_flat in range(n_rays * n_envs):
        # Match memory layout: env-outer on CPU (contiguous pixels), env-inner on GPU (coalesced warp writes & trees).
        i_b = i_flat // n_rays if qd.static(is_env_first) else i_flat % n_envs
        i_p = i_flat % n_rays if qd.static(is_env_first) else i_flat // n_envs
        i_s = ray_sensor_idx[i_p]
        out_col = ray_pixel_col[i_p]
        n_cand = sensor_n_cand_geoms[i_b, i_s]

        max_depth = gs.qd_float(0.0)
        if n_cand > 0:
            link_pos, link_quat = func_sensor_link_pose(attachment_info.links_idx[i_s], i_b, dyn_state.links)
            off_pos = attachment_info.offsets_pos[i_s, i_b]
            off_quat = attachment_info.offsets_quat[i_s, i_b]
            s_pos = link_pos + gu.qd_transform_by_quat(off_pos, link_quat)
            s_quat = gu.qd_transform_quat_by_quat(off_quat, link_quat)

            p_loc = qd.Vector([ray_starts_local[i_p, 0], ray_starts_local[i_p, 1], ray_starts_local[i_p, 2]])
            d_loc = qd.Vector([ray_dirs_local[i_p, 0], ray_dirs_local[i_p, 1], ray_dirs_local[i_p, 2]])
            ray_start = gu.qd_transform_by_trans_quat(p_loc, s_pos, s_quat)
            ray_dir = gu.qd_normalize(gu.qd_transform_by_quat(d_loc, s_quat), eps)

            max_dist = sensor_max_distance[i_s]
            back_dist = sensor_back_distance[i_s]
            cpd_eps = sensor_cpd_eps[i_s]

            for i_c in range(n_cand):
                i_k = sensor_cand_geoms[i_b, i_s, i_c]
                g_min = target.bvh_state.leaves.aabbs_min[i_b, i_k]
                g_max = target.bvh_state.leaves.aabbs_max[i_b, i_k]
                # A ray starting outside a closed geom's world AABB cannot start inside that geom.
                in_box = (
                    ray_start[0] >= g_min[0] - eps
                    and ray_start[0] <= g_max[0] + eps
                    and ray_start[1] >= g_min[1] - eps
                    and ray_start[1] <= g_max[1] + eps
                    and ray_start[2] >= g_min[2] - eps
                    and ray_start[2] <= g_max[2] + eps
                )
                if in_box:
                    i_tree = target.meshes.instances_tree_idx[i_k]
                    if i_tree >= 0:
                        g_pos = target.poses.pos[i_k, i_b]
                        g_quat = target.poses.quat[i_k, i_b]
                        o_local = gu.qd_inv_transform_by_trans_quat(ray_start, g_pos, g_quat)
                        u_local = gu.qd_inv_transform_by_quat(ray_dir, g_quat)
                        axes_fwd, shear_fwd, is_valid_fwd = ray_projection(u_local, eps)
                        if is_valid_fwd:
                            i_node_root = target.meshes.trees_root_idx[i_tree]
                            leaf_offset = target.meshes.trees_leaf_offset[i_tree]
                            leaf_base = target.meshes.instances_leaf_base[i_k]
                            query_fwd = target.ray_query.inner.Query(
                                start=o_local, dir=u_local, shear=shear_fwd, axes=axes_fwd
                            )
                            t1 = func_bvh_traverse(
                                i_b,
                                i_p,
                                i_node_root=i_node_root,
                                leaf_offset=leaf_offset,
                                leaf_base=leaf_base,
                                query=query_fwd,
                                bound=max_dist,
                                tree=target.meshes.tree,
                                visitor=target.ray_query.inner,
                            )
                            if t1 > eps and t1 < max_dist and t1 > max_depth:
                                backoff = qd.min(cpd_eps, gs.qd_float(0.5) * t1)
                                dist_to_origin = t1 - backoff
                                q_local = o_local + dist_to_origin * u_local
                                u_rev = -u_local
                                axes_rev, shear_rev, is_valid_rev = ray_projection(u_rev, eps)
                                if is_valid_rev:
                                    query_rev = target.ray_query.inner.Query(
                                        start=q_local, dir=u_rev, shear=shear_rev, axes=axes_rev
                                    )
                                    t_back = func_bvh_traverse(
                                        i_b,
                                        i_p,
                                        i_node_root=i_node_root,
                                        leaf_offset=leaf_offset,
                                        leaf_base=leaf_base,
                                        query=query_rev,
                                        bound=back_dist,
                                        tree=target.meshes.tree,
                                        visitor=target.ray_query.inner,
                                    )
                                    # Reverse hit must lie behind O (not between q_local and O).
                                    if t_back >= dist_to_origin - eps and t_back < back_dist:
                                        max_depth = t1

        if qd.static(is_env_first):
            depth_out[i_b, out_col] = max_depth
        else:
            depth_out[out_col, i_b] = max_depth


# ==================================== Options, array & sensor ====================================


class Tacmap(ContactFilterOptionsMixin["TacmapSensor"]):
    """Options for a Sharpa Tacmap vision-based tactile deformation map sensor.

    Supply the sensing surface geometry via **exactly one** of:

    1. ``preset="4F"`` or ``preset="TH"`` — Sharpa Wave's 240x240 four-finger or thumb map, fetched
       from Hugging Face on first use (or read from ``map_dir`` when supplied).
    2. ``points_path`` and ``normals_path`` — paths to ``.npy`` files of shape ``(H, W, 3)``.
    3. ``points`` and ``normals`` — inline ``(H, W, 3)`` arrays/tuples in meters (for custom pads
       or offline tests).

    ``read()`` returns a ``torch.uint8`` deformation map of shape ``(H, W)`` (or ``(B, H, W)`` when
    batched; ``(B, history_length, H, W)`` when ``history_length > 0``). Use
    :meth:`TacmapSensor.read_depth` for pre-quantization penetration depth in meters.

    Attributes
    ----------
    preset : {'4F', 'TH'} or None
        Named Sharpa Wave 240x240 fingertip map preset (``'4F'`` for index/middle/ring/pinky,
        ``'TH'`` for thumb). Mutually exclusive with ``points_path``/``points``.
    map_dir : str or None
        Local directory containing Sharpa's ``tactileSensor_map_*.npy`` files when using ``preset``.
        When ``None``, ``preset`` files are fetched from ``registry``/``dataset`` on Hugging Face.
    points_path : str or None
        Path to a ``(H, W, 3)`` ``.npy`` file of pixel surface origins in the attached link's frame.
    normals_path : str or None
        Path to a ``(H, W, 3)`` ``.npy`` file of outward unit surface normals.
    points : array-like or None
        Inline ``(H, W, 3)`` grid of pixel surface origins (meters by default).
    normals : array-like or None
        Inline ``(H, W, 3)`` grid of outward unit surface normals.
    map_units : {'mm', 'm'} or None
        Units of pixel origin coordinates. ``None`` defaults to ``'mm'`` for ``preset`` and
        ``points_path`` (Sharpa's convention), and ``'m'`` for inline ``points``.
    max_distance : float
        Maximum inward ray distance in meters. Default ``0.015`` (15 mm).
    back_distance : float
        Maximum reverse-ray distance in meters for the two-pass inside test. Default ``0.5``.
    cpd_eps : float
        Backoff in meters before the forward hit for the reverse ray (clamped to ``0.5 * t1`` for
        very shallow penetrations). Default ``1e-4`` (0.1 mm).
    blur : bool
        Whether to apply Sharpa's separable Gaussian blur after quantization. Default ``True``.
    blur_kernel_size : int
        Odd Gaussian blur kernel width in pixels. Default ``9``.
    blur_sigma : float
        Gaussian blur standard deviation in pixels. Default ``1.5``.
    depth_noise : float
        Additive Gaussian depth noise standard deviation in meters applied to valid pixels on the
        measured branch before quantization and blur. ``read_ground_truth()`` omits this noise.
        Default ``0.0``.
    exclude_self_link : bool
        Exclude collision geoms belonging to the attached link from ray intersection so rays
        starting on the elastomer surface do not hit the elastomer itself. Default ``True``.
    registry : str
        Hugging Face registry for ``preset`` fetches when ``map_dir`` is ``None``.
    dataset : str
        Hugging Face dataset for ``preset`` fetches when ``map_dir`` is ``None``.
    """

    assets_subdir: ClassVar[str] = ""

    preset: Literal["4F", "TH"] | None = None
    map_dir: str | None = None
    points_path: str | None = None
    normals_path: str | None = None
    points: Grid3DInput | None = None
    normals: Grid3DInput | None = None
    map_units: Literal["mm", "m"] | None = None

    max_distance: PositiveFloat = 0.015
    back_distance: PositiveFloat = 0.5
    cpd_eps: PositiveFloat = 1e-4
    blur: StrictBool = True
    blur_kernel_size: PositiveInt = 9
    blur_sigma: PositiveFloat = 1.5
    depth_noise: NonNegativeFloat = 0.0
    exclude_self_link: StrictBool = True

    registry: str = DEFAULT_ASSET_REGISTRY
    dataset: str = DEFAULT_ASSET_DATASET

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)

        has_preset = self.preset is not None
        has_paths = self.points_path is not None or self.normals_path is not None
        has_inline = self.points is not None or self.normals is not None

        if has_paths and (self.points_path is None or self.normals_path is None):
            gs.raise_exception(
                "Tacmap requires both points_path and normals_path when loading from files. "
                f"Got points_path={self.points_path!r}, normals_path={self.normals_path!r}."
            )
        if has_inline and (self.points is None or self.normals is None):
            gs.raise_exception("Tacmap requires both points and normals when providing inline grids.")

        sources = [
            name
            for name, flag in (
                ("preset", has_preset),
                ("points_path/normals_path", has_paths),
                ("points/normals", has_inline),
            )
            if flag
        ]
        if len(sources) != 1:
            gs.raise_exception(
                f"Tacmap needs exactly one map source (preset, points_path+normals_path, or points+normals); "
                f"got {sources or 'none'}.\n"
                "Fix: pass preset='4F' or preset='TH', or pass points_path=... and normals_path=..., "
                "or pass inline points=... and normals=..."
            )
        if self.map_dir is not None and not has_preset:
            gs.raise_exception(
                f"Tacmap received map_dir={self.map_dir!r} without preset. "
                "Fix: set preset='4F' or preset='TH' alongside map_dir, or pass points_path/normals_path directly."
            )
        if self.blur_kernel_size % 2 == 0:
            gs.raise_exception(f"Tacmap blur_kernel_size must be an odd positive integer; got {self.blur_kernel_size}.")
        if has_inline:
            scale = 1e-3 if self.map_units == "mm" else 1.0
            try:
                _prepare_map_arrays(np.asarray(self.points), np.asarray(self.normals), scale=scale)
            except ValueError as exc:
                gs.raise_exception(str(exc))

    def fetch_asset(self, file: str) -> str:
        """Resolve a Hub asset file for this sensor using its ``registry`` and ``dataset``."""
        return get_asset_path(
            file,
            registry=self.registry,
            dataset=self.dataset,
            local_dir=resolve_local_dir(None, self.assets_subdir),
        )

    def load_map(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load and validate ``(points_m, normals_unit, valid_mask)`` for this Tacmap configuration."""
        if self.preset is not None:
            pts_repo, nrm_repo = SHARPA_TACMAP_PRESETS[self.preset]
            units: Literal["mm", "m"] = "mm" if self.map_units is None else self.map_units
            if self.map_dir is not None:
                pts_path = os.path.join(self.map_dir, os.path.basename(pts_repo))
                nrm_path = os.path.join(self.map_dir, os.path.basename(nrm_repo))
            else:
                pts_path = self.fetch_asset(pts_repo)
                nrm_path = self.fetch_asset(nrm_repo)
            return load_tacmap_files(pts_path, nrm_path, units=units)
        if self.points_path is not None and self.normals_path is not None:
            units = "mm" if self.map_units is None else self.map_units
            return load_tacmap_files(self.points_path, self.normals_path, units=units)
        scale = 1e-3 if self.map_units == "mm" else 1.0
        return _prepare_map_arrays(np.asarray(self.points), np.asarray(self.normals), scale=scale)


@dataclass
class _TacmapSensorEntry:
    """Per-sensor image layout and post-processing settings."""

    height: int
    width: int
    cache_offset: int
    blur: bool
    blur_kernel_size: int
    blur_sigma: float
    depth_noise: float
    valid_mask: torch.Tensor  # (H, W) bool


class TacmapSensorArray(ContactFilterArrayMixin, RigidSensorArrayMixin, SensorArray[Tacmap, torch.Tensor]):
    """Batched GPU array of all :class:`TacmapSensor` instances in a scene.

    Subclasses :class:`~genesis.engine.sensors.base_sensor.SensorArray` directly (rather than
    ``SimpleSensorArray``) so 240x240 image caches stay compact ``uint8`` tensors without per-pixel
    float32 noise/bias/random-walk metadata buffers, while still supporting ``delay``, ``jitter``,
    ``history_length``, ``read()``, ``read_ground_truth()``, and :meth:`read_depth`.
    """

    def _get_field_specs(self, sensor: "TacmapSensor") -> FieldSpec:
        return FieldSpec(sensor.map_shape, dtype=torch.uint8, elem_ndim=0)

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        self._context: RaycastContext = self._manager.get_context(RaycastContext)
        self._context.activate()
        target = self._context.collision_target
        if target is None or not isinstance(target, RaycastTarget):
            gs.raise_exception(
                "TacmapSensor has no collision geometry to sense: the scene's rigid_solver has no collision meshes."
            )

        B = self.n_envs_
        n_sensors = self.n_sensors
        layout = self._intermediate_layouts[0]

        ray_starts_list: list[torch.Tensor] = []
        ray_dirs_list: list[torch.Tensor] = []
        ray_sensor_list: list[torch.Tensor] = []
        ray_col_list: list[torch.Tensor] = []
        aabb_min_list: list[torch.Tensor] = []
        aabb_max_list: list[torch.Tensor] = []
        self._entries: list[_TacmapSensorEntry] = []

        for i_s, sensor in enumerate(self._sensors):
            h, w = sensor.map_shape
            sl = layout.sensor_slices[i_s]
            assert sl is not None
            cache_offset = sl.start
            n_valid = int(sensor._points_valid_np.shape[0])

            ray_starts_t = torch.tensor(sensor._points_valid_np, dtype=gs.tc_float, device=gs.device)
            ray_dirs_t = torch.tensor(sensor._dirs_valid_np, dtype=gs.tc_float, device=gs.device)
            ray_sensor_t = torch.full((n_valid,), i_s, dtype=gs.tc_int, device=gs.device)
            ray_col_t = torch.tensor(sensor._valid_pixel_flat_np + cache_offset, dtype=gs.tc_int, device=gs.device)

            ray_starts_list.append(ray_starts_t)
            ray_dirs_list.append(ray_dirs_t)
            ray_sensor_list.append(ray_sensor_t)
            ray_col_list.append(ray_col_t)
            aabb_min_list.append(ray_starts_t.min(dim=0).values)
            aabb_max_list.append(ray_starts_t.max(dim=0).values)

            opts = sensor.options
            self._entries.append(
                _TacmapSensorEntry(
                    height=h,
                    width=w,
                    cache_offset=cache_offset,
                    blur=bool(opts.blur),
                    blur_kernel_size=int(opts.blur_kernel_size),
                    blur_sigma=float(opts.blur_sigma),
                    depth_noise=float(opts.depth_noise),
                    valid_mask=torch.tensor(sensor._valid_mask_np, dtype=torch.bool, device=gs.device),
                )
            )
            # Free temporary NumPy staging buffers now that GPU arrays hold the map.
            sensor._points_valid_np = np.empty((0, 3), dtype=np.float32)
            sensor._dirs_valid_np = np.empty((0, 3), dtype=np.float32)
            sensor._valid_pixel_flat_np = np.empty((0,), dtype=np.int32)

        self._ray_starts_local = torch.cat(ray_starts_list, dim=0)
        self._ray_dirs_local = torch.cat(ray_dirs_list, dim=0)
        self._ray_sensor_idx = torch.cat(ray_sensor_list, dim=0)
        self._ray_pixel_col = torch.cat(ray_col_list, dim=0)

        self._sensor_local_aabb_min = torch.stack(aabb_min_list, dim=0)
        self._sensor_local_aabb_max = torch.stack(aabb_max_list, dim=0)
        self._sensor_max_distance = torch.tensor(
            [float(s.options.max_distance) for s in self._sensors], dtype=gs.tc_float, device=gs.device
        )
        self._sensor_back_distance = torch.tensor(
            [float(s.options.back_distance) for s in self._sensors], dtype=gs.tc_float, device=gs.device
        )
        self._sensor_cpd_eps = torch.tensor(
            [float(s.options.cpd_eps) for s in self._sensors], dtype=gs.tc_float, device=gs.device
        )

        # Build allowed-geom matrix using each collision mesh's own SegmentationKeys link identity.
        n_geoms = len(target.meshes_seg_keys)
        trees_idx = target.meshes.instances_tree_idx.to_numpy()
        sensor_links = self.links_idx.detach().cpu().numpy()
        filter_table = self.filter_info.filter_links_idx.to_numpy()

        allowed = np.zeros((n_sensors, n_geoms), dtype=np.int32)
        for i_s, sensor in enumerate(self._sensors):
            own_link = int(sensor_links[i_s])
            filtered = {int(v) for v in filter_table[i_s] if int(v) >= 0}
            exclude_self = bool(sensor.options.exclude_self_link) and own_link >= 0
            for i_k in range(n_geoms):
                seg_key = target.meshes_seg_keys[i_k]
                if seg_key is None or int(trees_idx[i_k]) < 0:
                    continue
                g_link = seg_key.link.link if isinstance(seg_key.link, LinkKey) else int(seg_key.link)
                if exclude_self and g_link == own_link:
                    continue
                if g_link in filtered:
                    continue
                allowed[i_s, i_k] = 1

        max_cand = max(1, min(_MAX_CAND_GEOMS, n_geoms))
        self._n_geoms: int = n_geoms
        self._is_env_first: bool = gs.backend == gs.cpu
        self._sensor_geom_allowed = torch.tensor(allowed, dtype=gs.tc_int, device=gs.device)
        self._sensor_cand_geoms = torch.zeros((B, n_sensors, max_cand), dtype=gs.tc_int, device=gs.device)
        self._sensor_n_cand_geoms = torch.zeros((B, n_sensors), dtype=gs.tc_int, device=gs.device)
        self._overflow_flag = torch.zeros((1,), dtype=gs.tc_int, device=gs.device)
        if self._is_env_first:
            self._depth_raw = torch.zeros((B, layout.total_count), dtype=gs.tc_float, device=gs.device)
            self._depth_buf = self._depth_raw
        else:
            self._depth_raw = torch.zeros((layout.total_count, B), dtype=gs.tc_float, device=gs.device)
            self._depth_buf = self._depth_raw.transpose(0, 1)

        # Merge contiguous sensors with identical (H, W, blur, ks, sigma, has_noise=False) into single batched ops.
        groups: list[tuple[int, int, int, int, bool, int, float, bool]] = []
        i = 0
        while i < n_sensors:
            e = self._entries[i]
            if e.depth_noise > 0.0:
                groups.append((i, i + 1, e.height, e.width, e.blur, e.blur_kernel_size, e.blur_sigma, True))
                i += 1
                continue
            j = i + 1
            while j < n_sensors:
                ej = self._entries[j]
                if (
                    ej.depth_noise == 0.0
                    and ej.height == e.height
                    and ej.width == e.width
                    and ej.blur == e.blur
                    and ej.blur_kernel_size == e.blur_kernel_size
                    and ej.blur_sigma == e.blur_sigma
                ):
                    j += 1
                else:
                    break
            groups.append((i, j, e.height, e.width, e.blur, e.blur_kernel_size, e.blur_sigma, False))
            i = j
        self.blur_groups = groups

    def reset(self, envs_idx=None) -> None:
        """Clear cached deformation maps and raw penetration depth for ``envs_idx``."""
        super().reset(envs_idx)
        if self._depth_buf.numel() > 0:
            self._depth_buf[indices_to_mask(envs_idx)] = 0.0

    def destroy(self) -> None:
        """Log any broadphase candidate-cap overflow and release GPU raycast buffers."""
        if (
            getattr(self, "_n_geoms", 0) > _MAX_CAND_GEOMS
            and getattr(self, "_overflow_flag", None) is not None
            and self._overflow_flag.numel() > 0
            and int(self._overflow_flag[0].item()) != 0
        ):
            en.logger.warning(
                f"TacmapSensor exceeded {_MAX_CAND_GEOMS} overlapping candidate collision geoms on at least one step; "
                "additional overlapping geoms were ignored. Use filter_link_names to exclude static background or "
                "non-contactable links."
            )
        for attr in (
            "_depth_buf",
            "_depth_raw",
            "_ray_starts_local",
            "_ray_dirs_local",
            "_ray_sensor_idx",
            "_ray_pixel_col",
            "_sensor_geom_allowed",
            "_sensor_cand_geoms",
            "_sensor_n_cand_geoms",
            "_overflow_flag",
        ):
            if hasattr(self, attr):
                setattr(self, attr, torch.empty((0,), device=gs.device))
        if hasattr(self, "_entries"):
            self._entries.clear()
        _GAUSSIAN_KERNEL_CACHE.clear()
        super().destroy()

    def _update_cache(self) -> None:
        target = self._context.collision_target
        assert isinstance(target, RaycastTarget)
        dyn_state = self.solver.dyn_state
        B = self.n_envs_

        if gs.use_zerocopy and gs.backend == gs.metal:
            torch.mps.synchronize()
        _kernel_tacmap_broadphase(
            self.attachment_info,
            self._sensor_local_aabb_min,
            self._sensor_local_aabb_max,
            self._sensor_geom_allowed,
            target.bvh_state.leaves.aabbs_min,
            target.bvh_state.leaves.aabbs_max,
            target.meshes_is_active,
            self._sensor_cand_geoms,
            self._sensor_n_cand_geoms,
            self._overflow_flag,
            dyn_state,
            eps=gs.EPS,
            has_is_active=target.has_is_active,
        )
        _kernel_tacmap_cast(
            self._ray_sensor_idx,
            self._ray_pixel_col,
            self._ray_starts_local,
            self._ray_dirs_local,
            self.attachment_info,
            self._sensor_max_distance,
            self._sensor_back_distance,
            self._sensor_cpd_eps,
            self._sensor_cand_geoms,
            self._sensor_n_cand_geoms,
            self._depth_raw,
            dyn_state,
            target,
            eps=gs.EPS,
            is_env_first=self._is_env_first,
        )
        if gs.use_zerocopy and gs.backend == gs.metal:
            qd.sync()

        gt_cache = self._ground_truth_cache
        int_cache = self._intermediate_cache
        assert isinstance(gt_cache, torch.Tensor) and isinstance(int_cache, torch.Tensor)

        for i_start, i_end, h, w, do_blur, ks, sigma, has_noise in self.blur_groups:
            col_start = self._entries[i_start].cache_offset
            n_grp = i_end - i_start
            col_end = col_start + n_grp * h * w
            depth_grp = self._depth_buf[:, col_start:col_end].reshape(B, n_grp, h, w)

            gt_u8 = deform_quantize(depth_grp)
            if do_blur:
                gt_u8 = blur_deform_map(gt_u8, kernel_size=ks, sigma=sigma)
            gt_flat = gt_u8.reshape(B, -1)
            gt_cache[:, col_start:col_end].copy_(gt_flat)

            if has_noise:
                entry = self._entries[i_start]
                gen = torch.Generator(device=depth_grp.device)
                gen.manual_seed((self._rng_seed * 1000003 + self._rng_step * 65537 + i_start) & 0x7FFFFFFF)
                noise = (
                    torch.randn(depth_grp.shape, dtype=depth_grp.dtype, device=depth_grp.device, generator=gen)
                    * entry.depth_noise
                )
                noisy = (depth_grp + noise).clamp(min=0.0) * entry.valid_mask.view(1, 1, h, w)
                meas_u8 = deform_quantize(noisy)
                if do_blur:
                    meas_u8 = blur_deform_map(meas_u8, kernel_size=ks, sigma=sigma)
                int_cache[:, col_start:col_end].copy_(meas_u8.reshape(B, -1))
            else:
                int_cache[:, col_start:col_end].copy_(gt_flat)
        # Note: `_ground_truth_timeline` / `_measured_timeline` are only read by `SimpleSensorArray._apply_transform`;
        # `SensorArray.step()` reads `_ground_truth_cache` / `_intermediate_cache` directly (and copies into return rings
        # when delay or history_length is enabled), so we skip writing the unused intermediate timelines.

    def read_depth(self, sensor_idx: int, envs_idx=None) -> torch.Tensor:
        """Read the latest pre-quantization penetration depth map (meters) for one sensor.

        Always returns the current simulation step's noiseless, undelayed penetration depth
        (independent of ``delay``, ``jitter``, ``history_length``, and ``depth_noise``).

        Parameters
        ----------
        sensor_idx : int
            Local index of the sensor inside this array.
        envs_idx : array-like or None, optional
            Environments to read. ``None`` reads all environments.

        Returns
        -------
        torch.Tensor
            Float tensor of shape ``(B, H, W)`` (or ``(H, W)`` when unbatched), cloned so callers
            may mutate it freely.
        """
        envs = self._sanitize_envs_idx(envs_idx)
        entry = self._entries[sensor_idx]
        col_start = entry.cache_offset
        col_end = col_start + entry.height * entry.width
        depth = self._depth_buf[envs, col_start:col_end].reshape(len(envs), entry.height, entry.width)
        if self.n_envs == 0:
            depth = depth[0]
        return depth.clone()

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Points, ...]:
        """Render a debug sphere at each ``draw_debug=True`` sensing pad whose color/size tracks contact."""
        debug_idx = self._debug_sensors_idx
        env_sel = slice(None) if envs_idx is None else envs_idx
        B = self.n_envs_
        offsets_pos_all = qd_to_torch(self.attachment_info.offsets_pos, transpose=True)
        offsets_quat_all = qd_to_torch(self.attachment_info.offsets_quat, transpose=True)

        out: list[Points] = []
        for k, i_s in enumerate(debug_idx):
            sensor = self._sensors[i_s]
            if sensor.link_idx >= 0:
                link_pos = self.solver.get_links_pos(links_idx=[sensor.link_idx]).reshape(B, 3)
                link_quat = self.solver.get_links_quat(links_idx=[sensor.link_idx]).reshape(B, 4)
            else:
                link_pos = torch.zeros((B, 3), dtype=gs.tc_float, device=gs.device)
                link_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=gs.tc_float, device=gs.device).expand(B, 4)
            off_pos = offsets_pos_all[:, i_s, :]
            off_quat = offsets_quat_all[:, i_s, :]
            center_local = 0.5 * (self._sensor_local_aabb_min[i_s] + self._sensor_local_aabb_max[i_s])
            s_pos = link_pos + gu.transform_by_quat(off_pos + gu.transform_by_quat(center_local, off_quat), link_quat)
            reading = sensor.read(envs_idx)
            if sensor.options.history_length > 0:
                reading = reading[..., 0, :, :]
            peak = float(reading.max()) / 255.0 if reading.numel() > 0 else 0.0
            pos = markers[k].pos if k < len(markers) else torch.zeros((B, 1, 3), dtype=gs.tc_float, device=gs.device)
            pos[env_sel] = s_pos[env_sel, None, :]
            color = (0.1 + 0.9 * peak, 0.9 - 0.6 * peak, 0.2, 0.7)
            out.append(
                Points(
                    pos,
                    0.005 + 0.005 * peak,
                    color,
                    is_active=torch.ones((B, 1), dtype=gs.tc_bool, device=gs.device),
                    invalidated_by={self.solver: (StateChange.GEOMETRY,), self: (StateChange.MODEL,)},
                )
            )
        return tuple(out)


class TacmapSensor(RigidSensorMixin, Sensor[Tacmap, TacmapSensorArray]):
    """Per-sensor handle for a GPU-batched Sharpa Tacmap vision-based tactile sensor."""

    def __init__(self, options: Tacmap):
        points_m, normals_unit, valid_mask = options.load_map()
        self.map_shape: tuple[int, int] = (int(points_m.shape[0]), int(points_m.shape[1]))
        self._points_valid_np: np.ndarray = np.ascontiguousarray(points_m[valid_mask], dtype=np.float32)
        self._dirs_valid_np: np.ndarray = np.ascontiguousarray(-normals_unit[valid_mask], dtype=np.float32)
        self._valid_mask_np: np.ndarray = np.ascontiguousarray(valid_mask, dtype=bool)
        self._valid_pixel_flat_np: np.ndarray = np.flatnonzero(valid_mask.reshape(-1)).astype(np.int32)
        super().__init__(options)

    @gs.assert_built
    def read_depth(self, envs_idx=None) -> torch.Tensor:
        """Read the latest pre-quantization penetration depth map in meters.

        Always returns the current simulation step's noiseless, undelayed penetration depth
        (independent of ``delay``, ``jitter``, ``history_length``, and ``depth_noise``).

        Parameters
        ----------
        envs_idx : array-like or None, optional
            Environments to read. ``None`` reads all environments.

        Returns
        -------
        torch.Tensor
            Float tensor of shape ``(B, H, W)`` (or ``(H, W)`` when unbatched), cloned from the
            internal depth buffer so callers may mutate it freely.
        """
        return self._array.read_depth(self._idx_local, envs_idx)

    @property
    def valid_mask(self) -> np.ndarray:
        """Boolean ``(H, W)`` mask of active pixels on the sensing surface."""
        return self._valid_mask_np.copy()


def sharpa_tacmap_sensors(
    entity_name: str = "robot",
    *,
    side: Literal["right", "left"] = "right",
    fingers: tuple[str, ...] = SHARPA_FINGERS,
    attach_to: Literal["elastomer", "dp"] = "elastomer",
    prefix: str = "tacmap_",
    filter_self_entity: bool = True,
    extra_filter_link_names: list[str] | None = None,
    **tacmap_kwargs: Any,
) -> dict[str, SensorOptions]:
    """Build :class:`~eden.options.sensors.SensorOptions` entries for a Sharpa Wave hand's fingertips.

    Parameters
    ----------
    entity_name : str, optional
        Scene entity name of the Sharpa Wave hand. Default ``'robot'``.
    side : {'right', 'left'}, optional
        Hand chirality matching ``SharpaWave_R`` (``'right'``) or ``SharpaWave_L`` (``'left'``).
    fingers : tuple[str, ...], optional
        Subset of ``('thumb', 'index', 'middle', 'ring', 'pinky')`` to instrument.
    attach_to : {'elastomer', 'dp'}, optional
        - ``'elastomer'`` (default): attach to ``<side>_<finger>_elastomer`` with zero offset
          (use with ``SharpaWave_R.with_elastomer_links()`` / ``SharpaWave_L.with_elastomer_links()``).
        - ``'dp'``: attach to ``<side>_<finger>_DP`` with ``euler_offset=(90.0, -90.0, 0.0)``
          (works on stock ``SharpaWave_R`` / ``SharpaWave_L`` / ``KukaSharpa`` without unmerging
          the elastomer fixed link).
    prefix : str, optional
        Key prefix in the returned dict (e.g. ``'tacmap_thumb'``, ``'tacmap_index'``, ...).
    filter_self_entity : bool, optional
        Include ``entity_name`` in ``filter_link_names`` so other links of the hand never register
        as contacts on the fingertip pads. Default ``True``.
    extra_filter_link_names : list[str] or None, optional
        Additional ``filter_link_names`` tokens to exclude.
    **tacmap_kwargs
        Forwarded to :class:`Tacmap` (e.g. ``map_dir=...``, ``blur=False``, ``depth_noise=1e-5``).
        Must not specify ``preset`` (automatically set to ``'TH'`` for thumb and ``'4F'`` for the
        four fingers).

    Returns
    -------
    dict[str, SensorOptions]
        Mapping suitable for ``SensorsOptions(**sharpa_tacmap_sensors(...))``.
    """
    if side not in ("right", "left"):
        raise ValueError(f"side must be 'right' or 'left'; got {side!r}.")
    if attach_to not in ("elastomer", "dp"):
        raise ValueError(f"attach_to must be 'elastomer' or 'dp'; got {attach_to!r}.")
    if "preset" in tacmap_kwargs:
        raise ValueError(
            "Do not pass preset= to sharpa_tacmap_sensors(): it automatically selects 'TH' for thumb and '4F' for "
            "index/middle/ring/pinky."
        )
    invalid = [f for f in fingers if f not in SHARPA_FINGERS]
    if invalid:
        raise ValueError(f"Unknown Sharpa finger name(s): {invalid}. Valid fingers: {SHARPA_FINGERS}.")
    if len(set(fingers)) != len(fingers):
        raise ValueError(f"Duplicate Sharpa finger name(s) in fingers={fingers!r}.")

    filter_links: list[str] = [entity_name] if filter_self_entity else []
    if extra_filter_link_names:
        filter_links.extend(extra_filter_link_names)

    out: dict[str, SensorOptions] = {}
    for finger in fingers:
        preset: Literal["4F", "TH"] = "TH" if finger == "thumb" else "4F"
        link_name = f"{side}_{finger}_elastomer" if attach_to == "elastomer" else f"{side}_{finger}_DP"
        kwargs = dict(tacmap_kwargs)
        if attach_to == "dp":
            if "euler_offset" in kwargs:
                raise ValueError(
                    "Do not pass euler_offset= with attach_to='dp': sharpa_tacmap_sensors() sets "
                    "euler_offset=(90.0, -90.0, 0.0) to match the URDF DP -> elastomer joint."
                )
            kwargs["euler_offset"] = SHARPA_DP_TO_ELASTOMER_EULER
        out[f"{prefix}{finger}"] = SensorOptions(
            sensor=Tacmap(preset=preset, **kwargs),
            attach_entity_name=entity_name,
            attach_link_name=link_name,
            filter_link_names=list(filter_links),
        )
    return out
