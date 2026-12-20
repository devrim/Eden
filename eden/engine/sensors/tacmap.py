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
- Each ``(env, sensor)`` runs a world-space AABB broadphase against non-filtered collision geoms,
  then evaluates both the forward ray and the two-pass reverse-ray inside test directly on each
  overlapping geom's bottom-level BVH (taking the deepest valid penetration). Testing Pass 2 on the
  candidate geom's own BVH prevents false positives from objects behind the fingertip and prevents
  non-penetrating nearby geoms from occluding a penetrating geom.
- The Pass 2 backoff is ``min(cpd_eps, 0.5 * t1)`` so ultra-thin meshes (< 0.1 mm) remain inside
  the hit geom while matching ``t1 - cpd_eps`` for all penetrations >= 0.2 mm.
- Sharpa's ``4F`` and ``TH`` 240x240 sensor maps are fetched on demand from Hugging Face (or loaded
  from a local directory / explicit ``.npy`` paths) instead of being committed as binary files in
  the repository. Inline ``points``/``normals`` grids are also accepted for custom pads and offline
  tests.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Annotated, Any, ClassVar, Literal

import genesis as gs
import genesis.utils.geom as gu
import numpy as np
import quadrants as qd
import torch
import torch.nn.functional as F
from genesis.engine.bvh import func_aabb_intersects_aabb, func_bvh_traverse
from genesis.engine.sensors.base_sensor import (
    RigidSensorMetadataMixin,
    RigidSensorMixin,
    Sensor,
    SharedSensorMetadata,
    func_sensor_link_pose,
)
from genesis.engine.sensors.contact_force import ContactFilterMetadataMixin
from genesis.engine.sensors.raycaster import RaycastContext
from genesis.engine.solvers.rigid.data import DynState
from genesis.engine.state_change import StateChange
from genesis.options.sensors.options import ContactFilterOptionsMixin
from genesis.typing import NonNegativeFloat, PositiveFloat, PositiveInt
from genesis.utils.misc import concat_with_tensor, make_tensor_field
from genesis.utils.raycast_qd import RaycastTarget, ray_projection
from pydantic import BeforeValidator, StrictBool

from eden.engine._surface import require_members
from eden.options.entities import DEFAULT_ASSET_DATASET, DEFAULT_ASSET_REGISTRY
from eden.options.sensors import SensorOptions
from eden.utils.assets import get_asset_path
from eden.utils.misc import resolve_local_dir

require_members(
    __name__,
    {
        Sensor: (
            "_update_shared_cache",
            "_get_return_format",
            "_get_intermediate_dtype",
            "_get_cache_dtype",
            "build",
            "entity",
        ),
        RigidSensorMixin: ("_register_link", "set_pos_offset", "set_quat_offset", "link_idx"),
        ContactFilterMetadataMixin: ("append_filter",),
        RaycastContext: ("activate", "collision_target"),
        RaycastTarget: ("update", "cast"),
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

# Maximum overlapping candidate collision geoms tracked per (env, sensor) per step. A single fingertip
# elastomer overlapping >64 distinct collision geoms at once is implausible.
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
        Odd kernel width in pixels. Default ``9``.
    sigma : float, optional
        Gaussian standard deviation in pixels. Default ``1.5``.

    Returns
    -------
    torch.Tensor
        Blurred ``torch.uint8`` tensor with the same shape as ``img_u8``.
    """
    if kernel_size <= 1:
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
    # Match sharpa-tacmap's validity mask: pixels whose origin is non-zero (or any active normal on a
    # custom grid where a pixel legitimately sits at (0, 0, 0) if all normals are non-zero).
    # For Sharpa's 240x240 maps, masked border pixels have both P == 0 and N == 0.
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
    links_idx: qd.types.ndarray(),
    offsets_pos: qd.types.ndarray(),
    offsets_quat: qd.types.ndarray(),
    sensor_local_aabb_min: qd.types.ndarray(),
    sensor_local_aabb_max: qd.types.ndarray(),
    sensor_geom_allowed: qd.types.ndarray(),
    geom_aabbs_min: qd.types.ndarray(),
    geom_aabbs_max: qd.types.ndarray(),
    sensor_cand_geoms: qd.types.ndarray(),
    sensor_n_cand_geoms: qd.types.ndarray(),
    dyn_state: DynState,
    eps: float,
):
    """Per-(env, sensor) AABB broadphase collecting allowed collision geoms overlapping the sensing surface."""
    n_envs = sensor_n_cand_geoms.shape[0]
    n_sensors = links_idx.shape[0]
    n_geoms = sensor_geom_allowed.shape[1]
    max_cand = sensor_cand_geoms.shape[2]
    slack = qd.Vector([eps, eps, eps], dt=gs.qd_float)

    for i_b, i_s in qd.ndrange(n_envs, n_sensors):
        link_pos, link_quat = func_sensor_link_pose(links_idx[i_s], i_b, dyn_state.links)
        off_pos = qd.Vector([offsets_pos[i_b, i_s, 0], offsets_pos[i_b, i_s, 1], offsets_pos[i_b, i_s, 2]])
        off_quat = qd.Vector(
            [offsets_quat[i_b, i_s, 0], offsets_quat[i_b, i_s, 1], offsets_quat[i_b, i_s, 2], offsets_quat[i_b, i_s, 3]]
        )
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
                g_min = geom_aabbs_min[i_b, i_k]
                g_max = geom_aabbs_max[i_b, i_k]
                if func_aabb_intersects_aabb(w_min, w_max, g_min, g_max) and count < max_cand:
                    sensor_cand_geoms[i_b, i_s, count] = i_k
                    count = count + 1
        sensor_n_cand_geoms[i_b, i_s] = count


@qd.kernel
def _kernel_tacmap_cast(
    ray_sensor_idx: qd.types.ndarray(),
    ray_pixel_col: qd.types.ndarray(),
    ray_starts_local: qd.types.ndarray(),
    ray_dirs_local: qd.types.ndarray(),
    links_idx: qd.types.ndarray(),
    offsets_pos: qd.types.ndarray(),
    offsets_quat: qd.types.ndarray(),
    sensor_max_distance: qd.types.ndarray(),
    sensor_back_distance: qd.types.ndarray(),
    sensor_cpd_eps: qd.types.ndarray(),
    sensor_cand_geoms: qd.types.ndarray(),
    sensor_n_cand_geoms: qd.types.ndarray(),
    depth_out: qd.types.ndarray(),
    dyn_state: DynState,
    target: qd.template(),
    eps: float,
):
    """Two-pass Tacmap penetration depth raycast across all valid sensor pixels and environments.

    For each overlapping candidate geom ``i_k``:
    1. Reject pixels whose world ray origin lies outside ``i_k``'s world AABB.
    2. Cast forward ray ``(O, U)`` in ``i_k``'s local frame against ``i_k``'s bottom-level BVH up to ``max_distance``.
    3. On a hit at ``t1``, cast reverse ray ``(O + (t1 - backoff) * U, -U)`` against the *same* geom's BVH up to
       ``back_distance``. A reverse hit confirms ``O`` lies inside the closed geom and records ``t1``.
    4. Keep the maximum verified depth across all overlapping candidate geoms.
    """
    n_rays = ray_starts_local.shape[0]
    n_envs = depth_out.shape[0]

    for i_flat in range(n_rays * n_envs):
        # Environment varies fastest so threads in a warp traverse the same mesh trees together.
        i_p = i_flat // n_envs
        i_b = i_flat % n_envs
        i_s = ray_sensor_idx[i_p]
        out_col = ray_pixel_col[i_p]
        n_cand = sensor_n_cand_geoms[i_b, i_s]

        max_depth = gs.qd_float(0.0)
        if n_cand > 0:
            link_pos, link_quat = func_sensor_link_pose(links_idx[i_s], i_b, dyn_state.links)
            off_pos = qd.Vector([offsets_pos[i_b, i_s, 0], offsets_pos[i_b, i_s, 1], offsets_pos[i_b, i_s, 2]])
            off_quat = qd.Vector(
                [
                    offsets_quat[i_b, i_s, 0],
                    offsets_quat[i_b, i_s, 1],
                    offsets_quat[i_b, i_s, 2],
                    offsets_quat[i_b, i_s, 3],
                ]
            )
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
                g_min = target.tree_state.leaves.aabbs_min[i_b, i_k]
                g_max = target.tree_state.leaves.aabbs_max[i_b, i_k]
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
                            i_root = target.meshes.trees_root[i_tree]
                            leaf_offset = target.meshes.trees_leaf_offset[i_tree]
                            leaf_base = target.meshes.instances_leaf_base[i_k]
                            query_fwd = target.ray_query.inner.Query(
                                start=o_local, dir=u_local, shear=shear_fwd, axes=axes_fwd
                            )
                            t1 = func_bvh_traverse(
                                i_b,
                                i_p,
                                i_root=i_root,
                                leaf_offset=leaf_offset,
                                leaf_base=leaf_base,
                                query=query_fwd,
                                bound=max_dist,
                                tree=target.meshes.tree,
                                visitor=target.ray_query.inner,
                            )
                            if t1 > eps and t1 < max_dist and t1 > max_depth:
                                backoff = qd.min(cpd_eps, gs.qd_float(0.5) * t1)
                                q_local = o_local + (t1 - backoff) * u_local
                                u_rev = -u_local
                                axes_rev, shear_rev, is_valid_rev = ray_projection(u_rev, eps)
                                if is_valid_rev:
                                    query_rev = target.ray_query.inner.Query(
                                        start=q_local, dir=u_rev, shear=shear_rev, axes=axes_rev
                                    )
                                    t_back = func_bvh_traverse(
                                        i_b,
                                        i_p,
                                        i_root=i_root,
                                        leaf_offset=leaf_offset,
                                        leaf_base=leaf_base,
                                        query=query_rev,
                                        bound=back_dist,
                                        tree=target.meshes.tree,
                                        visitor=target.ray_query.inner,
                                    )
                                    if t_back < back_dist:
                                        max_depth = t1

        depth_out[i_b, out_col] = max_depth


# ==================================== Options, metadata & sensor ====================================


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

    Parameters
    ----------
    preset : {'4F', 'TH'} or None, optional
        Named Sharpa Wave 240x240 fingertip map preset (``'4F'`` for index/middle/ring/pinky,
        ``'TH'`` for thumb). Mutually exclusive with ``points_path``/``points``.
    map_dir : str or None, optional
        Local directory containing Sharpa's ``tactileSensor_map_*.npy`` files when using ``preset``.
        When ``None``, ``preset`` files are fetched from ``registry``/``dataset`` on Hugging Face.
    points_path : str or None, optional
        Path to a ``(H, W, 3)`` ``.npy`` file of pixel surface origins in the attached link's frame.
    normals_path : str or None, optional
        Path to a ``(H, W, 3)`` ``.npy`` file of outward unit surface normals.
    points : array-like or None, optional
        Inline ``(H, W, 3)`` grid of pixel surface origins (meters by default).
    normals : array-like or None, optional
        Inline ``(H, W, 3)`` grid of outward unit surface normals.
    map_units : {'mm', 'm'} or None, optional
        Units of pixel origin coordinates. ``None`` defaults to ``'mm'`` for ``preset`` and
        ``points_path`` (Sharpa's convention), and ``'m'`` for inline ``points``.
    max_distance : float, optional
        Maximum inward ray distance in meters. Default ``0.015`` (15 mm).
    back_distance : float, optional
        Maximum reverse-ray distance in meters for the two-pass inside test. Default ``0.5``.
    cpd_eps : float, optional
        Backoff in meters before the forward hit for the reverse ray (clamped to ``0.5 * t1`` for
        very shallow penetrations). Default ``1e-4`` (0.1 mm).
    blur : bool, optional
        Whether to apply Sharpa's separable Gaussian blur after quantization. Default ``True``.
    blur_kernel_size : int, optional
        Odd Gaussian blur kernel width in pixels. Default ``9``.
    blur_sigma : float, optional
        Gaussian blur standard deviation in pixels. Default ``1.5``.
    depth_noise : float, optional
        Additive Gaussian depth noise standard deviation in meters applied to valid pixels on the
        measured branch before quantization and blur. ``read_ground_truth()`` omits this noise.
        Default ``0.0``.
    exclude_self_link : bool, optional
        Exclude collision geoms belonging to the attached link from ray intersection so rays
        starting on the elastomer surface do not hit the elastomer itself. Default ``True``.
    registry : str, optional
        Hugging Face registry for ``preset`` fetches when ``map_dir`` is ``None``.
    dataset : str, optional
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


@dataclass
class TacmapSensorMetadata(ContactFilterMetadataMixin, RigidSensorMetadataMixin, SharedSensorMetadata):
    """Per-class GPU state shared across all :class:`TacmapSensor` instances in a scene."""

    total_valid_rays: int = 0
    total_pixels: int = 0

    ray_starts_local: torch.Tensor = make_tensor_field((0, 3))
    ray_dirs_local: torch.Tensor = make_tensor_field((0, 3))
    ray_sensor_idx: torch.Tensor = make_tensor_field((0,), dtype_factory=lambda: gs.tc_int)
    ray_pixel_col: torch.Tensor = make_tensor_field((0,), dtype_factory=lambda: gs.tc_int)

    sensor_local_aabb_min: torch.Tensor = make_tensor_field((0, 3))
    sensor_local_aabb_max: torch.Tensor = make_tensor_field((0, 3))
    sensor_max_distance: torch.Tensor = make_tensor_field((0,))
    sensor_back_distance: torch.Tensor = make_tensor_field((0,))
    sensor_cpd_eps: torch.Tensor = make_tensor_field((0,))
    sensor_exclude_self_link: list[bool] = field(default_factory=list)
    entries: list[_TacmapSensorEntry] = field(default_factory=list)
    # Groups of sensors sharing identical (H, W, blur, blur_kernel_size, blur_sigma) and contiguous cache spans,
    # built once after the last sensor builds so multi-finger hands blur in a single batched F.conv2d call.
    blur_groups: list[tuple[int, int, int, int, bool, int, float, bool]] = field(default_factory=list)
    has_any_noise: bool = False

    # Allocated at the last sensor's build(), once n_sensors and n_geoms are final.
    sensor_geom_allowed: torch.Tensor = make_tensor_field((0, 0), dtype_factory=lambda: gs.tc_int)
    sensor_cand_geoms: torch.Tensor = make_tensor_field((0, 0, 0), dtype_factory=lambda: gs.tc_int)
    sensor_n_cand_geoms: torch.Tensor = make_tensor_field((0, 0), dtype_factory=lambda: gs.tc_int)
    depth_buf: torch.Tensor = make_tensor_field((0, 0))


class TacmapSensor(
    RigidSensorMixin[TacmapSensorMetadata], Sensor[Tacmap, RaycastContext, TacmapSensorMetadata, torch.Tensor]
):
    """GPU-batched vision-based tactile deformation map sensor.

    Subclasses :class:`~genesis.engine.sensors.base_sensor.Sensor` directly (rather than
    ``SimpleSensor``) so 240x240 image caches stay compact ``uint8`` tensors without per-pixel
    float32 noise/bias/random-walk metadata buffers, while still supporting ``delay``, ``jitter``,
    ``history_length``, ``read()``, ``read_ground_truth()``, and :meth:`read_depth`.
    """

    uses_ring_pipeline: ClassVar[bool] = True

    def __init__(self, options: Tacmap):
        # `_get_return_format` runs inside `super().__init__`, so resolve the map geometry first.
        points_m, normals_unit, valid_mask = options.load_map()
        self._map_shape: tuple[int, int] = (int(points_m.shape[0]), int(points_m.shape[1]))
        self._points_valid_np: np.ndarray = np.ascontiguousarray(points_m[valid_mask], dtype=np.float32)
        self._dirs_valid_np: np.ndarray = np.ascontiguousarray(-normals_unit[valid_mask], dtype=np.float32)
        self._valid_mask_np: np.ndarray = np.ascontiguousarray(valid_mask, dtype=bool)
        self._valid_pixel_flat_np: np.ndarray = np.flatnonzero(valid_mask.reshape(-1)).astype(np.int32)
        super().__init__(options)

    def _get_return_format(self) -> tuple[int, int]:
        return self._map_shape

    @classmethod
    def _get_intermediate_dtype(cls) -> torch.dtype:
        return torch.uint8

    @classmethod
    def _get_cache_dtype(cls) -> torch.dtype:
        return torch.uint8

    @gs.assert_unbuilt
    def build(self) -> None:
        super().build()

        self._shared_context.activate()
        if self._shared_context.collision_target is None:
            gs.raise_exception(
                "TacmapSensor has no collision geometry to sense: the scene's rigid_solver has no collision meshes."
            )

        sm = self._shared_metadata
        solver = sm.solver

        # Resolve counterpart link filter selectors (e.g. from Eden's SensorOptions.filter_link_names).
        with gs.indices.scope(solver):
            if self.entity is not None:
                with gs.indices.scope(self.entity):
                    filtered_links_idx = tuple(
                        dict.fromkeys(
                            link.idx for selector in self._options.filter_link_idx for link in selector.resolve()
                        )
                    )
            else:
                filtered_links_idx = tuple(
                    dict.fromkeys(link.idx for selector in self._options.filter_link_idx for link in selector.resolve())
                )
        sm.append_filter(filtered_links_idx)

        n_valid = int(self._points_valid_np.shape[0])
        h, w = self._map_shape
        n_pixels = h * w
        cache_offset = sm.total_pixels

        ray_starts_t = torch.tensor(self._points_valid_np, dtype=gs.tc_float, device=gs.device)
        ray_dirs_t = torch.tensor(self._dirs_valid_np, dtype=gs.tc_float, device=gs.device)
        ray_sensor_t = torch.full((n_valid,), self._idx, dtype=gs.tc_int, device=gs.device)
        ray_col_t = torch.tensor(self._valid_pixel_flat_np + cache_offset, dtype=gs.tc_int, device=gs.device)

        sm.ray_starts_local = torch.cat([sm.ray_starts_local, ray_starts_t], dim=0)
        sm.ray_dirs_local = torch.cat([sm.ray_dirs_local, ray_dirs_t], dim=0)
        sm.ray_sensor_idx = torch.cat([sm.ray_sensor_idx, ray_sensor_t], dim=0)
        sm.ray_pixel_col = torch.cat([sm.ray_pixel_col, ray_col_t], dim=0)
        sm.total_valid_rays += n_valid
        sm.total_pixels += n_pixels

        aabb_min = ray_starts_t.min(dim=0).values
        aabb_max = ray_starts_t.max(dim=0).values
        sm.sensor_local_aabb_min = concat_with_tensor(sm.sensor_local_aabb_min, aabb_min, expand=(1, 3), dim=0)
        sm.sensor_local_aabb_max = concat_with_tensor(sm.sensor_local_aabb_max, aabb_max, expand=(1, 3), dim=0)
        sm.sensor_max_distance = concat_with_tensor(sm.sensor_max_distance, float(self._options.max_distance))
        sm.sensor_back_distance = concat_with_tensor(sm.sensor_back_distance, float(self._options.back_distance))
        sm.sensor_cpd_eps = concat_with_tensor(sm.sensor_cpd_eps, float(self._options.cpd_eps))
        sm.sensor_exclude_self_link.append(bool(self._options.exclude_self_link))

        noise_std = float(self._options.depth_noise)
        if noise_std > 0.0:
            sm.has_any_noise = True
        sm.entries.append(
            _TacmapSensorEntry(
                height=h,
                width=w,
                cache_offset=cache_offset,
                blur=bool(self._options.blur),
                blur_kernel_size=int(self._options.blur_kernel_size),
                blur_sigma=float(self._options.blur_sigma),
                depth_noise=noise_std,
                valid_mask=torch.tensor(self._valid_mask_np, dtype=torch.bool, device=gs.device),
            )
        )

        # Free temporary NumPy arrays now that GPU metadata holds the map.
        self._points_valid_np = np.empty((0, 3), dtype=np.float32)
        self._dirs_valid_np = np.empty((0, 3), dtype=np.float32)
        self._valid_pixel_flat_np = np.empty((0,), dtype=np.int32)

        # Finalize shared per-class buffers when the last TacmapSensor finishes building.
        n_sensors = len(self._manager._sensors_by_type[type(self)])
        if self._idx == n_sensors - 1:
            self._finalize_shared_metadata(n_sensors)

    def _finalize_shared_metadata(self, n_sensors: int) -> None:
        sm = self._shared_metadata
        solver = sm.solver
        B = self._manager.n_envs_
        target = self._shared_context.collision_target
        n_geoms = len(target.meshes_seg_keys)

        geom_link_idx = solver.dyn_info.geoms.link_idx.to_numpy()
        trees_idx = target.meshes.instances_tree_idx.to_numpy()
        sensor_links = sm.links_idx.detach().cpu().numpy()
        filter_table = sm.filter_links_idx.detach().cpu().numpy()

        allowed = np.zeros((n_sensors, n_geoms), dtype=np.int32)
        for i_s in range(n_sensors):
            own_link = int(sensor_links[i_s])
            filtered = {int(v) for v in filter_table[i_s] if int(v) >= 0}
            exclude_self = sm.sensor_exclude_self_link[i_s] and own_link >= 0
            for i_k in range(n_geoms):
                if int(trees_idx[i_k]) < 0:
                    continue
                g_link = int(geom_link_idx[i_k])
                if exclude_self and g_link == own_link:
                    continue
                if g_link in filtered:
                    continue
                allowed[i_s, i_k] = 1

        sm.sensor_geom_allowed = torch.tensor(allowed, dtype=gs.tc_int, device=gs.device)
        sm.sensor_cand_geoms = torch.zeros((B, n_sensors, _MAX_CAND_GEOMS), dtype=gs.tc_int, device=gs.device)
        sm.sensor_n_cand_geoms = torch.zeros((B, n_sensors), dtype=gs.tc_int, device=gs.device)
        sm.depth_buf = torch.zeros((B, sm.total_pixels), dtype=gs.tc_float, device=gs.device)

        # Merge contiguous sensors with identical (H, W, blur, ks, sigma, has_noise=False) into single batched ops.
        groups: list[tuple[int, int, int, int, bool, int, float, bool]] = []
        i = 0
        while i < n_sensors:
            e = sm.entries[i]
            if e.depth_noise > 0.0:
                groups.append((i, i + 1, e.height, e.width, e.blur, e.blur_kernel_size, e.blur_sigma, True))
                i += 1
                continue
            j = i + 1
            while j < n_sensors:
                ej = sm.entries[j]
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
        sm.blur_groups = groups

    @classmethod
    def reset(cls, shared_metadata: TacmapSensorMetadata, shared_ground_truth_cache: torch.Tensor, envs_idx) -> None:
        super().reset(shared_metadata, shared_ground_truth_cache, envs_idx)
        if shared_metadata.depth_buf.numel() > 0:
            shared_metadata.depth_buf[envs_idx] = 0.0

    @classmethod
    def _update_shared_cache(
        cls,
        shared_context: RaycastContext,
        shared_metadata: TacmapSensorMetadata,
        current_ground_truth_data_T: torch.Tensor,
        ground_truth_data_timeline,
        measured_data_timeline,
        intermediate_cache: torch.Tensor,
    ) -> None:
        sm = shared_metadata
        target = shared_context.collision_target
        dyn_state = sm.solver.dyn_state
        B = intermediate_cache.shape[0]

        _kernel_tacmap_broadphase(
            sm.links_idx,
            sm.offsets_pos,
            sm.offsets_quat,
            sm.sensor_local_aabb_min,
            sm.sensor_local_aabb_max,
            sm.sensor_geom_allowed,
            target.tree_state.leaves.aabbs_min,
            target.tree_state.leaves.aabbs_max,
            sm.sensor_cand_geoms,
            sm.sensor_n_cand_geoms,
            dyn_state,
            eps=gs.EPS,
        )
        _kernel_tacmap_cast(
            sm.ray_sensor_idx,
            sm.ray_pixel_col,
            sm.ray_starts_local,
            sm.ray_dirs_local,
            sm.links_idx,
            sm.offsets_pos,
            sm.offsets_quat,
            sm.sensor_max_distance,
            sm.sensor_back_distance,
            sm.sensor_cpd_eps,
            sm.sensor_cand_geoms,
            sm.sensor_n_cand_geoms,
            sm.depth_buf,
            dyn_state,
            target,
            eps=gs.EPS,
        )

        # Quantize and blur per batched sensor group, writing GT and measured caches.
        for i_start, i_end, h, w, do_blur, ks, sigma, has_noise in sm.blur_groups:
            col_start = sm.entries[i_start].cache_offset
            n_grp = i_end - i_start
            col_end = col_start + n_grp * h * w
            depth_grp = sm.depth_buf[:, col_start:col_end].view(B, n_grp, h, w)

            gt_u8 = deform_quantize(depth_grp)
            if do_blur:
                gt_u8 = blur_deform_map(gt_u8, kernel_size=ks, sigma=sigma)
            gt_flat = gt_u8.reshape(B, -1)
            current_ground_truth_data_T[col_start:col_end, :].copy_(gt_flat.T)

            if has_noise:
                entry = sm.entries[i_start]
                noisy = depth_grp + torch.randn_like(depth_grp) * entry.depth_noise
                noisy = noisy.clamp(min=0.0) * entry.valid_mask.view(1, 1, h, w)
                meas_u8 = deform_quantize(noisy)
                if do_blur:
                    meas_u8 = blur_deform_map(meas_u8, kernel_size=ks, sigma=sigma)
                intermediate_cache[:, col_start:col_end].copy_(meas_u8.reshape(B, -1))
            else:
                intermediate_cache[:, col_start:col_end].copy_(gt_flat)

    @gs.assert_built
    def read_depth(self, envs_idx=None) -> torch.Tensor:
        """Read the latest pre-quantization penetration depth map in meters.

        Returns
        -------
        torch.Tensor
            Float tensor of shape ``(B, H, W)`` (or ``(H, W)`` when unbatched), cloned from the
            internal depth buffer so callers may mutate it freely.
        """
        envs = self._sanitize_envs_idx(envs_idx)
        entry = self._shared_metadata.entries[self._idx]
        col_start = entry.cache_offset
        col_end = col_start + entry.height * entry.width
        depth = self._shared_metadata.depth_buf[envs, col_start:col_end].reshape(len(envs), entry.height, entry.width)
        if self._manager.n_envs == 0:
            depth = depth[0]
        return depth.clone()

    @property
    def valid_mask(self) -> np.ndarray:
        """Boolean ``(H, W)`` mask of active pixels on the sensing surface."""
        return self._valid_mask_np.copy()

    def _update_markers(self, markers: tuple, envs_idx: torch.Tensor | None) -> tuple:
        from genesis.engine.render_context import Points

        sm = self._shared_metadata
        B = self._manager.n_envs_
        rows = 0 if envs_idx is None else envs_idx
        link_pos = (
            sm.solver.get_links_pos(links_idx=[self.link_idx]).reshape(B, 3)
            if self.link_idx >= 0
            else torch.zeros((B, 3), dtype=gs.tc_float, device=gs.device)
        )
        link_quat = (
            sm.solver.get_links_quat(links_idx=[self.link_idx]).reshape(B, 4)
            if self.link_idx >= 0
            else torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=gs.tc_float, device=gs.device).expand(B, 4)
        )
        off_pos = sm.offsets_pos[:, self._idx, :]
        center_local = 0.5 * (sm.sensor_local_aabb_min[self._idx] + sm.sensor_local_aabb_max[self._idx])
        s_pos = link_pos + gu.transform_by_quat(
            off_pos + gu.transform_by_quat(center_local, sm.offsets_quat[:, self._idx, :]), link_quat
        )
        peak = float(self.read(envs_idx).max()) / 255.0
        pos = markers[0].pos if markers else torch.zeros((B, 1, 3), dtype=gs.tc_float, device=gs.device)
        pos[rows] = s_pos[rows, None, :]
        color = (0.1 + 0.9 * peak, 0.9 - 0.6 * peak, 0.2, 0.7)
        return (
            Points(
                pos,
                0.005 + 0.005 * peak,
                color,
                is_active=torch.ones((B, 1), dtype=gs.tc_bool, device=gs.device),
                invalidated_by={sm.solver: (StateChange.GEOMETRY,), self: (StateChange.MODEL,)},
            ),
        )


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
