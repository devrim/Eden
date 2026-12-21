"""``eden.engine.sensors.tacmap``: GPU-batched Sharpa Tacmap VBTS depth, quantization, blur, and link attachment."""

from __future__ import annotations

import math
import os

import genesis as gs
import numpy as np
import pytest
import torch
from scipy import ndimage

from eden.engine.sensors import (
    SHARPA_TACMAP_PRESETS,
    Tacmap,
    blur_deform_map,
    deform_dequantize,
    deform_quantize,
    sharpa_tacmap_sensors,
)
from eden.options import BoxOptions, EnvOptions, SceneOptions, SphereOptions
from eden.options.robots import SharpaWave_L, SharpaWave_R
from eden.options.sensors import SensorOptions, SensorsOptions
from eden.utils.configs import EdenConfig
from tests.support.envs import build_env


def _flat_pad_grid(
    h: int = 16,
    w: int = 16,
    half_extent: float = 0.015,
    z: float = 0.0,
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0),
    mask_border: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a flat ``(H, W, 3)`` sensor pad in meters centered on ``(0, 0, z)``."""
    xs = np.linspace(-half_extent, half_extent, w, dtype=np.float32)
    ys = np.linspace(-half_extent, half_extent, h, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx, gy, np.full_like(gx, z)], axis=-1)
    nrm = np.broadcast_to(np.asarray(normal, dtype=np.float32), (h, w, 3)).copy()
    if mask_border:
        pts[0, :] = 0.0
        pts[-1, :] = 0.0
        nrm[0, :] = 0.0
        nrm[-1, :] = 0.0
    return pts, nrm


# ── Pure math: quantization & blur parity with sharpa-tacmap ───────────────────────────────────────


def test_deform_quantize_and_dequantize_match_sharpa_breakpoints():
    """Below 0.5 mm: 5 um/level (0..99). At/above 0.5 mm: 30 um/level (100..255), saturating at 5.15 mm."""
    depths_mm = torch.tensor([0.0, 0.005, 0.25, 0.4999, 0.5, 0.53, 2.0, 5.15, 10.0])
    levels = deform_quantize(depths_mm * 1e-3)
    assert levels.dtype == torch.uint8
    assert levels.tolist() == [0, 1, 50, 99, 100, 101, 150, 255, 255]

    recovered_mm = deform_dequantize(torch.tensor([0, 1, 50, 100, 101, 150, 255], dtype=torch.uint8)) * 1e3
    assert recovered_mm.tolist() == pytest.approx([0.0, 0.005, 0.25, 0.5, 0.53, 2.0, 5.15], abs=1e-5)


def test_blur_deform_map_matches_scipy_reference_bit_for_bit():
    """Separable GPU Gaussian blur matches Sharpa's 9x9 sigma=1.5 mirror-padded uint8 blur exactly."""
    rng = np.random.default_rng(42)
    img_np = rng.integers(0, 256, size=(2, 64, 48), dtype=np.uint8)

    k = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
    k /= k.sum()
    expected = np.empty_like(img_np)
    for i in range(img_np.shape[0]):
        x = img_np[i].astype(np.float32)
        x = ndimage.correlate1d(x, k, axis=-1, mode="mirror")
        x = ndimage.correlate1d(x, k, axis=-2, mode="mirror")
        expected[i] = np.clip(np.rint(x), 0, 255).astype(np.uint8)

    actual = blur_deform_map(torch.from_numpy(img_np), kernel_size=9, sigma=1.5).numpy()
    assert actual.dtype == np.uint8
    np.testing.assert_array_equal(actual, expected)


# ── Geometric accuracy & two-pass inside test on real Genesis scenes ───────────────────────────────


def test_flat_box_penetration_and_two_pass_outside_rejection():
    """A pad penetrating a box measures exact depth; a box in front (with a wall behind) reads strictly zero.

    The pad sits at z=0.50 with outward normal +z (inward ray along -z):
    - ``penetrating_box`` spans z in [0.498, 0.518] -> pixels at z=0.50 lie 2.0 mm above its bottom face at z=0.498,
      so the inward (-z) ray exits at exactly t1 = 0.002 m.
    - ``front_box`` sits 2 mm ahead of the pad along -z (z in [0.478, 0.498], pad is outside it) while ``rear_wall``
      sits behind the pad (z in [0.510, 0.530]) to verify Pass 2 checks the hit geom alone and never false-triggers on
      unrelated geometry behind the fingertip.
    """
    pts, nrm = _flat_pad_grid(h=16, w=16, half_extent=0.015, z=0.0, normal=(0.0, 0.0, 1.0))

    env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=1, sim_dt=0.01, decimation=1),
            scene_options=SceneOptions(
                penetrating_box=BoxOptions(size=(0.1, 0.1, 0.02), default_root_pos=(0.0, 0.0, 0.507985), fixed=True),
                front_box=BoxOptions(size=(0.1, 0.1, 0.02), default_root_pos=(0.5, 0.0, 0.488), fixed=True),
                rear_wall=BoxOptions(size=(0.1, 0.1, 0.02), default_root_pos=(0.5, 0.0, 0.520), fixed=True),
            ),
            sensors_options=SensorsOptions(
                pad_pen_raw=SensorOptions(
                    sensor=Tacmap(points=pts, normals=nrm, pos_offset=(0.0, 0.0, 0.500), blur=False)
                ),
                pad_pen_blur=SensorOptions(
                    sensor=Tacmap(points=pts, normals=nrm, pos_offset=(0.0, 0.0, 0.500), blur=True)
                ),
                pad_outside=SensorOptions(
                    sensor=Tacmap(points=pts, normals=nrm, pos_offset=(0.5, 0.0, 0.500), blur=False)
                ),
            ),
        )
    )
    try:
        env.step()
        depth_pen = env.sensors["pad_pen_raw"].sensor.read_depth()[0]
        raw_u8 = env.sensors["pad_pen_raw"].read()[0]
        blur_u8 = env.sensors["pad_pen_blur"].read()[0]
        depth_out = env.sensors["pad_outside"].sensor.read_depth()[0]
        out_u8 = env.sensors["pad_outside"].read()[0]

        assert depth_pen.shape == (16, 16)
        assert raw_u8.dtype == torch.uint8
        torch.testing.assert_close(depth_pen, torch.full((16, 16), 0.002015, device=env.device), atol=1e-5, rtol=1e-4)
        # 2.015 mm -> 150.5 -> truncated to level 150 in Sharpa's quantization table.
        assert torch.equal(raw_u8, deform_quantize(depth_pen))
        assert torch.equal(raw_u8, torch.full((16, 16), 150, dtype=torch.uint8, device=env.device))
        assert torch.equal(blur_u8, blur_deform_map(raw_u8))
        # Outside pad must be strictly zero even though front_box is within max_distance and rear_wall is behind it.
        assert float(depth_out.max()) == 0.0
        assert int(out_u8.max()) == 0
    finally:
        env.destroy()


def test_sphere_indentation_matches_spherical_cap_profile():
    """A sphere pressed into a flat pad produces the exact analytical spherical-cap penetration depth."""
    radius = 0.020
    indent = 0.003  # 3 mm indentation
    pts, nrm = _flat_pad_grid(h=24, w=24, half_extent=0.015, z=0.0, normal=(0.0, 0.0, 1.0))

    # Pad at z=0.500, inward ray -z; sphere center at z = 0.500 + (radius - indent) so its bottom cap dips to 0.497.
    env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=1, sim_dt=0.01, decimation=1),
            scene_options=SceneOptions(
                ball=SphereOptions(radius=radius, default_root_pos=(0.0, 0.0, 0.500 + radius - indent), fixed=True)
            ),
            sensors_options=SensorsOptions(
                pad=SensorOptions(sensor=Tacmap(points=pts, normals=nrm, pos_offset=(0.0, 0.0, 0.500), blur=False))
            ),
        )
    )
    try:
        env.step()
        depth = env.sensors["pad"].sensor.read_depth()[0].cpu().numpy()
        r2 = pts[..., 0] ** 2 + pts[..., 1] ** 2
        inside = r2 < (radius**2 - (radius - indent) ** 2)
        expected = np.where(inside, np.sqrt(np.maximum(radius**2 - r2, 0.0)) - (radius - indent), 0.0)
        # Genesis tessellates a sphere into a triangle mesh, so allow ~0.15 mm chord approximation error.
        assert float(depth.max()) == pytest.approx(indent, abs=1.5e-4)
        np.testing.assert_allclose(depth, expected, atol=2.5e-4)
        assert float(depth[0, 0]) == 0.0  # corner pixel is outside the contact patch
    finally:
        env.destroy()


# ── Multi-env batching, attachment, dynamic offsets, link filtering, noise, history ────────────────


def test_batched_envs_link_attachment_filtering_and_dynamic_offset():
    """Verify per-env isolation, link-local offsets, filter_link_names, depth_noise, and history_length."""
    pts, nrm = _flat_pad_grid(h=12, w=12, half_extent=0.010, z=0.0, normal=(0.0, 0.0, 1.0), mask_border=True)
    tilt_x90 = (math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0)  # +90 deg about X: local +Z maps to world -Y

    env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=3, sim_dt=0.01, decimation=1),
            scene_options=SceneOptions(
                carrier=BoxOptions(
                    size=(0.04, 0.04, 0.04), default_root_pos=(0.0, 0.0, 0.5), default_root_quat=tilt_x90, fixed=True
                ),
                target=BoxOptions(size=(0.1, 0.02, 0.1), default_root_pos=(0.0, 0.0, 0.5)),
            ),
            sensors_options=SensorsOptions(
                pad=SensorOptions(
                    sensor=Tacmap(points=pts, normals=nrm, pos_offset=(0.0, 0.0, 0.02), blur=False),
                    attach_entity_name="carrier",
                ),
                pad_filtered=SensorOptions(
                    sensor=Tacmap(points=pts, normals=nrm, pos_offset=(0.0, 0.0, 0.02), blur=False),
                    attach_entity_name="carrier",
                    filter_link_names=["target"],
                ),
                pad_noisy=SensorOptions(
                    sensor=Tacmap(
                        points=pts,
                        normals=nrm,
                        pos_offset=(0.0, 0.0, 0.02),
                        blur=False,
                        depth_noise=5e-4,
                        history_length=2,
                    ),
                    attach_entity_name="carrier",
                ),
            ),
        )
    )
    try:
        # With carrier tilted +90 deg about X and pos_offset=(0, 0, 0.02), pad center is at world y = -0.02,
        # outward normal = world -Y, inward ray = world +Y. Place target (y thickness 0.02) per env:
        #   env 0: clear (y = +0.10) -> depth 0
        #   env 1: spans y in [-0.038, -0.018] -> pad at y=-0.02 is 2 mm from +Y exit at -0.018 -> depth 2 mm
        #   env 2: spans y in [-0.039, -0.019] -> pad at y=-0.02 is 1 mm from +Y exit at -0.019 -> depth 1 mm
        pos = torch.tensor([[0.0, 0.100, 0.5], [0.0, -0.028, 0.5], [0.0, -0.029, 0.5]], device=env.device)
        env.entities["target"].set_pos(pos)
        env.step()

        # Compare relative ordering and exact interior depth against the stepped target y.
        target_y = env.entities["target"].get_pos(relative=False)[:, 1]
        depth = env.sensors["pad"].sensor.read_depth()  # (3, 12, 12)
        interior = depth[:, 1:-1, 1:-1]

        assert float(interior[0].max()) == 0.0
        # Target +Y face is at target_y + 0.01; pad sits at y = -0.02; inward (+Y) exits at target_y + 0.03.
        expected_1 = float(target_y[1] + 0.01 + 0.02)
        expected_2 = float(target_y[2] + 0.01 + 0.02)
        torch.testing.assert_close(
            interior[1], torch.full((10, 10), expected_1, device=env.device), atol=1e-4, rtol=1e-3
        )
        torch.testing.assert_close(
            interior[2], torch.full((10, 10), expected_2, device=env.device), atol=1e-4, rtol=1e-3
        )
        # Masked border rows remain strictly zero.
        assert float(depth[:, 0, :].max()) == 0.0
        assert float(depth[:, -1, :].max()) == 0.0

        # Filtered sensor ignores `target` completely across all envs.
        assert int(env.sensors["pad_filtered"].read().max()) == 0

        # Noisy sensor with history_length=2 returns (B, 2, H, W); GT matches clean pad, border stays 0 even with noise.
        noisy_read = env.sensors["pad_noisy"].read()
        noisy_gt = env.sensors["pad_noisy"].read_ground_truth()
        assert noisy_read.shape == (3, 2, 12, 12)
        assert noisy_gt.shape == (3, 2, 12, 12)
        assert torch.equal(noisy_gt[:, 0], env.sensors["pad"].read())
        assert int(noisy_read[:, 0, 0, :].max()) == 0  # invalid border pixels stay zero under noise

        # Dynamic set_pos_offset shifts the sensing surface away from the target (local +Z moves world -Y).
        env.sensors["pad"].set_pos_offset((0.0, 0.0, 0.05))
        env.entities["target"].set_pos(pos)
        env.step()
        assert int(env.sensors["pad"].read().max()) == 0

        # Reset clears the depth buffer for reset envs cleanly.
        env.sensors["pad"].set_pos_offset((0.0, 0.0, 0.02))
        env.reset(envs_idx=[1])
        assert float(env.sensors["pad"].sensor.read_depth()[1].max()) == 0.0
    finally:
        env.destroy()


# ── File loading, preset + map_dir, JSON config round-trip, and SharpaWave integration ─────────────


def test_file_loading_preset_map_dir_and_config_round_trip(tmp_path):
    """Maps load from .npy files (mm) via points_path/normals_path or preset+map_dir and survive JSON serialization."""
    pts_m, nrm = _flat_pad_grid(h=10, w=10, half_extent=0.008, z=0.0, normal=(0.0, 0.0, 1.0))
    pts_mm = pts_m * 1e3

    for p_repo, n_repo in SHARPA_TACMAP_PRESETS.values():
        np.save(tmp_path / os.path.basename(p_repo), pts_mm)
        np.save(tmp_path / os.path.basename(n_repo), nrm)

    p_4f = str(tmp_path / os.path.basename(SHARPA_TACMAP_PRESETS["4F"][0]))
    n_4f = str(tmp_path / os.path.basename(SHARPA_TACMAP_PRESETS["4F"][1]))

    cfg = EdenConfig(
        env_options=EnvOptions(num_envs=1, sim_dt=0.01, decimation=1),
        scene_options=SceneOptions(
            slab=BoxOptions(size=(0.1, 0.1, 0.02), default_root_pos=(0.0, 0.0, 0.5085), fixed=True)
        ),
        sensors_options=SensorsOptions(
            by_preset=SensorOptions(
                sensor=Tacmap(preset="4F", map_dir=str(tmp_path), pos_offset=(0.0, 0.0, 0.500), blur=False)
            ),
            by_path=SensorOptions(
                sensor=Tacmap(points_path=p_4f, normals_path=n_4f, pos_offset=(0.0, 0.0, 0.500), blur=False)
            ),
        ),
    )
    cfg_path = tmp_path / "tacmap_config.json"
    cfg.save_as_file(str(cfg_path))
    reloaded = EdenConfig.load_from_file(str(cfg_path))

    env = build_env(reloaded)
    try:
        env.step()
        d_preset = env.sensors["by_preset"].sensor.read_depth()[0]
        d_path = env.sensors["by_path"].sensor.read_depth()[0]
        torch.testing.assert_close(d_preset, d_path)
        torch.testing.assert_close(d_preset, torch.full((10, 10), 0.0015, device=env.device), atol=1e-5, rtol=1e-4)
    finally:
        env.destroy()


def test_sharpa_wave_elastomer_links_and_dp_attachment_parity(tmp_path):
    """SharpaWave_R.with_elastomer_links() keeps elastomer links; attach_to='elastomer' and 'dp' match poses."""
    # Stock defaults remain unchanged so KukaSharpa and existing configs are unaffected.
    assert SharpaWave_R().links_to_keep == [
        "right_thumb_fingertip",
        "right_index_fingertip",
        "right_middle_fingertip",
        "right_ring_fingertip",
        "right_pinky_fingertip",
    ]
    assert SharpaWave_L().links_to_keep == [
        "left_thumb_fingertip",
        "left_index_fingertip",
        "left_middle_fingertip",
        "left_ring_fingertip",
        "left_pinky_fingertip",
    ]

    hand_opt = SharpaWave_R.with_elastomer_links(is_fixed_base=True, default_root_pos=(0.0, 0.0, 0.5))
    for link in SharpaWave_R.elastomer_links:
        assert link in hand_opt.links_to_keep

    pts_mm = np.zeros((4, 4, 3), dtype=np.float32)
    pts_mm[..., 1] = -20.0  # -20 mm along elastomer Y (on the fingertip pad)
    nrm = np.broadcast_to(np.array([0.0, 0.0, 1.0], dtype=np.float32), (4, 4, 3)).copy()
    for p_repo, n_repo in SHARPA_TACMAP_PRESETS.values():
        np.save(tmp_path / os.path.basename(p_repo), pts_mm)
        np.save(tmp_path / os.path.basename(n_repo), nrm)

    sensors_el = sharpa_tacmap_sensors(
        "hand",
        side="right",
        fingers=("thumb", "index"),
        attach_to="elastomer",
        prefix="el_",
        map_dir=str(tmp_path),
        blur=False,
    )
    sensors_dp = sharpa_tacmap_sensors(
        "hand",
        side="right",
        fingers=("thumb", "index"),
        attach_to="dp",
        prefix="dp_",
        map_dir=str(tmp_path),
        blur=False,
    )

    env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=1, sim_dt=0.01, decimation=1),
            scene_options=SceneOptions(hand=hand_opt),
            sensors_options=SensorsOptions(**sensors_el, **sensors_dp),
        )
    )
    try:
        env.step()
        for finger in ("thumb", "index"):
            pos_el = env.sensors[f"el_{finger}"].get_pos()
            pos_dp = env.sensors[f"dp_{finger}"].get_pos()
            quat_el = env.sensors[f"el_{finger}"].get_quat()
            quat_dp = env.sensors[f"dp_{finger}"].get_quat()
            torch.testing.assert_close(pos_el, pos_dp, atol=1e-5, rtol=1e-5)
            # q and -q represent the same orientation.
            dot = float((quat_el * quat_dp).sum().abs())
            assert dot == pytest.approx(1.0, abs=1e-5)
    finally:
        env.destroy()


def test_delay_and_batched_blur_groups():
    """Delay buffers uint8 readings properly and matching blurred sensors merge into one blur group."""
    pts, nrm = _flat_pad_grid(h=12, w=12, half_extent=0.01, z=0.0, normal=(0.0, 0.0, 1.0))
    env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=1, sim_dt=0.01, decimation=1),
            scene_options=SceneOptions(
                slab=BoxOptions(size=(0.1, 0.1, 0.02), default_root_pos=(0.0, 0.0, 0.60), fixed=True),
            ),
            sensors_options=SensorsOptions(
                delayed=SensorOptions(
                    sensor=Tacmap(
                        points=pts,
                        normals=nrm,
                        pos_offset=(0.0, 0.0, 0.50),
                        blur=True,
                        blur_kernel_size=5,
                        blur_sigma=1.0,
                        delay=0.02,
                    )
                ),
                peer=SensorOptions(
                    sensor=Tacmap(
                        points=pts,
                        normals=nrm,
                        pos_offset=(0.0, 0.0, 0.50),
                        blur=True,
                        blur_kernel_size=5,
                        blur_sigma=1.0,
                    )
                ),
                raw=SensorOptions(sensor=Tacmap(points=pts, normals=nrm, pos_offset=(0.0, 0.0, 0.50), blur=False)),
            ),
        )
    )
    try:
        meta = env.sensors["delayed"].sensor._array
        # First two sensors (delayed, peer) merge into one blurred group; raw is its own unblurred group.
        assert len(meta.blur_groups) == 2
        assert meta.blur_groups[0][:5] == (0, 2, 12, 12, True)
        assert meta.blur_groups[1][:5] == (2, 3, 12, 12, False)

        # Step 1: slab far away -> all zero.
        env.step()
        assert int(env.sensors["delayed"].read().max()) == 0
        assert int(env.sensors["delayed"].read_ground_truth().max()) == 0

        # Step 2: move slab to indent pad by 2 mm -> ground truth sees contact immediately, delayed still 0.
        env.entities["slab"].set_pos(torch.tensor([[0.0, 0.0, 0.508]], device=env.device))
        env.step()
        gt = env.sensors["delayed"].read_ground_truth()
        assert int(gt.max()) > 0
        assert int(env.sensors["delayed"].read().max()) == 0
        assert int(env.sensors["peer"].read().max()) > 0

        # Step 3: 1 step later -> still 0 (delay = 2 steps).
        env.step()
        assert int(env.sensors["delayed"].read().max()) == 0

        # Step 4: 2 steps later -> delayed output now matches ground truth.
        env.step()
        torch.testing.assert_close(env.sensors["delayed"].read(), gt)
    finally:
        env.destroy()


# ── Fail-fast option validation ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"preset": "4F", "points_path": "a.npy", "normals_path": "b.npy"},
        {"points_path": "a.npy"},
        {"normals_path": "b.npy"},
        {"map_dir": "/tmp", "points_path": "a.npy", "normals_path": "b.npy"},
        {"preset": "4F", "blur_kernel_size": 8},
        {"preset": "INVALID"},
        {"preset": "4F", "max_distance": 0.0},
        {"points": np.zeros((2, 2, 3)), "normals": np.zeros((2, 2, 3))},
        {"points": np.zeros((2, 2, 3)), "normals": np.ones((2, 3, 3))},
        {"points": np.full((2, 2, 3), np.nan), "normals": np.ones((2, 2, 3))},
    ],
)
def test_tacmap_options_reject_invalid_configurations(kwargs):
    """Invalid option combinations raise GenesisException at construction rather than at build or step."""
    with pytest.raises(gs.GenesisException):
        Tacmap(**kwargs)


def test_overlapping_targets_pick_maximum_verified_depth():
    """When two targets overlap the same pad pixels, Tacmap reports the deepest verified penetration."""
    pts, nrm = _flat_pad_grid(h=8, w=8, half_extent=0.01, z=0.0, normal=(0.0, 0.0, 1.0))
    # Pad at z=0.50, inward ray -z:
    # - shallow box spans z in [0.499, 0.519] -> 1 mm penetration
    # - deep box spans z in [0.496, 0.516] -> 4 mm penetration
    env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=1, sim_dt=0.01, decimation=1),
            scene_options=SceneOptions(
                shallow=BoxOptions(size=(0.1, 0.1, 0.02), default_root_pos=(0.0, 0.0, 0.509), fixed=True),
                deep=BoxOptions(size=(0.1, 0.1, 0.02), default_root_pos=(0.0, 0.0, 0.506), fixed=True),
            ),
            sensors_options=SensorsOptions(
                pad=SensorOptions(sensor=Tacmap(points=pts, normals=nrm, pos_offset=(0.0, 0.0, 0.500), blur=False)),
                pad_no_deep=SensorOptions(
                    sensor=Tacmap(points=pts, normals=nrm, pos_offset=(0.0, 0.0, 0.500), blur=False),
                    filter_link_names=["deep"],
                ),
            ),
        )
    )
    try:
        env.step()
        torch.testing.assert_close(
            env.sensors["pad"].sensor.read_depth()[0],
            torch.full((8, 8), 0.004, device=env.device),
            atol=1e-5,
            rtol=1e-4,
        )
        torch.testing.assert_close(
            env.sensors["pad_no_deep"].sensor.read_depth()[0],
            torch.full((8, 8), 0.001, device=env.device),
            atol=1e-5,
            rtol=1e-4,
        )
    finally:
        env.destroy()


def test_debug_markers_multi_env_and_history():
    """Debug marker updates read the newest history frame and handle None, subset, and empty envs_idx."""
    pts, nrm = _flat_pad_grid(h=8, w=8, half_extent=0.01, z=0.0, normal=(0.0, 0.0, 1.0))
    env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=2, sim_dt=0.01, decimation=1),
            scene_options=SceneOptions(
                slab=BoxOptions(size=(0.1, 0.1, 0.02), default_root_pos=(0.0, 0.0, 0.600), fixed=True),
            ),
            sensors_options=SensorsOptions(
                pad=SensorOptions(
                    sensor=Tacmap(
                        points=pts,
                        normals=nrm,
                        pos_offset=(0.0, 0.0, 0.500),
                        blur=False,
                        history_length=2,
                        draw_debug=True,
                    )
                ),
            ),
        )
    )
    try:
        # Step 1: slab is far away -> newest and oldest history slots are both 0.
        env.step()
        arr = env.sensors["pad"].sensor._array
        markers = arr._update_markers((), None)
        assert len(markers) == 1
        assert markers[0].pos.shape == (2, 1, 3)
        assert markers[0].radius == pytest.approx(0.005, abs=1e-6)
        torch.testing.assert_close(
            markers[0].pos[:, 0, :],
            torch.tensor([[0.0, 0.0, 0.5], [0.0, 0.0, 0.5]], device=env.device),
            atol=1e-5,
            rtol=1e-5,
        )

        # Step 2: indent slab -> newest history slot (index 0) is > 0 while oldest slot (index 1) is still 0.
        env.entities["slab"].set_pos(torch.tensor([[0.0, 0.0, 0.508], [0.0, 0.0, 0.508]], device=env.device))
        env.step()
        env_idx = torch.tensor([1], dtype=gs.tc_int, device=env.device)
        markers2 = arr._update_markers(markers, env_idx)
        assert markers2[0].radius > 0.007  # reflects newest frame (> 0), not stale frame 1 (0)

        # Empty envs_idx must not crash on reading.max().
        empty_idx = torch.empty((0,), dtype=gs.tc_int, device=env.device)
        markers3 = arr._update_markers(markers2, empty_idx)
        assert markers3[0].radius == pytest.approx(0.005, abs=1e-6)
    finally:
        env.destroy()


def test_sensor_read_observation_term_integration():
    """Tacmap plugs cleanly into Eden's SensorRead observation term."""
    from eden import observations
    from eden.envs.base import RLEnvBase
    from eden.options import ObservationGroupOptions, ObservationManagerOptions
    from eden.utils.configs import EdenRLConfig

    pts, nrm = _flat_pad_grid(h=6, w=8, half_extent=0.01, z=0.0, normal=(0.0, 0.0, 1.0))
    cfg = EdenRLConfig(
        env_options=EnvOptions(num_envs=2, sim_dt=0.01, decimation=1),
        scene_options=SceneOptions(
            slab=BoxOptions(size=(0.1, 0.1, 0.02), default_root_pos=(0.0, 0.0, 0.508), fixed=True),
        ),
        sensors_options=SensorsOptions(
            pad=SensorOptions(sensor=Tacmap(points=pts, normals=nrm, pos_offset=(0.0, 0.0, 0.500), blur=False)),
        ),
        observation_options=ObservationManagerOptions(
            policy=ObservationGroupOptions(
                enable_corruption=False,
                tactile=observations.SensorRead.configure(sensor_names=["pad"]),
            )
        ),
    )
    env = RLEnvBase.from_config(cfg)
    env.build()
    try:
        obs, _ = env.reset()
        assert obs["policy"].shape == (2, 48)
        obs, _, _, _, _ = env.step(torch.zeros((2, 0), device=env.device))
        assert obs["policy"].shape == (2, 48)
        assert float(obs["policy"].min()) > 0.0
    finally:
        env.destroy()


def test_blur_deform_map_validates_inputs_and_missing_files_raise():
    """blur_deform_map rejects bad kernel_size/sigma/ndim and load_map raises FileNotFoundError."""
    img = torch.zeros((8, 8), dtype=torch.uint8)
    with pytest.raises(ValueError, match="at least 2 dimensions"):
        blur_deform_map(torch.zeros((8,), dtype=torch.uint8))
    with pytest.raises(ValueError, match="odd positive"):
        blur_deform_map(img, kernel_size=4)
    with pytest.raises(ValueError, match="odd positive"):
        blur_deform_map(img, kernel_size=0)
    with pytest.raises(ValueError, match="finite and positive"):
        blur_deform_map(img, sigma=0.0)
    with pytest.raises(ValueError, match="finite and positive"):
        blur_deform_map(img, sigma=float("nan"))

    with pytest.raises(FileNotFoundError, match="points_path"):
        Tacmap(points_path="/nonexistent/p.npy", normals_path="/nonexistent/n.npy").load_map()


def test_env_last_gpu_layout_matches_env_first_and_resets():
    """The coalesced env-last GPU depth layout matches CPU env-first bit-for-bit and supports partial reset."""
    pts, nrm = _flat_pad_grid(h=8, w=8, half_extent=0.01, z=0.0, normal=(0.0, 0.0, 1.0))
    env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=3, sim_dt=0.01, decimation=1),
            scene_options=SceneOptions(
                slab=BoxOptions(
                    size=(0.1, 0.1, 0.02),
                    default_root_pos=(0.0, 0.0, 0.508),
                    fixed=True,
                    batch_fixed_verts=True,
                ),
            ),
            sensors_options=SensorsOptions(
                pad=SensorOptions(sensor=Tacmap(points=pts, normals=nrm, pos_offset=(0.0, 0.0, 0.500), blur=True)),
            ),
        )
    )
    try:
        env.entities["slab"].set_pos(
            torch.tensor([[0.0, 0.0, 0.600], [0.0, 0.0, 0.508], [0.0, 0.0, 0.507]], device=env.device)
        )
        env.step()
        d_env_first = env.sensors["pad"].sensor.read_depth()
        q_env_first = env.sensors["pad"].read()

        arr = env.sensors["pad"].sensor._array
        arr._is_env_first = False
        arr._depth_raw = torch.zeros((arr._depth_buf.shape[1], arr.n_envs_), dtype=gs.tc_float, device=gs.device)
        arr._depth_buf = arr._depth_raw.transpose(0, 1)
        env.step()

        torch.testing.assert_close(env.sensors["pad"].sensor.read_depth(), d_env_first)
        assert torch.equal(env.sensors["pad"].read(), q_env_first)

        # Partial reset through the transposed view zeroes only env 1.
        arr.reset(envs_idx=[1])
        d_after_reset = env.sensors["pad"].sensor.read_depth()
        assert float(d_after_reset[1].max()) == 0.0
        torch.testing.assert_close(d_after_reset[2], d_env_first[2])
    finally:
        env.destroy()


def test_link_specific_filter_link_names_on_articulated_entity():
    """filter_link_names=['entity/link'] masks only the named link while keeping sibling links sensed."""
    pts, nrm = _flat_pad_grid(h=8, w=8, half_extent=0.002, z=0.0, normal=(0.0, 0.0, -1.0))
    hand_opt = SharpaWave_R.with_elastomer_links(is_fixed_base=True, default_root_pos=(0.0, 0.0, 0.25))

    # Build once to read the index elastomer dome apex (which extends above `right_index_DP`), then place two static
    # pads inside that tip with normal=-Z (inward ray +Z exits only `right_index_elastomer`, missing `right_index_DP`):
    # one filtering `hand/right_index_elastomer`, one filtering a different finger (`hand/right_thumb_elastomer`).
    probe = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=1, sim_dt=0.01, decimation=1),
            scene_options=SceneOptions(hand=hand_opt),
        )
    )
    try:
        el_aabb = probe.entities["hand"].get_link("right_index_elastomer").geoms[0].get_AABB()[0].cpu().numpy()
        center_xy = 0.5 * (el_aabb[0, :2] + el_aabb[1, :2])
        pad_pos = (float(center_xy[0]), float(center_xy[1]), float(el_aabb[1, 2]) - 0.0004)
    finally:
        probe.destroy()

    env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=1, sim_dt=0.01, decimation=1),
            scene_options=SceneOptions(hand=hand_opt),
            sensors_options=SensorsOptions(
                filter_index=SensorOptions(
                    sensor=Tacmap(points=pts, normals=nrm, pos_offset=pad_pos, blur=False),
                    filter_link_names=["hand/right_index_elastomer"],
                ),
                filter_thumb=SensorOptions(
                    sensor=Tacmap(points=pts, normals=nrm, pos_offset=pad_pos, blur=False),
                    filter_link_names=["hand/right_thumb_elastomer"],
                ),
            ),
        )
    )
    try:
        env.step()
        assert float(env.sensors["filter_index"].sensor.read_depth().max()) == 0.0
        assert float(env.sensors["filter_thumb"].sensor.read_depth().max()) > 0.0
    finally:
        env.destroy()


def test_depth_noise_is_deterministic_under_rng_state():
    """Noisy Tacmap readings depend deterministically on (_rng_seed, _rng_step) rather than global torch RNG."""
    pts, nrm = _flat_pad_grid(h=8, w=8, half_extent=0.01, z=0.0, normal=(0.0, 0.0, 1.0))
    env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=2, sim_dt=0.01, decimation=1),
            scene_options=SceneOptions(
                slab=BoxOptions(size=(0.1, 0.1, 0.02), default_root_pos=(0.0, 0.0, 0.508), fixed=True),
            ),
            sensors_options=SensorsOptions(
                pad=SensorOptions(
                    sensor=Tacmap(points=pts, normals=nrm, pos_offset=(0.0, 0.0, 0.500), blur=False, depth_noise=5e-4),
                ),
            ),
        )
    )
    try:
        env.step()
        arr = env.sensors["pad"].sensor._array
        saved_step = arr._rng_step
        first = env.sensors["pad"].read().clone()

        # Replaying the same (_rng_seed, _rng_step) via env.step() after perturbing global torch RNG reproduces the
        # exact noisy reading (SensorArray.step() increments _rng_step before _update_cache()).
        torch.manual_seed(9999)
        _ = torch.randn(128)
        arr._rng_step = saved_step - 1
        env.step()
        replayed = env.sensors["pad"].read().clone()
        assert torch.equal(first, replayed)

        # Advancing to the next step produces a different noisy draw.
        env.step()
        next_step = env.sensors["pad"].read().clone()
        assert not torch.equal(first, next_step)
    finally:
        env.destroy()


def test_unbatched_scene_and_destroy_releases_buffers():
    """Unbatched (n_envs=0) Genesis scenes return 2-D (H, W) tensors and destroy() clears array buffers."""
    pts, nrm = _flat_pad_grid(h=6, w=8, half_extent=0.01, z=0.0, normal=(0.0, 0.0, 1.0))
    scene = gs.Scene(show_viewer=False)
    scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.02), pos=(0.0, 0.0, 0.508), fixed=True))
    sensor = scene.add_sensor(
        None, Tacmap(points=pts, normals=nrm, pos_offset=(0.0, 0.0, 0.500), blur=False, draw_debug=True)
    )
    scene.build(n_envs=0)
    try:
        scene.step()
        assert sensor.read().shape == (6, 8)
        assert sensor.read_depth().shape == (6, 8)
        assert float(sensor.read_depth().max()) == pytest.approx(0.002, abs=1e-4)
        markers = sensor._array._update_markers((), None)
        assert len(markers) == 1
        assert markers[0].pos.shape == (1, 1, 3)
        arr = sensor._array
    finally:
        scene.destroy()
    assert arr._depth_buf.numel() == 0
    assert arr._entries == []


def test_sharpa_tacmap_sensors_validates_arguments():
    with pytest.raises(ValueError, match="preset"):
        sharpa_tacmap_sensors(preset="4F")
    with pytest.raises(ValueError, match="Unknown Sharpa finger"):
        sharpa_tacmap_sensors(fingers=("thumb", "sixth"))
    with pytest.raises(ValueError, match="Duplicate Sharpa finger"):
        sharpa_tacmap_sensors(fingers=("thumb", "thumb"))
    with pytest.raises(ValueError, match="euler_offset"):
        sharpa_tacmap_sensors(attach_to="dp", euler_offset=(0.0, 0.0, 0.0))
