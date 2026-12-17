"""Tests for ``eden.extensions.retargeting.otretarget.probes``."""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from eden.extensions.retargeting.otretarget.probes import RigidProbes, covered


def test_probes_moved_to_the_link_they_are_fixed_to_keep_their_world_position_and_normal():
    """Link 2 is fixed to link 1: its probes, re-expressed on link 1, land where they were in every pose."""
    rng = np.random.default_rng(0)
    rot = Rotation.random(3, random_state=1).as_matrix()
    pos = rng.normal(size=(3, 3))
    local = rng.normal(size=(6, 3))
    normals = local / np.linalg.norm(local, axis=1, keepdims=True)
    probes = RigidProbes(local, normals, np.array([0, 1, 2, 2, 2, 1]), np.full(6, 0.1))
    moved = probes.moved_to(np.array([0, 1, 1]), pos, rot)

    np.testing.assert_array_equal(moved.carrier, [0, 1, 1, 1, 1, 1])
    np.testing.assert_allclose(moved.world(pos, rot), probes.world(pos, rot), atol=1e-12)
    np.testing.assert_allclose(
        np.einsum("nab,nb->na", rot[moved.carrier], moved.normals),
        np.einsum("nab,nb->na", rot[probes.carrier], probes.normals),
        atol=1e-12,
    )
    np.testing.assert_array_equal(moved.area, probes.area)

    # Turn link 1 and carry link 2 with it, as a fixed joint does: the moved probes follow.
    turn = Rotation.from_rotvec([0.3, -0.2, 0.5]).as_matrix()
    pos2, rot2 = pos.copy(), rot.copy()
    rot2[1], rot2[2] = turn @ rot[1], turn @ rot[2]
    pos2[2] = pos[1] + turn @ (pos[2] - pos[1])
    np.testing.assert_allclose(moved.world(pos2, rot2), probes.world(pos2, rot2), atol=1e-12)


def test_probes_on_links_that_keep_their_carrier_are_unchanged():
    local = np.arange(9.0).reshape(3, 3)
    probes = RigidProbes(local, np.eye(3), np.array([0, 1, 1]), np.ones(3))
    rot = np.repeat(np.eye(3)[None], 2, axis=0)
    moved = probes.moved_to(np.array([0, 1]), np.zeros((2, 3)), rot)
    np.testing.assert_array_equal(moved.local, local)
    np.testing.assert_array_equal(moved.carrier, probes.carrier)


def test_a_surface_point_is_covered_only_by_a_part_just_out_along_its_normal():
    """A pad 3 mm over a face covers the face under it: not past its edge, not the opposite face, and from 2.3 cm off
    only within a reach that long.
    """
    pad = trimesh.creation.box(extents=(1.0, 1.0, 0.002))
    pad.apply_translation((0.0, 0.0, 1.004))  # its underside 3 mm above the face z = 1
    points = np.array([[0.0, 0.0, 1.0], [0.9, 0.9, 1.0], [0.0, 0.0, -1.0]])
    normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    np.testing.assert_array_equal(covered(points, normals, pad, 0.01), [True, False, False])

    far = pad.copy()
    far.apply_translation((0.0, 0.0, 0.02))
    np.testing.assert_array_equal(covered(points, normals, far, 0.01), [False, False, False])
    np.testing.assert_array_equal(covered(points, normals, far, 0.03), [True, False, False])
    assert covered(np.zeros((0, 3)), np.zeros((0, 3)), pad, 0.01).shape == (0,)
