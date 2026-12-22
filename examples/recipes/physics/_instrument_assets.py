"""Original instrument meshes in metres. The same nodes are exported and deformed for video."""

import numpy as np
import trimesh as tm
from trimesh.exchange.gltf import export_glb
from scipy.interpolate import CubicSpline
from scipy.spatial import Delaunay
from shapely import Polygon, contains_xy

from eden.extensions.acoustics import Cavity, drumhead, mesh_plate, solve_modes, soundboard

BRASS = "#ecb451"
STEEL = "#bcc9d0"
WOOD = "#823d21"
EBONY = "#332127"
IVORY = "#fff1cf"
DEPTH = 0.15
BRIDGE = -0.084
HOLE = 0.065


def loop(n, r):
    angle = np.arange(n) * (2 * np.pi / n)
    return r * np.column_stack((np.cos(angle), np.sin(angle)))


def tube(p, q, r):
    return tm.creation.cylinder(radius=r, segment=[p, q], sections=12)


def box(p, size):
    return tm.creation.box(extents=size).apply_translation(p)


def bead(p, r):
    return tm.creation.icosphere(subdivisions=2, radius=r).apply_translation(p)


def ring(r, z, thick):
    return tm.creation.torus(
        major_radius=r, minor_radius=thick, major_sections=96, minor_sections=10
    ).apply_translation([0, 0, z])


def sheet(xy, faces, z=0.0):
    return tm.Trimesh(np.column_stack((xy, np.full(len(xy), z))), faces, process=False)


def add(scene, name, color, *parts):
    mesh = tm.util.concatenate(parts)
    mesh.visual.vertex_colors = (*bytes.fromhex(color[1:]), 255)
    scene.add_geometry(mesh, geom_name=name, node_name=name)


def drum():
    scene = tm.Scene()
    top = drumhead()
    bottom = drumhead(tension=1700)
    modes = solve_modes(top, Cavity(np.pi * 0.165**2 * DEPTH, 0), rear=bottom, depth=DEPTH, count=120)
    add(scene, "batter", IVORY, sheet(top.vertices, top.faces))
    add(scene, "resonant", "#9acea7", sheet(bottom.vertices, bottom.faces[:, ::-1], -DEPTH))
    add(
        scene,
        "shell",
        "#973824",
        tm.creation.annulus(r_min=0.161, r_max=0.167, height=DEPTH, sections=96).apply_translation([0, 0, -DEPTH / 2]),
    )
    add(scene, "hoops", STEEL, *(ring(0.167, z, 0.005) for z in (0, -DEPTH)))
    add(scene, "bands", BRASS, *(ring(0.167, z, 0.0018) for z in (-0.022, -DEPTH + 0.022)))
    for i, (x, y) in enumerate(loop(12, 0.174)):
        add(
            scene,
            f"lug{i}",
            STEEL,
            tube([x, y, -DEPTH], [x, y, 0], 0.003),
            tube([x, y, -0.101], [x, y, -0.049], 0.008),
            bead([x, y, 0], 0.005),
            bead([x, y, -DEPTH], 0.005),
        )
    add(
        scene,
        "stick",
        "#e8af6d",
        bead([0, 0, 0.008], 0.008),
        tube([0, 0, 0.008], [0.16, 0.17, 0.137], 0.005),
        tube([0.08, 0.085, 0.0725], [0.23, 0.244375, 0.1934375], 0.007),
    )
    return scene, modes


def guitar():
    scene = tm.Scene()
    # Periodic lower bout, waist and upper bout. Match the shell, rim and FEM boundary.
    half = np.array(
        [
            [0, -0.25],
            [0.115, -0.225],
            [0.184, -0.145],
            [0.18, -0.055],
            [0.125, 0.043],
            [0.15, 0.143],
            [0.105, 0.223],
            [0, 0.25],
        ]
    )
    knots = np.vstack([half, half[-2::-1] * [-1, 1]])
    t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(knots, axis=0), axis=1))]
    rim = CubicSpline(t, knots, bc_type="periodic")(np.linspace(0, t[-1], 112, endpoint=False))
    hole = loop(28, 0.045) + [0.0, HOLE]
    xy = np.mgrid[-0.2:0.2:0.014, -0.25:0.25:0.014].reshape(2, -1).T
    inside = contains_xy(Polygon(rim, [hole]).buffer(-0.009), *xy.T)
    plate = mesh_plate(xy[inside], rim, hole=hole, rigidity=22.0, areal_density=1.5)
    modes = solve_modes(plate, Cavity(0.012, np.pi * 0.045**2, 0.078, port_position=(0.0, HOLE, 0.0)))
    add(scene, "board", "#dda055", sheet(plate.vertices, plate.faces))
    side = tm.creation.extrude_polygon(Polygon(rim, [rim * 0.98]), 0.098, engine="earcut").apply_translation(
        [0, 0, -0.098]
    )
    back = tm.creation.extrude_polygon(Polygon(rim), 0.004, engine="earcut").apply_translation([0, 0, -0.102])
    add(scene, "body", WOOD, side, back)
    add(scene, "binding", IVORY, *(tube([*p, 0], [*q, 0], 0.002) for p, q in zip(rim, np.roll(rim, 1, axis=0))))
    add(
        scene,
        "rosette",
        EBONY,
        *(ring(r, 0.0007, 0.0013).apply_translation([0, HOLE, 0]) for r in (0.046, 0.051, 0.055)),
    )
    add(
        scene, "neck", WOOD, box([0, 0.39, -0.009], [0.063, 0.36, 0.027]), box([0, 0.626, -0.006], [0.084, 0.134, 0.02])
    )
    add(scene, "fingerboard", EBONY, box([0, 0.349, 0.005], [0.061, 0.433, 0.008]))
    add(scene, "bridge", EBONY, box([0, BRIDGE, 0.004], [0.148, 0.032, 0.008]))
    add(scene, "saddles", IVORY, *(box([0, y, 0.01], [0.061, 0.003, 0.006]) for y in (BRIDGE, BRIDGE + 0.65)))
    for i in range(1, 18):
        y = BRIDGE + 0.65 * 2 ** (-i / 12)
        add(scene, f"fret{i}", STEEL, box([0, y, 0.01], [0.062, 0.0013, 0.0015]))
        if i in (3, 5, 7, 9, 12, 15):
            add(scene, f"inlay{i}", IVORY, tube([0, y + 0.009, 0.009], [0, y + 0.009, 0.0095], 0.003))
    x = np.linspace(-0.026, 0.026, 6)
    for i, a in enumerate(x):
        y = 0.59 + min(i, 5 - i) * 0.037
        b = np.sign(a) * 0.027
        add(
            scene,
            f"tuner{i}",
            BRASS,
            tube([b, y, 0], [b, y, 0.017], 0.005),
            tube([b, y, -0.005], [b * 1.94, y, -0.005], 0.003),
            bead([b * 1.94, y, -0.005], 0.008),
            tube([a, BRIDGE + 0.65, 0.014], [b, y, 0.014], 0.0008),
        )
    points = np.column_stack((x, np.full(6, BRIDGE)))
    return scene, modes, points, np.full(6, 0.65), 0.014


def harp(length):
    scene = tm.Scene()
    modes = solve_modes(soundboard(width=0.38, height=0.16, nx=16, ny=7, thickness=0.003), Cavity(0.006, 0.002, 0.04))
    grid = np.mgrid[-0.19:0.19:49j, -0.08:0.08:21j].reshape(2, -1).T
    add(scene, "board", "#e4ae63", sheet(grid, Delaunay(grid).simplices))
    add(
        scene,
        "box",
        WOOD,
        box([0, 0, -0.097], [0.38, 0.16, 0.006]),
        *(box([s * 0.187, 0, -0.047], [0.006, 0.16, 0.094]) for s in (-1, 1)),
        *(box([0, s * 0.077, -0.047], [0.368, 0.006, 0.094]) for s in (-1, 1)),
    )
    x = (np.arange(len(length)) - (len(length) - 1) / 2) * 0.042
    arch = np.column_stack((x, length, np.full_like(x, 0.018)))
    add(scene, "arch", WOOD, *(tube(a, b, 0.021) for a, b in zip(arch[:-1], arch[1:])), *(bead(p, 0.021) for p in arch))
    for i in (0, len(length) - 1):
        a = np.sign(x[i]) * 0.179
        add(
            scene,
            f"pillar{i}",
            WOOD,
            tube([a, 0.04, 0.018], [a, length[i], 0.018], 0.019),
            tube([a, length[i], 0.018], arch[i], 0.02),
        )
        add(
            scene,
            f"cap{i}",
            BRASS,
            bead([a, length[i], 0.018], 0.024),
            tube([a, 0.04, 0.018], [a, 0.096, 0.018], 0.023),
        )
    for i, p in enumerate(arch):
        add(
            scene,
            f"peg{i}",
            BRASS,
            tube(p, p + [0, 0, 0.033], 0.006),
            bead([x[i], 0, 0.015], 0.008),
            tube([x[i], 0, 0], [x[i], 0, 0.017], 0.005),
        )
    return scene, modes, np.column_stack([x, np.zeros_like(x)]), length, 0.018


def strings(scene, points, length, z):
    edges = np.arange(64 * 8)
    next_edge = edges // 8 * 8 + (edges + 1) % 8
    faces = np.vstack(
        [np.column_stack((edges, next_edge, edges + 8)), np.column_stack((next_edge, next_edge + 8, edges + 8))]
    )
    for i, ((x, y), size) in enumerate(zip(points, length)):
        a, b = np.tile(loop(8, 0.001), (65, 1)).T
        vertices = np.column_stack((x + a, y + np.repeat(np.linspace(0, size, 65), 8), z + b))
        add(scene, f"string{i}", IVORY if i % 3 else BRASS, tm.Trimesh(vertices, faces[:, ::-1], process=False))


def deformation(parts, modes, data):
    drum = modes.rear is not None
    surfaces = {}
    for name, model in (("batter" if drum else "board", modes), ("resonant", modes.rear)):
        if model is None:
            continue
        # GLB stores float32 positions. Use exact FEM coordinates at boundaries.
        xy = model.surface.vertices
        if xy is None:
            xy = np.round(parts[name].vertices[:, :2], 6)
        if not np.allclose(xy, parts[name].vertices[:, :2], atol=6e-7):
            raise ValueError(f"Asset vertices for {name} do not match the modal surface.")
        surfaces[name] = data["q"] @ model.at(xy).T
    peak = max(max(abs(u).max() for u in surfaces.values()), 1e-10)
    gain = min(0.008 / peak, 250.0)
    return surfaces, peak, gain


def export(scene, modes, data, path):
    """Attach low-rank glTF morph targets to the same scene used for the full-resolution video."""
    surfaces, _, gain = deformation(scene.geometry, modes, data)
    n = len(data["indices"])

    def animate(buffers, tree):
        def accessor(values):
            values = np.asarray(values, dtype="<f4").reshape(-1, 3 if values.ndim == 2 else 1)
            index = len(tree["accessors"])
            key = f"motion{index}"
            tree["accessors"][key] = dict(
                bufferView=len(buffers),
                componentType=5126,
                count=len(values),
                type="VEC3" if values.shape[1] == 3 else "SCALAR",
                min=values.min(0).tolist(),
                max=values.max(0).tolist(),
            )
            buffers[key] = values.tobytes()
            return index

        channels = []
        samplers = []
        tree["animations"] = [dict(name="Vibration", channels=channels, samplers=samplers)]
        time = accessor(np.arange(n) / 50)
        for i, node in enumerate(tree["nodes"]):
            name = node.get("name", "")
            if name == "stick":
                offsets = data["points"][(np.arange(n) >= n // 2).astype(int)]
                values = np.column_stack([offsets, data["height"][data["indices"]]])
                target = "translation"
            elif name in surfaces or name.startswith("string"):
                # Compress vertex trajectories into at most eight spatial components.
                # Decompose string centerlines before expanding to tube vertices.
                string = name.startswith("string")
                if string:
                    motion = data["shape"][:, int(name[6:])].reshape(n, -1) * 4
                else:
                    motion = surfaces[name] * gain * (-1 if name == "resonant" else 1)
                u, s, v = np.linalg.svd(motion, full_matrices=False)
                rank = min(8, len(s))
                values = u[:, :rank].ravel()
                targets = []
                for axis in s[:rank, None] * v[:rank]:
                    delta = np.zeros_like(scene.geometry[name].vertices)
                    if string:
                        delta[:, ::2] = np.repeat(axis.reshape(2, -1).T, 8, axis=0)
                    else:
                        delta[:, 2] = axis
                    targets.append({"POSITION": accessor(delta)})
                tree["meshes"][node["mesh"]]["primitives"][0]["targets"] = targets
                target = "weights"
            else:
                continue
            channels.append(dict(sampler=len(samplers), target=dict(node=i, path=target)))
            samplers.append(dict(input=time, output=accessor(values), interpolation="STEP"))

    path.write_bytes(export_glb(scene, buffer_postprocessor=animate))
