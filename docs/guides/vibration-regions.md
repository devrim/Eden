# Vibrating asset regions on Genesis links

Assign vibration to a triangle mesh or a patch within a mesh. The asset follows the pose
of a native Genesis link. Only selected vertices receive additional displacement.

## Try the recordings

```bash
uv run python examples/recipes/physics/vibrating_asset.py --case all --video
uv run python examples/recipes/physics/vibrating_asset.py --case drum --input renders/instruments/drum.glb --video
```

The first command creates all four inputs. The second uses a [previously exported instrument](resonance.md).
Use `-r` on a compute node to save GLB, NPZ and WAV. Copy the output directory to a machine with
FFmpeg and run with `--replay --case all` for the MP4s. The GLB is the input geometry.
The NPZ records the new rigid poses, contact forces, modal basis, coordinates and raw stereo pressure.

| Case | Selected node | Interaction |
| --- | --- | --- |
| Steel plate | `panel` | Genesis solves the ball collision. Contact forces excite the panel. |
| Curved gong | `dome` | A sloped face redirects the sphere sideways through two-way contact. |
| Drum | `batter` | The ball and drum exchange forces through the moving membrane. |
| Guitar | `board` | The same ball strikes the soundboard beside the bridge. |

Each demo uses a free 0.7 kg rectangular inertial proxy, zero gravity, a 17 mm radius sphere and a
0.5 ms rigid step. The proxy illustrates recoil and rotation. Its inertia is not fitted to the
instruments. The examples isolate one vibrating region each. The remaining geometry follows the
link, including the strings and rear head. Existing animation tracks in the input are ignored.
The camera shows world poses and magnified surface motion. Warm and cool colors indicate the
two displacement directions. The waveform and normalized stereo WAV use the unscaled motion.

## Select a region on your asset

```python
from eden.extensions.acoustics import Asset, Region, RigidVibration

asset = Asset("drum.glb")
print(list(asset.parts))
head, = asset.select(Region(node="batter", tension=2400, density=0.35, count=48))
print(head.frequency[:5])
```

Use triangle files supported by trimesh, such as GLB, OBJ or STL. The loader bakes the scene
hierarchy, then applies a scalar `scale` and an optional 4 by 4 `transform` into the **authored
link frame**. Supply lengths in metres. Match the collision proxy to this frame. Choose a mesh
with consistent outward winding, no degenerate triangles and sufficient interior vertices.
The API also works for curved surfaces. The recipe's four presets assume specific node names,
scale, placement and impact sites. Use the Python API for other assets.

Combine filters by intersection. Node and material use case-sensitive shell wildcards. Masks
use the original indices on each loaded node, before welding coincident positions. For example,
on the steel plate asset the following selects the right half.

```python
plate_asset = Asset("plate.glb")
panel = plate_asset.parts["panel"]
right = panel.vertices[:, 0] >= 0
patch, = plate_asset.select(Region(node="panel", vertices=right, rigidity=64, density=5))
```

- `vertices` requires all three vertices of a face. `faces` accepts one boolean per face.
  `bounds=((xmin, ymin, zmin), (xmax, ymax, zmax))` selects by triangle centroid.
- `material="Brass*"` matches imported material names. Vertex colors alone have no material name.
- By default, the perimeter is fixed, including holes. A boolean vertex mask in `pins` replaces
  this rule. Pin shared edges if neighboring faces should stay rigid.
- Specify tension in N/m, flexural rigidity in N m, or both, and areal density in kg/m².
  Each matching node gives an independent patch. Choose disjoint patches to avoid duplicating loads.

## Choose one coupling path per contact pair

Bind after the scene is built. Use one binding per patch and environment. Keep `dt * 48000`
integral and set `substeps=1` for native contact sampling.

```python
import numpy as np

binding = RigidVibration(head, body.links[0], env=0)
blocks = []
for _ in range(2000):
    scene.step()
    block = binding.contacts(other=ball, tolerance=0.003)
    blocks.append(block.acceleration)

stereo = head.listen(np.vstack(blocks))
xyz = binding.world_vertices(asset.parts["batter"].vertices)
```

Here `body` and `ball` are native entities and `asset` is the drum asset above.
The binding reads forces on the correct side of the link, transforms them into local coordinates
and projects the normal component onto nearby triangles. The solver already handled the rigid
impulse. This path is one-way and ignores contacts farther than the tolerance in metres.

For **two-way** interaction, disable Genesis collision between the tip and target, for example
using disjoint collision masks. Replace the loop body with the following.

```python
block = binding.sphere(ball.links[0], radius=0.017)
scene.step()
blocks.append(block.acceleration)
```

The sphere center can be offset in the tip link's authored frame with `offset=(x, y, z)`.
At each rigid step the adapter projects the tip onto the rest surface and predicts relative
normal motion using both links' linear and angular velocities. Each audio sample solves a
repulsive Hertz contact including modal displacement and velocity. The averaged force and
its opposite are applied at one world point, giving both links the corresponding moments.
Use small rigid steps relative to the impact duration. This split update handles one tip
on the outward face of a patch. It omits friction, edge contact and continuous collision detection.
Call `binding.reset()` when resetting its environment.

## Scope and cost

The surface uses lumped mass, a triangular stiffness operator and a squared Laplacian for
approximate bending. Closed surfaces discard the constant mode. This models small normal
motion and omits volumetric elasticity, tangential deformation and inertial coupling from
large rotations. The modal solve and contact adapter run on CPU, including synchronization
with GPU links. Use a decimated simulation mesh for large assets. Microphones are fixed in
the link frame and receive delayed monopole contributions. Room acoustics, scattering,
cavity feedback and Doppler shifts are outside this example.
