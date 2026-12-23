# Mounted lights

A flashlight is a spot light attached to a robot link. The light follows the link,
including when RaiSim merges a fixed link into its parent. For a steerable beam,
mount it on the last link of a pan and tilt mechanism. The link supplies the
housing, mass and inertia. Adding a light alone has no effect on dynamics.

![A Go1 illuminates a warehouse aisle with two spotlights. The inset shows its RGB camera.](../../../rsc/docs/image/rayrai_mounted_lights.png)

## Describe a light in URDF

Put the light directly under `<robot>`. The example assumes a link named `head`.

```xml
<light name="front" type="spot" link="head" enabled="true">
  <origin xyz="0.12 0 0.05" rpy="0 0.1 0"/>
  <color rgb="1 0.9 0.8"/>
  <intensity value="2.5"/>
  <spot inner_angle="0.15" outer_angle="0.35"/>
  <range value="8"/>
  <shadow enabled="true"/>
</light>
```

The origin is relative to the link, in metres and radians. A light points along
local +X, with +Z up, like a RaiSim camera. A missing origin gives the link pose.
Names must be unique among the lights of one robot.

| Type | Shape |
| --- | --- |
| `spot` | Full brightness inside the inner half angle, fading to zero at the outer half angle. The defaults are 0.2 and 0.4 radians. Use 0 ≤ inner < outer < π/2. |
| `point` | Omnidirectional. Omit the `<spot>` element. |
| `area` | A rectangle facing +X. Replace `<spot>` with, for example, `<area size="0.4 0.1"/>` for a width of 0.4 m along Y and height of 0.1 m along Z. Both default to 0.1 m. |

Linear RGB channels lie in [0, 1] and default to white. Intensity is a nonnegative
renderer-relative multiplier, initially 1. Direct illumination attenuates with
distance and fades to zero over the final 10% of the range (default 20 m).
Lights start enabled and request shadows by default. The renderer selects shadow
casters within its budget.

## Control from C++

```cpp
raisim::LightDefinition beam;
beam.name = "front";
beam.link = "head";
beam.position = {0.12, 0., 0.05};
robot->setLights({beam});
const auto index = robot->getLightIndex("front");
robot->setLightColor(index, {1., 0.9, 0.8});
robot->setLightIntensity(index, 2.5);
robot->setLightEnabled("front", true);
raisim::Vec<3> position;
raisim::Mat<3, 3> orientation;
robot->getLightPose(index, position, orientation);
```

`getLightPose()` returns the world position and rotation. The first column of
the rotation gives the beam direction. `getLights()` exposes the definitions
with current commands. `setLights()` replaces the list and `setLights({})`
removes every light. Refresh cached indices after replacement. A failed
`getLightIndex()` returns `size_t(-1)`. Commands with an unknown name or
out-of-range index throw `std::out_of_range`.

## Control from Python

```python
import raisimpy as r

beam = r.LightDefinition()
beam.name, beam.link = "front", "head"
beam.type = r.LightDefinition.Type.SPOT
robot.setLights([beam])
robot.setLightEnabled("front", True)
robot.setLightIntensity("front", 2.5)
robot.setLightColor("front", [1.0, 0.9, 0.8])
position, rotation = robot.getLightPose(robot.getLightIndex("front"))
```

In Python, `getLights()` returns copies. Pass the edited list to `setLights()`
to change the mount, cone, size or range.

## Capture and replay

Light commands persist until changed. The next render or physics snapshot
picks them up even if physics has not advanced. With a running RaisimServer,
make changes under the world lock as for any other robot edits. World XML,
checkpoints and articulated joins retain the current light settings.

RayRai renders the beam in RGB and event cameras. Visible light leaves depth,
segmentation and thermal readings unchanged. A TCP viewer needs the mounted
lights protocol feature. Existing viewer lights take priority within the 16
additional light slots. `mountedLightCount()` reports how many robot lights
fit. For two shadowed spotlights, enable shadows and set `shadowedLightBudget`
to at least 3 to include the main light.

The [batch renderer](../rayrai/Sensors.md) shades each world with up to 16
enabled, nonzero lights in robot and definition order. It uses diffuse lighting
without shadows. The application controls their intensity separately from
the randomized directional light.

Try the [Go1 inspection example](../examples/rayrai/rayrai_mounted_lights.md).
