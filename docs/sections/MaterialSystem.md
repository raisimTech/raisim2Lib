# Material System

**In RaiSim, material properties are defined per material pair.**

RaiSim currently utilizes seven material properties:

- **Coefficient of friction** ($\mu\ge 0$): Defines the frictional force applied between two contacting materials.
- **Coefficient of restitution** ($c_r\ge 0$): Determines the elasticity of the material pair.
- **Restitution threshold** ($r_{th}\ge 0$, m/s): Objects will not rebound if the impact velocity falls below this threshold.
- **Coefficient of static friction** ($\mu_{s}\ge \mu$): When specified, this defines the frictional force applied during near-zero relative velocity between contact points. By default, it equals the coefficient of friction.
- **Velocity threshold for static friction** ($v_s \ge 0$, m/s): Required when the coefficient of static friction is defined. If the relative velocity exceeds this value, static friction is disregarded. Otherwise, the effective coefficient of friction is interpolated between the static and dynamic coefficients.
- **Coefficient of rolling friction** ($\mu_r \ge 0$): Resists rotation that rolls a finite-radius body over a contact patch. It is disabled (zero) by default.
- **Coefficient of spinning friction** ($\mu_{spin} \ge 0$): Resists torsional rotation about the contact normal. It is disabled (zero) by default.

For an impact velocity $v_i$, the target bounce velocity is $c_r\max(0, v_i-r_{th})$.
The following graphs illustrate the effects of these material properties.

![](../../rsc/docs/image/materials.png)

Runnable examples are listed in [Examples](./Examples.md). The material API below applies
to any material name used by objects in the world.

A material name is assigned upon creation.
For instance:

```cpp
auto ball = world.addSphere(1, 1, "steel");
```

The `World` instance maintains a `MaterialManager` that stores all material pair properties.
Undefined material pairs utilize **default material properties**, which can be configured via `raisim::World::setDefaultMaterial`.
If default properties are not explicitly set, they default to \{$\mu=0.8$, $c_r=0$, $r_{th}=0.01$}
with $\mu_s=\mu$ and no rolling or spinning friction.

Material properties for a specific pair can be defined as follows:

```cpp
world.setMaterialPairProp("steel", "glass", 0.7, 0.1, 0.15);
```

The first two arguments specify the material names, followed by the coefficient of friction, coefficient of restitution, and restitution threshold.
The order of the material names is interchangeable.
This overload sets the static friction coefficient equal to the dynamic one, with a static-friction velocity threshold of 1e-3 m/s.

A seven-argument overload adds the static friction coefficient and its velocity threshold.
The nine-argument overload below also sets rolling and spinning friction:

```cpp
world.setMaterialPairProp(
    "rubber", "floor",
    0.9,    // dynamic friction mu
    0.0,    // restitution
    0.0,    // restitution threshold
    1.1,    // static friction mu_static
    1e-3,   // static-friction velocity threshold
    0.05,   // rolling friction mu_r
    0.02);  // spinning friction mu_spin
```

## Soft contact per point

Try the [sphere drop](examples/rayrai/rayrai_contact_drop.md) to compare
hard, linear and Hunt–Crossley contact. The [tilting block](examples/rayrai/rayrai_contact_corners.md)
shows how to override individual points. The [push and release demo](examples/rayrai/rayrai_contact_shear.md)
combines area-based pressure with elastic shear. All three run on desktop
and in the browser.

Rigid contacts are hard by default. A material pair can instead have a spring
and damper at **each detected point**, including contacts on articulated links.
For example, a 1 kg sphere supported by one point with stiffness 10,000 N/m
settles about 0.981 mm into a level plane under gravity of 9.81 m/s².
A level box of the same mass supported equally by four points settles about
0.245 mm. A change in the number of contacts changes the combined stiffness.

```cpp
world.setMaterialPairCompliance("sole", "floor", 10000., 100.);
world.setMaterialPairCompliance("ball", "floor", 200000., 1.5,
                                raisim::ContactCompliance::Model::HuntCrossley);
world.clearMaterialPairCompliance("sole", "floor");
```

The order of the materials is interchangeable. Friction, including anisotropic
sliding and rolling or spinning resistance, is configured independently.
While compliance is active the spring and damper govern rebound. Restitution
and the global position correction do not add a second bounce. Clearing
compliance restores the ordinary hard-contact response.

For a positive overlap $x$ and normal separation speed $v$, the models are

| Model | Compressive force | Stiffness | Damping |
| --- | --- | --- | --- |
| Linear | $\max(0, k x - c v)$ | N/m | N s/m |
| Hunt–Crossley | $k x^{3/2} \max(0, 1 - c v)$ | N/m³ᐟ² | s/m |

The normal solve uses backward Euler, evaluating speed and overlap at the end
of the step. Hunt–Crossley gives zero force once the overlap vanishes. Neither
model pulls on separating bodies. Stiffness must be positive and damping
nonnegative. Smaller time steps resolve impacts more accurately. Use geometry
thick enough to accommodate the expected compression. Soft contact allows
overlap between rigid shapes and leaves the special particle and soil laws intact.

Both `World` and `MaterialManager` offer these methods. In C++,
`getMaterialPairCompliance()` reports zero stiffness for a hard pair. In
raisimPy it returns a dictionary or `None` for a hard pair.

```python
world.setMaterialPairCompliance("sole", "floor", 10000., 100.)
world.setMaterialPairCompliance("ball", "floor", 200000., 1.5, model="hunt_crossley")
```

In a world XML file add these entries inside `<material>` alongside any
`<pair_prop>` friction settings. Omitting `model` selects linear contact.

```xml
<compliance name1="sole" name2="floor" stiffness="10000" damping="100"/>
<compliance name1="ball" name2="floor" model="hunt_crossley" stiffness="200000" damping="1.5"/>
```

### Override individual points for one step

Between `integrate1()` and `integrate2()`, use the current contact problem
index to override a single rigid point. For example, give the points on one
side of a box a softer response. All other points keep their material settings.

```cpp
world.integrate1();
for (const auto& point : box->getContacts()) {
  if (point.getPosition()[0] < 0.)
    world.setContactCompliance(point.getIndexContactProblem(), 5000., 50.);
}
world.integrate2();
```

In raisimPy the same method takes `index`, `stiffness`, `damping` and an
optional `model` string. Use `clearContactCompliance(index)` to force a hard
response for one point. Both overrides expire after this step. Obtain fresh
indices each step, as contact ordering and point count can change.

## Area-based normal compliance

Use a pressure law when you know a pad's effective loaded area. The following
20 cm square pad has an area of 0.04 m², a stiffness of 250,000 Pa/m and
damping of 2,500 Pa·s/m.

```cpp
world.setMaterialPairAreaCompliance("pad", "floor", 250000., 2500., .04);
```

For a sample of area $A_i$, overlap $x_i$ and separating speed $v_i$, the
normal force is $A_i \max(0, k x_i - c v_i)$. Each pair of collision shapes
shares its specified area equally among its samples. Under uniform compression,
one, two or four points all give the same combined stiffness of 10,000 N/m
in this example. A 1 kg level pad settles by 0.981 mm. Changing the points
can still change moments, tilting and load distribution.

This is a calibrated area. RaiSim does not infer the shape of a changing footprint
or reduce the area automatically when a pad tips. A compound sole with two pads
contacting the same floor receives the specified area for **each** pad. To use
nonuniform areas from your own footprint calculation, call
`world.setContactAreaCompliance(index, stiffness, damping, sampleArea)`
between `integrate1()` and `integrate2()` for each sample. The supplied area
is the weight of that single point in m². The override expires after the step.

`getMaterialPairContactArea()` returns the configured area, or zero for a hard
or ordinary per-point law. `getMaterialPairCompliance()` returns the pressure
coefficients for an area law. Calling `setMaterialPairCompliance()` replaces
the area law with a point law. `clearMaterialPairCompliance()` clears either
normal law and leaves tangential compliance intact.

## Tangential compliance

A rubber pad can deflect sideways before it slides. A tangential spring and
damper at each point store this elastic deflection. They work with either hard
or compliant normal contact, and with isotropic or anisotropic sliding friction.

```cpp
world.setMaterialPairTangentialCompliance("pad", "floor", 1000., 10.);
```

Here each point has stiffness 1,000 N/m and damping 10 N·s/m. Four equally
loaded sticking points deflect by 0.5 mm under a steady 2 N sideways load.
These coefficients are per point, even when the normal law uses area.
The solver transports the stored deflection to the current contact frame
and uses backward Euler to solve the spring, damper and normal force
together. The tangential impulse stays inside the friction circle or ellipse.
During sliding, only the recoverable deflection implied by the bounded impulse
is stored. Removing the normal load releases the stored shear.

Use `getMaterialPairTangentialCompliance()` to inspect the law and
`clearMaterialPairTangentialCompliance()` to restore ordinary friction.
The two models automatically track their affected points. See
[Persistent contact history](./Contact.md#persistent-contact-history)
for the matching tolerance, units and reset behavior.

The same calls are available in raisimPy.

```python
world.setMaterialPairAreaCompliance("pad", "floor", 250000., 2500., area=.04)
world.setMaterialPairTangentialCompliance("pad", "floor", 1000., 10.)
```

In XML, use these entries inside `<material>`. The optional `area` attribute
selects the linear pressure law.

```xml
<compliance name1="pad" name2="floor" stiffness="250000" damping="2500" area="0.04"/>
<tangential_compliance name1="pad" name2="floor" stiffness="1000" damping="10"/>
```

## Anisotropic sliding friction

For a ski that glides forward and grips sideways, set two coefficients and a local
axis. The first material identifies the body or articulated link that carries the
axis. Use distinct material names. Contact detection order does not affect the axes.

```cpp
world.setAnisotropicFriction("ski", "snow", {1., 0., 0.}, 0.05, 0.8);
```

The first tangent is the local axis projected onto the contact plane and normalized.
The second is the contact normal crossed with the first tangent. When the axis is
within a projected length of 1e-10 of the normal, all tangents use the across
coefficient. Above that threshold the full ellipse applies. Near the threshold a
small change of orientation can abruptly rotate the friction axes or switch to
isotropic friction. Choose an axis that stays away from the normal. The axis follows
the body or link frame, including for a sphere. For a wheel, use its axle as
the first axis to keep the lateral direction fixed while the wheel rolls.

The contact impulse obeys an ellipse. With normal impulse $p_n$ and tangential
components $p_1$ and $p_2$, $(p_1 / \mu_1)^2 + (p_2 / \mu_2)^2 \le p_n^2$.
A zero coefficient forbids impulse in that direction. Setting equal coefficients
on both axes selects the ordinary circular cone.

The longer overload takes static friction along and across the axis and the
transition speed in m/s. Both coefficients blend with the same tangential speed.
Static coefficients must be at least their nonnegative dynamic values.

```cpp
world.setAnisotropicFriction("ski", "snow", {1., 0., 0.}, 0.05, 0.8, 0.1, 1.0, 0.02);
```

In raisimPy, with NumPy imported as `np`, the equivalent call is

```python
world.setAnisotropicFriction("ski", "snow", np.array([1., 0., 0.]), 0.05, 0.8,
                             static_along=0.1, static_across=1.0, transition_speed=0.02)
```

The XML equivalent goes inside `<material>`. The axis belongs to `name1`.

```xml
<pair_prop name1="ski" name2="snow" friction="0.05" friction_across="0.8"
           friction_axis="1 0 0" static_friction="0.1" static_friction_across="1"
           static_friction_velocity_threshold="0.02" restitution="0" restitution_threshold="0.01"/>
```

Both `World` and `MaterialManager` preserve restitution, rolling and spinning
properties when setting anisotropy. A later `setMaterialPairProp()` clears the
direction in either order. The ordinary material getter reports the along
coefficients. `getAnisotropicFriction()` returns the local axis, material IDs
and across coefficients, or `nullptr` (Python `None`) for isotropic pairs.

Directional friction applies to rigid contacts, including articulated systems.
Deformables, granular systems and deformable soil retain their own contact laws.
Rebuild applications against the updated headers because the material manager
and world layouts changed.

## Rolling and Spinning Friction

### Purpose

Coulomb friction acts on the tangential relative velocity of the two contact
points. It is enough to oppose sliding, but it does not model all rotational
losses at a finite contact patch. A sphere or cylinder can therefore keep
rolling for too long, and an object spinning in place about the contact normal
can keep rotating even when there is no lateral slip. Rolling and spinning
friction add bounded angular friction impulses to handle those two effects.

These coefficients are per material pair, just like ordinary friction. They are
zero by default. If both are zero, RaiSim keeps the normal contact solver path
and does not run the extra angular-friction path for that material pair.

### Coordinate and shape conventions

RaiSim uses a **z-up** world convention. For primitive cylinders, the cylinder
axis is the body's **local z axis**. A default cylinder standing on a flat ground
plane has its cylinder axis aligned with world z. That configuration is useful
for spinning-friction tests, but it is not a rolling cylinder. To test or model
cylinder rolling, rotate the cylinder so its local z axis lies in the horizontal
world x-y plane.

The contact frame has its local z axis along the contact normal. Angular
friction is solved in this contact frame:

- contact-frame x and y angular components are rolling components;
- contact-frame z angular component is the spinning component.

### Model

For a contact with normal impulse $p_n$, effective rolling radius
$r_e$, rolling coefficient $\mu_r$, and spinning coefficient
$\mu_{spin}$, RaiSim computes a bounded angular impulse
$\boldsymbol{\tau}$ in the contact frame. The tangential part
$\boldsymbol{\tau}_{xy}$ opposes rolling angular velocity, and the
normal part $\tau_z$ opposes spinning angular velocity:

$$
\|\boldsymbol{\tau}_{xy}\| \le \mu_r p_n r_e
$$

$$
|\tau_z| \le \mu_{spin} p_n r_e
$$

The contact normal impulse $p_n$ is the solved normal impulse for the same
contact during the current contact iteration. The radius $r_e$ is estimated
from the dynamic object's contact point to center-of-mass distance. For a sphere
on a plane this is the sphere radius. For a cylinder lying on its side it is the
cylinder radius at the side contact. For two dynamic bodies, RaiSim averages the
two available contact radii.

Only dynamic single-body objects (spheres, boxes, capsules, cylinders, meshes,
and compounds) currently take part in angular friction. Articulated-system
links, deformable objects, and granular particles contribute nothing, so a
contact between, for example, a robot foot and the ground receives no rolling
or spinning friction even if the material pair defines it.

The solver forms the relative angular velocity in the contact frame,
$\boldsymbol{\omega}_{rel}$, and an angular apparent inverse inertia:

$$
\boldsymbol{K}_\omega = \boldsymbol{R}_{c}^{T} \boldsymbol{I}_{A}^{-1} \boldsymbol{R}_{c}
   + \boldsymbol{R}_{c}^{T} \boldsymbol{I}_{B}^{-1} \boldsymbol{R}_{c}
$$

where $\boldsymbol{R}_c$ maps contact-frame impulses to world-frame angular
impulses, and static bodies and bodies without angular-friction support
contribute zero inverse inertia. The
unconstrained angular impulse is then

$$
\boldsymbol{\tau}^{*} = -\boldsymbol{K}_\omega^{-1}
   \boldsymbol{\omega}_{rel}
$$

and is projected onto the rolling/spinning friction bounds above. The impulse
increment is applied to generalized velocity inside the contact solver iteration.
This is intentionally not a post-step damping torque: applying torques after the
contact solve can violate the contact constraints that were just solved and can
produce penetration or lift-off artifacts.

### Solver behavior and performance

Rolling/spinning friction is solver-integrated but opt-in:

- Material pairs with $\mu_r = 0$ and $\mu_{spin} = 0$ use the
  standard contact path.
- If any active contact has nonzero rolling or spinning friction, RaiSim uses an
  extended contact-solver path for that step.
- The extra work is local to contacts whose material pair requests angular
  friction. It computes contact-frame angular velocity, angular apparent inertia,
  and the projected angular impulse.

This keeps existing scenes fast by default while allowing higher-fidelity
rolling and spinning decay where the material pair needs it.

### Choosing coefficients

Rolling and spinning coefficients are not replacements for Coulomb friction.
Use them for rotational losses at a contact patch:

- Increase $\mu_r$ when balls, wheels, barrels, or side-lying cylinders
  roll for too long despite plausible sliding friction.
- Increase $\mu_{spin}$ when objects spin in place too long about the
  contact normal.
- Keep both zero for contacts where rotational loss is not important or where
  speed is more important than this detail.
- Start with small values such as `0.01` to `0.05`. Large values can make
  rolling decay very aggressive and can increase solver coupling.

The spinning-friction case can be tested independently by setting Coulomb/static
friction to zero and setting only the spinning coefficient. The object should
spin down without relying on lateral slip friction.

### C++ examples

Sphere rolling on a z-up ground plane. `setVelocity` takes the linear and
angular velocity in the world frame; the values below roll the ball along +x
without slip ($v_x = \omega_y r$):

```cpp
raisim::World world;
world.setGravity({0.0, 0.0, -9.81});
world.addGround(0.0, "ground");
world.setMaterialPairProp(
    "ground", "ball",
    1.0, 0.0, 0.0,    // dynamic friction, restitution, threshold
    1.0, 1e-3,        // static friction and transition speed
    0.05, 0.0);       // rolling friction, spinning friction

auto* ball = world.addSphere(0.5, 1.0, "ball");
ball->setPosition(0.0, 0.0, 0.5);
ball->setVelocity(2.0, 0.0, 0.0, 0.0, 4.0, 0.0);
```

Cylinder rolling on the same ground plane. The cylinder local z axis is first
rotated to world x, so angular velocity about world x rolls it along world y
($v_y = -\omega_x r$ without slip):

```cpp
world.setMaterialPairProp(
    "ground", "body",
    1.0, 0.0, 0.0,
    1.0, 1e-3,
    0.05, 0.0);       // rolling friction only

auto* cylinder = world.addCylinder(0.3, 0.8, 1.0, "body");
cylinder->setOrientation(0.7071067812, 0.0, 0.7071067812, 0.0); // local z -> world x
cylinder->setPosition(0.0, 0.0, 0.3);
cylinder->setVelocity(0.0, 2.4, 0.0, -8.0, 0.0, 0.0);
```

Spinning friction without Coulomb sliding friction:

```cpp
world.setMaterialPairProp(
    "ground", "body",
    0.0, 0.0, 0.0,    // no Coulomb/static friction contribution
    0.0, 1e-3,
    0.0, 0.08);       // spinning friction only

auto* cylinder = world.addCylinder(0.3, 0.8, 1.0, "body");
cylinder->setPosition(0.0, 0.0, 0.4); // upright cylinder on z-up ground
cylinder->setVelocity(0.0, 0.0, 0.0, 0.0, 0.0, 12.0);
```

### XML examples

Rolling and spinning friction can also be set on `pair_prop` entries:

```xml
<material>
  <default friction="0.8" restitution="0" restitution_threshold="0"/>
  <pair_prop name1="ground" name2="ball"
             friction="1.0" restitution="0" restitution_threshold="0"
             static_friction="1.0" static_friction_velocity_threshold="0.001"
             rolling_friction="0.05" spinning_friction="0.02"/>
</material>
```

### Validation

RaiSim includes a regression test for the model. It checks that:

- a rolling sphere stops;
- side-lying cylinders rolling along world x and world y stop;
- a sphere and upright cylinder spinning about world z stop when only spinning
  friction is enabled;
- all objects remain on the z-up ground plane without monotonic sinking or
  lift-off.

The benchmark `rolling_spinning_friction` creates many rolling spheres and
side-lying cylinders with high initial angular velocity and can record a video
for visual inspection.

## Example - Single Bodies

<video class="doc-video" src="../../rsc/docs/image/materials.mp4" loop muted playsinline preload="metadata"></video>

### XML Approach

```xml
<?xml version="1.0" ?>
<raisim version="2.0.0">
    <timeStep value="0.001"/>
    <objects>
        <ground name="ground" material="steel"/>
        <sphere name="sphere_steel" mass="1" material="steel">
            <dim radius="0.5"/>
            <state pos="-2 0 5" quat="1 0 0 0" linVel="0 0 0" angVel="0 0 0"/>
        </sphere>
        <sphere name="sphere_rubber" mass="1" material="rubber">
            <dim radius="0.5"/>
            <state pos="0 0 5" quat="1 0 0 0" linVel="0 0 0" angVel="0 0 0"/>
        </sphere>
        <sphere name="sphere_copper" mass="1" material="copper">
            <dim radius="0.5"/>
            <state pos="2 0 5" quat="1 0 0 0" linVel="0 0 0" angVel="0 0 0"/>
        </sphere>
    </objects>
    <material>
        <default friction="0.8" restitution="0" restitution_threshold="0"/>
        <pair_prop name1="steel" name2="steel" friction="0.8" restitution="0.95" restitution_threshold="0.001" rolling_friction="0.02" spinning_friction="0.01"/>
        <pair_prop name1="steel" name2="rubber" friction="0.8" restitution="0.15" restitution_threshold="0.001"/>
        <pair_prop name1="steel" name2="copper" friction="0.8" restitution="0.65" restitution_threshold="0.001"/>
    </material>
</raisim>
```

### C++ Approach (Single Bodies)

```cpp
#include "raisim/RaisimServer.hpp"
#include "raisim/World.hpp"

int main(int argc, char* argv[]) {
  /// The activation key is read from $HOME/.raisim/activation.raisim by default.
  /// To use another file, call this before creating the first World:
  /// raisim::World::setActivationKey("/absolute/path/to/activation.raisim");

  /// Create RaiSim world
  raisim::World world;
  world.setTimeStep(0.001);

  /// Create objects
  world.addGround(0, "steel");
  auto sphere1 = world.addSphere(0.5, 1.0, "steel");
  auto sphere2 = world.addSphere(0.5, 1.0, "rubber");
  auto sphere3 = world.addSphere(0.5, 1.0, "copper");

  sphere1->setPosition(-2,0,5);
  sphere2->setPosition(0,0,5);
  sphere3->setPosition(2,0,5);

  world.setMaterialPairProp("steel", "steel", 0.8, 0.95, 0.001);
  world.setMaterialPairProp("steel", "rubber", 0.8, 0.15, 0.001);
  world.setMaterialPairProp("steel", "copper", 0.8, 0.65, 0.001);

  /// Launch RaiSim server
  raisim::RaisimServer server(&world);
  server.launchServer();

  for (int i = 0; i < 10000000; i++) {
    raisim::MSLEEP(1);
    server.integrateWorldThreadSafe();
  }

  server.killServer();
}
```

## Example - Articulated Systems

### URDF Approach

Material properties can be specified within the URDF file as follows:

```xml
<!-- Foot link -->
<link name="LF_FOOT">
    <collision>
        <origin xyz="0 0 0.02325"/>
        <geometry>
            <sphere radius="0.035"/>
        </geometry>
        <material name="">
            <contact name="ice"/>
        </material>
    </collision>
</link>
```

### C++ Approach (Articulated Systems)

Alternatively, materials can be assigned dynamically:

```cpp
anymal->getCollisionBody("LF_FOOT/0").setMaterial("ice");
```

Here, "LF_FOOT/0" refers to the first collision body of the "LF_FOOT" link
(collision bodies are named `<link name>/<collision index>`).

To retrieve the name of an assigned material:

```cpp
anymal->getCollisionBody("LF_FOOT/0").getMaterial();
```

To obtain contact properties for a collision between two materials (here, the
foot and a ground created with `world.addGround`):

```cpp
const raisim::MaterialPairProperties& props =
    world.getMaterialPairProperties(anymal->getCollisionBody("LF_FOOT/0").getMaterial(),
                                    ground->getCollisionBody()->material);
```

## API

### Material Pair Properties

- [`raisim::MaterialPairProperties`](/api/raisim/MaterialPairProperties.md)

### Material Manager

- [`raisim::MaterialManager`](/api/raisim/MaterialManager.md)
