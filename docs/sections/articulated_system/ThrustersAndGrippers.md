# Thrusters and Grippers

An articulated system can carry two kinds of devices that push and pull with forces of their own,
fixed to its links:

- a **thruster** pushes its link along an axis: a propeller, a jet or a water thruster;
- a **gripper** pulls an object toward a pad on its link: a **suction** cup or an **electromagnet**,
  either a point or a rectangular [magnet pad](#magnet-pads) sampled at a grid of points.

Both are written in the URDF as children of `<robot>`, or set in code. Their forces act on the
links like forces set with `setExternalForce()` before every step, so they move the robot through
its joints, show up in the viewers as external forces, and work with every other feature of the
system.

## Thrusters

```xml
<thruster name="rotor_front" link="base" torque_coefficient="0.016">
    <origin xyz="0.2 0 0.02" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="0" upper="8"/>
</thruster>
```

| Element | Meaning |
| --- | --- |
| `name` | Thruster name (unique in the robot). |
| `link` | The link the thruster is fixed to. A link fixed to its parent is merged into the parent as usual. |
| `torque_coefficient` | The reaction torque about the axis per newton of thrust [N m/N] (optional, default 0). A propeller that spins one way turns the link the other way; propellers that spin in opposite directions have opposite signs. |
| `<origin>` | Where the thruster sits on the link, as a joint origin (optional, default: the link origin). |
| `<axis xyz>` | The direction of the thrust in the frame of `<origin>`, like a joint axis (optional, default `0 0 1`). |
| `<limit lower upper>` | The smallest and largest thrust [N] (optional, default: unlimited). |

With the thrust $T$, the unit axis $\boldsymbol{a}$ and the reaction-torque coefficient $c$,
the thruster applies the force and the torque

$$
\boldsymbol{f} = T\,\boldsymbol{a}, \qquad \boldsymbol{\tau} = c\,T\,\boldsymbol{a}
$$

to its link, the force at the thruster's position. The thrust is a command: it holds until it is
set again, clamped to the limits.

```cpp
auto* quad = world.addArticulatedSystem("quadrotor.urdf");
quad->setThrust("rotor_front", 3.7);                  // by name
quad->setThrusts(Eigen::VectorXd::Constant(4, 3.7));  // all, in the order of getThrusters()
double applied = quad->getThrust(0);                  // the command after clamping
raisim::Vec<3> position, axis;
quad->getThrusterPose(0, position, axis);             // in the world frame
```

A quadrotor hovers with four thrusts that add up to its weight. Two propellers spin one way and two
the other, so their reaction torques cancel; shifting thrust from one pair to the other, at the
same total, turns the quadrotor about its vertical axis without lifting or tilting it.

`setThrusters()` replaces the thrusters at run time and `getThrusters()` returns them, with
positions and unit axes in the link frame.

## Grippers

```xml
<gripper name="cup" link="tool" type="suction" max_force="60" range="0.005"
         seal_angle="0.35" cup_radius="0.025" leak_coefficient="4">
    <origin xyz="0 0 0.1"/>
    <axis xyz="0 0 1"/>
</gripper>
<gripper name="magnet" link="tool" type="magnetic" max_force="200" range="0.01">
    <origin xyz="0 0 0.1"/>
    <axis xyz="0 0 1"/>
</gripper>
<gripper name="plate_magnet" link="tool" type="magnetic" max_force="400" range="0.01">
    <origin xyz="0 0 0.1"/>
    <axis xyz="0 0 1"/>
    <pad size="0.06 0.04" samples="6 4" x_axis="1 0 0"/>
</gripper>
```

| Element | Meaning |
| --- | --- |
| `name` | Gripper name (unique in the robot). |
| `link` | The link the gripper is fixed to. |
| `type` | `suction` or `magnetic`. |
| `max_force` | Suction: the pull of a sealed cup [N], the vacuum times the cup area. Magnetic: the pull on a magnetic body that touches the pad [N]; a pad grid splits it evenly among its samples. |
| `range` | Maximum axial gap [m] (default 0.005). With rim sampling, a rim sample at this gap counts as fully open. |
| `seal_angle` | Suction only. Maximum angle between the surface normal and the reversed cup axis [rad] (default 0.35, about 20 degrees). |
| `cup_radius` | Suction only. A positive radius [m] enables rim sampling. The default of zero uses the center ray alone. |
| `leak_coefficient` | Suction only. Non-negative, dimensionless leak sensitivity (default 4). |
| `<origin>` | The center of the pad on the link. |
| `<axis xyz>` | The direction the pad faces, in the frame of `<origin>` (default `0 0 1`). |
| `<pad size samples x_axis>` | Magnetic only, optional (default: a point magnet). Makes the pad a rectangle of `size` [m] (required: the lengths of its x and y sides) sampled at the cell centers of a `samples` grid (required: two whole numbers, at least 1 each, at most 65536 samples in all). `x_axis` is the direction of the pad's x side in the frame of `<origin>` (optional, default `1 0 0`; for more than one sample it must not be parallel to the axis). See [Magnet pads](#magnet-pads). |

The pad should lie on the surface of a collision body of the link: that body is what a held object
rests against. For a [magnet pad](#magnet-pads), the whole rectangle should: a sample beyond the
collision body pulls its target toward the link with nothing there to push back, so it can pull the
target into or past the edge of the link.

### How a gripper pulls

While a gripper is on, every step it looks along its axis for the first surface in front of the pad.
If the gap $d$ between the pad and that surface is within the range $r$, it pulls the surface
toward the pad with the force

$$
F = \begin{cases}
F_\mathrm{max} & \text{suction, center ray alone},\\
F_\mathrm{max}\,(1 - d/r)^2 & \text{magnetic, on a magnetic material},
\end{cases}
$$

The gripper pulls its own link toward the surface with the opposite force, both along the axis.
A magnet with a pad grid does this once for each of its samples (see [Magnet pads](#magnet-pads)).
The suction cup requires a center hit that faces it within `seal_angle`. A magnet pulls only
bodies whose collision material is magnetic (see below).

With a positive `cup_radius`, the cup tests eight evenly spaced points around the rim. Each
sample contributes its axial gap divided by `range`, clamped to zero through one. A sample
counts as fully open if it misses, hits another body, or hits a surface outside the angle limit.
If $o$ is the mean opening and $k$ is `leak_coefficient`, the resulting pull is

$$
F = F_\mathrm{max} \frac{1-o}{1+k\,o}.
$$

A closed rim gives full force. A fully open rim gives zero force. Use `cupRadius` and
`leakCoefficient` to configure the same model in C++ and Python.

The search starts 1 cm behind the pad, so a surface the pad touches or has pressed slightly into is
found. A solid whose surface lies behind the pad counts only if it reaches the pad, and the face
where the search leaves a solid is never taken for the surface in front: a solid around the pad that
ends in front of it blocks the search instead of letting it pull a body farther away. Triangle meshes
have no inside, so their surfaces count from both sides, but only up to 2 mm behind the pad.

Where the pad touches the object, the contacts push back, so the pull presses the object onto the
pad. This gives a gripper the strength of a real one:

- it holds an object against a load of up to $F$ away from the pad (a box heavier than the pull
  stays on the table);
- friction holds it against a sideways load of up to $\mu F$, with the friction coefficient $\mu$
  of the two materials;
- the rim of the pad holds it against tilting, up to $F$ times the distance from the pad center to
  the rim.

A load beyond these tears the object off: it leaves the range (or tilts past the seal angle) and the
gripper lets go. A gripper also lets go when it is switched off.

A gripper pulls single bodies and the links of articulated systems. A static object (the ground, a
wall, a heightmap) cannot move, so the gripper pulls its own link toward it instead: a robot with
suction cups or magnets anchors itself to the floor or climbs a wall. A gripper does not pull
deformable objects or particles, or its own robot.

```cpp
robot->setGripperActive("cup", true);
world.integrate();
const auto& state = robot->getGripperState(robot->getGripperIndex("cup"));
if (state.engaged)  // state.object, state.localIdx, state.force [N], state.gap [m], state.position,
                    // state.engagedSamples
  std::cout << state.object->getName() << " pulled with " << state.force << " N\n";
```

`getGripperState()` reports what the gripper did in the last step; nothing while it is off or its
robot sleeps. A gripper that reaches a sleeping object wakes it, and an object that comes into
reach of a sleeping robot's gripper wakes the robot. A robot whose thrusters or grippers act does not
fall asleep, nor does what it holds.

### Magnet pads

A magnet is a point by default: it casts one ray from the pad center, and its whole pull acts
there. That models a small magnet on a large plate well, but not a large magnet. A point magnet
pulls with its full force while most of the pad hangs over an edge, as long as the center is still
over steel, and with no force at all once the center leaves the steel, however much of the pad
still covers it. Its pull also always acts at the center, so a pad half on a plate is not turned
toward it.

A pad grid makes the magnet a rectangle sampled at a grid of points, one at the center of each of
$n_x \times n_y$ equal cells:

```xml
<gripper name="plate_magnet" link="tool" type="magnetic" max_force="400" range="0.01">
    <origin xyz="0 0 0.1"/>
    <axis xyz="0 0 1"/>
    <pad size="0.06 0.04" samples="6 4" x_axis="1 0 0"/>
</gripper>
```

![Left: a pad of 4 by 3 samples seen from the surface it faces, with its samples at the cell centers, numbered row by row from the bottom left. Right: a tilted pad over the edge of a steel block; three samples pull the steel, harder where the gap is smaller, and the fourth, over air, pulls nothing.](../../../rsc/docs/image/magnet_pad_grid.svg){.diagram}

Each sample $k$ casts its own ray along the axis, as the point magnet does, finds the first surface
in front of it, and, if that surface is of a magnetic material and within range, pulls it with its
share of the pull:

$$
F_k = \frac{F_\mathrm{max}}{n_x\,n_y}\left(1 - \frac{d_k}{r}\right)^2,
$$

where $d_k$ is the gap between sample $k$ and the surface its ray hit, measured along the axis.
$F_k$ acts on the body at the point the ray hit, and the opposite pull acts on the link at the
sample, both along the axis. The samples are independent; nothing is averaged before the force law
is applied. A pad whose samples all face magnetic material at the same gap therefore pulls exactly
like a point magnet with the same `max_force`. When they don't:

- **Partial coverage.** The pull is proportional to the part of the pad that faces magnetic
  material. A pad half over the edge of a steel plate pulls with half its force, and a pad whose
  center is just off the plate still pulls with the samples that remain over it.
- **Where it pulls.** The pull acts where the steel is. A pad half on a plate is pulled at the middle
  of that half, so the pad and the plate both feel a torque about their centers, as with a real
  magnet.
- **Tipping.** A pad resting on a body holds against a torque up to the moment of its samples' pulls
  about the edge it would tip over, $\sum_k F_k\,\ell_k$ with $\ell_k$ the distance from sample $k$
  to that edge. On full coverage that is $F$ times the distance from the pad center to the edge, as for a
  point magnet. With steel under only half the pad, it depends on the direction. Take a block whose
  edges are 3 cm from the center of a 4 x 4 pad, with steel only under the pad's $x < 0$ half: the
  eight samples there pull with $F/2$ in all, 1 cm from the center on average, so the block holds
  $\tfrac{F}{2} \cdot 4$ cm against tipping over its $+x$ edge but only $\tfrac{F}{2} \cdot 2$ cm
  over its $-x$ edge.
- **Tilt.** A tilted pad pulls harder at its low side, where the gaps are smaller, than at its high
  side. Because $(1 - d/r)^2$ is convex, a slightly tilted pad pulls a little harder in total than
  a flat pad at the gap of the tilted pad's center.
- **Several bodies.** Samples may pull different bodies: a pad across two steel parts pulls each
  with the samples over it.

The samples sit at the cell centers, never on the border of the pad. With the pad center
$\boldsymbol{p}$ (`<origin>`), the side lengths $s_x, s_y$ (`size`) and $n_x, n_y$ samples
(`samples`), sample $k = j\,n_x + i$ ($0 \le i < n_x$ along the x side, $0 \le j < n_y$ along the
y side) is at

$$
\boldsymbol{p} + \left(\frac{i + 1/2}{n_x} - \frac{1}{2}\right)s_x\,\hat{\boldsymbol{x}}
                + \left(\frac{j + 1/2}{n_y} - \frac{1}{2}\right)s_y\,\hat{\boldsymbol{y}},
$$

where $\hat{\boldsymbol{x}}$ is `x_axis` projected onto the plane of the pad (normal to the axis)
and normalized, and $\hat{\boldsymbol{y}} = \boldsymbol{a} \times \hat{\boldsymbol{x}}$ with the
unit axis $\boldsymbol{a}$. For example, four samples along 4 cm are at -1.5, -0.5, 0.5 and 1.5 cm.
A side with one sample has it on the center line, so `size="0 0.08" samples="1 4"` is a line of
four samples along the y side. Like the axis, `x_axis` is given in the frame of `<origin>`: a pad
turned with `<origin rpy>` turns its grid with it.

How to choose the grid:

- The grid resolves coverage in steps of $1/(n_x n_y)$ of the pad, and the point where the pull acts
  can be off by up to half a cell. Make the cells about as small as the features the pad should
  notice: the width of a steel strip, or the overhang that matters for the task.
- Each sample is one more ray per step while the magnet is on. The rays of a pad are cast together,
  testing only the bodies near the pad. In the `thrusters_grippers` benchmark, 25 lifters whose
  magnets are 4 x 4 pads (400 samples) take 6.5 µs more per step than with point magnets while the
  pads find nothing magnetic (29.4 instead of 22.9 µs), and 46 µs more while they hold steel boxes
  (126 instead of 80 µs): about 115 ns per holding sample, for its ray, the check that the held box
  reaches the pad, and its pulls on both bodies.
- A grid of one sample (`samples="1 1"`, the default) is the point magnet, with identical results,
  whatever `size` is.

In C++ the grid is set with `padSamples`, `padSize` and `padXAxis` (in the link frame) of
`GripperDefinition`, and `getGripperSamplePositions()` returns the samples in the world frame, for
instance to draw them:

```cpp
raisim::GripperDefinition magnet;
magnet.name = "plate_magnet";
magnet.link = "tool";
magnet.type = raisim::GripperDefinition::Type::MAGNETIC;
magnet.position = {0., 0., -0.01};
magnet.axis = {0., 0., -1.};
magnet.maxForce = 400.;
magnet.range = 0.01;
magnet.padSamples = {6, 4};      // along the x side, along the y side
magnet.padSize = {0.06, 0.04};   // [m]
magnet.padXAxis = {1., 0., 0.};  // in the link frame
robot->setGrippers({magnet});

std::vector<raisim::Vec<3>> samples;
robot->getGripperSamplePositions(0, samples);  // 24 points, in the order of k above
```

```python
magnet = robot.getGrippers()[0]
magnet.padSamples = [6, 4]
magnet.padSize = np.array([0.06, 0.04])
magnet.padXAxis = np.array([1., 0., 0.])
robot.setGrippers([magnet])
points = robot.getGripperSamplePositions(0)  # a 24 x 3 array
```

`getGripperState()` sums up the samples that pulled in the last step:

| Field | For a pad grid |
| --- | --- |
| `engaged` | At least one sample pulled. |
| `engagedSamples` | The number of samples that pulled (0 or 1 for a point magnet or a suction cup). |
| `force` | The sum of the samples' pulls [N]. |
| `gap` | The smallest gap of the samples that pulled [m]. |
| `position` | The mean of the points where the samples pulled, weighted by their pulls: where the total pull acts if it all goes to one body. |
| `object`, `localIdx` | The body that took the largest total pull; with several bodies tied, the one whose first sample comes first. |

When a held object is removed from the world, only the samples that held it are dropped from the
state.

`setGrippers()` and the URDF loader reject a pad with fewer than one sample along a side or more
than 65536 samples in all, a size that is negative or not finite, a side with more than one sample
but no length, a `<pad>` (a grid or a size) on a suction cup, an `x_axis` that is zero or not
finite, or, for more than one sample, an `x_axis` parallel to the axis. The default `x_axis` is
`1 0 0`, so a pad grid that faces along x in the frame of `<origin>` must give its own `x_axis`.
For a grid of more than one sample, `getGrippers()` returns `padXAxis` projected onto the pad and
normalized.

### Magnetic materials

Magnetic grippers pull only magnetic materials. A material is magnetic once it is marked so:

```cpp
world.setMagneticMaterial("steel");                  // in code
auto* part = world.addBox(0.1, 0.1, 0.02, 0.8, "steel");
```

```xml
<raisim>
    <material>
        <magnetic name="steel"/>
    </material>
</raisim>
```

### Limitations

- A gripper sees only the first surface along each of its rays: a thin non-magnetic plate in front
  of a steel part blocks a magnet, or the samples of a pad grid that it covers.
- A suction cup and a point magnet pull at the point of the surface on the axis, so a cup sealed on
  the edge of an object pulls there. A pad grid pulls at its samples.
- A pad grid looks at the surface only at its samples: a steel strip narrower than a cell can fall
  between them. The pad is rigid and flat, and every pull acts along its axis; the magnet has no
  field that pulls sideways or reaches around an edge, and a material is either magnetic or not.
- Rim sampling estimates geometric leaks at eight points. The model updates the pull immediately
  and assumes an impermeable workpiece.
- A gripper ignores collision groups: it pulls what is in front of its pad even if its link does
  not collide with it, and such an object is pulled into the link.

## Examples

- [Drone Flight](../examples/server/drone_flight.md): a quadrotor flown by four
  thrusters takes off, flies figure eights around two posts facing the way it
  flies, and lands; the reaction torques of its propellers turn it.
- [Magnetic Wall Climbing](../examples/server/magnetic_wall_climbing.md): a
  quadruped with magnetic feet trots up a steel wall, switching each magnet off
  just before its foot lifts.
- [Rocket Hop](../examples/server/rocket_hop.md): a rocket steers with a
  thruster on a gimballed engine, holds its roll with four small thrusters, and
  lands on its legs.
- [Suction Cup Picking](../examples/server/suction_cup_picking.md): an arm with
  a suction cup stacks parcels into a tower and takes it apart again.

## Saving, loading and joining

A world saved with `World::exportToXml()` keeps the thrusters and grippers of each articulated
system, with their thrusts, whether each gripper is on and the pad grids of its magnets, and the
magnetic materials. On loading,
these replace the ones of the robot description, so thrusters and grippers set with
`setThrusters()` and `setGrippers()` are kept too. Checkpoints (`World::captureCheckpoint()`) also
keep them. `World::joinObjects()` and `World::detachJoint()` keep the thrusters and grippers on
their links, with their thrusts, whether each gripper is on and where the samples of each pad grid
are; the child's names get `JoinOptions::childPrefix`.
