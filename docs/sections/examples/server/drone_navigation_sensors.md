# Server Example: Drone Navigation Sensors

<video class="doc-video" src="../../../../rsc/docs/video/examples/drone_navigation_sensors.mp4" poster="../../../../rsc/docs/video/examples/drone_navigation_sensors.jpg" controls loop muted playsinline preload="metadata" aria-label="A quadrotor flying a figure eight trailed by blue GNSS fixes that wander around its path, with a yellow ring at the height its barometer reads and a green arrow along the heading its magnetometer reads"></video>

## Overview

The drone of [Drone Flight](./drone_flight.md) flies its figure eights with
three navigation sensors on its body:

- a **GNSS receiver** at 5 Hz with 0.1 s latency. The last 40 fixes are the blue
  dots: they wander around the flown path because of a slow drift (0.8 m
  horizontal, 1.5 m vertical, 20 s correlation time), not only white noise;
- a **barometer** at 50 Hz. The yellow ring sits at the height the pressure
  stands for in the standard atmosphere;
- a **magnetometer** at 100 Hz. The green arrow points along the heading it
  reads, which wobbles in turns because the example does not correct for the
  drone's tilt.

Every two seconds the console prints the fix, the pressure and the barometric
and true heights.

## Target

CMake target: `drone_navigation_sensors`.

## Run

Start `rayrai_tcp_viewer`, then run the example:

```bash
source ./raisim_env.sh
cmake --build build-examples --target drone_navigation_sensors --parallel 2
./build-examples/examples/drone_navigation_sensors
```

See [Build examples](../../BuildAndTest.md#build-examples) to configure a new
build directory.

## The sensors

The sensors are URDF elements on the drone's body:

<<< @/../examples/src/server/sensors/drone_navigation_sensors.cpp#sensors{xml}

The world is placed in Zurich with $x$ east and $y$ north, and given the field
that the magnetometer measures:

<<< @/../examples/src/server/sensors/drone_navigation_sensors.cpp#world{cpp}

## Reading them

A new fix has a new acquisition time; the example converts it back to world
coordinates to draw it. The barometer's pressure turns into a height, and the
direction of the field in the drone's frame gives its heading:

<<< @/../examples/src/server/sensors/drone_navigation_sensors.cpp#readings{cpp}

See [Magnetometer, barometer and GNSS](../../Sensors.md#magnetometer-barometer-and-gnss).
