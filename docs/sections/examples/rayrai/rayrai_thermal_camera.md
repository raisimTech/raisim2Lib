# Rayrai Example: Thermal Camera

<video class="doc-video" src="../../../../rsc/docs/video/examples/rayrai_thermal_camera.mp4" poster="../../../../rsc/docs/video/examples/rayrai_thermal_camera.jpg" controls loop muted playsinline preload="metadata" aria-label="ANYmal, a pipe, a blue cooler and a metal ball in the RGB image on the left, and the thermal image on the right, where the robot's hip drives and the pipe glow white, the cooler and the sky are dark and the metal ball looks no warmer than the floor"></video>

## Overview

Renders an RGB image and a thermal image from the same camera and the same
physics snapshot and shows them side by side while the camera circles the
scene. ANYmal stands with warm drives: the hips, which hold the hip flexion
drives, at 338 K, the thighs, which hold the knee drives, at 326 K, the shanks at
301 K and the base at 309 K. Around it lie a hot pipe (358 K), a cold cooler
(276 K) and a polished metal ball at 330 K. The air is at 293.15 K and the sky,
which fills the top of the image, at 240 K. The thermal image is drawn with an
iron palette from black at 270 K to white at 345 K.

The metal ball is as warm as a drive, yet it looks like the floor: its
emissivity is 0.1, so it emits a tenth of a black body's radiance and reflects
the room for the rest. Thermal cameras see the same on real robots.

## Target

CMake target: `rayrai_thermal_camera`.

## Run

From the repository root, build the target and run it:

```bash
source ./raisim_env.sh
cmake --build build-examples --target rayrai_thermal_camera --parallel 2
./build-examples/examples/rayrai_thermal_camera
```

See [Build examples](../../BuildAndTest.md#build-examples) to configure a new
build directory. On Windows, run `rayrai_thermal_camera.exe` instead. This
example renders in process with rayrai and does not need `rayrai_tcp_viewer`.

## Temperatures

The world sets the air and sky temperatures; objects and the bodies of the robot
set their own:

<<< @/../examples/src/rayrai/sensors/rayrai_thermal_camera.cpp#environment{cpp}

<<< @/../examples/src/rayrai/sensors/rayrai_thermal_camera.cpp#temperatures{cpp}

<<< @/../examples/src/rayrai/sensors/rayrai_thermal_camera.cpp#emissivity{cpp}

## The camera

The thermal camera is not mounted on a robot here: the example builds a
`raisim::ThermalCamera` for its properties and image and a rayrai `Camera` with
its projection, and moves the camera itself.

<<< @/../examples/src/rayrai/sensors/rayrai_thermal_camera.cpp#sensor{cpp}

Every frame it renders the RGB image, then the thermal image of the same pose,
reads it into the sensor (with 0.05 K of noise and 0.01 K steps) and colors it:

<<< @/../examples/src/rayrai/sensors/rayrai_thermal_camera.cpp#render{cpp}

See [Thermal camera](../../Sensors.md#thermal-camera) for the model and
[Thermal and event cameras in rayrai](../../rayrai/Sensors.md#thermal-and-event-cameras)
for the rendering.
