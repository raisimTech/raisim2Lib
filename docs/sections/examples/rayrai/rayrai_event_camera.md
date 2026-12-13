# Rayrai Example: Event Camera

<video class="doc-video" src="../../../../rsc/docs/video/examples/rayrai_event_camera.mp4" poster="../../../../rsc/docs/video/examples/rayrai_event_camera.jpg" controls loop muted playsinline preload="metadata" aria-label="A spinning white fan and a bouncing yellow ball in the RGB image on the left, and their events on the right: blue where the blades and the ball arrive, red where they leave"></video>

## Overview

An event camera watches a two-bladed fan that turns once a second and a ball
that bounces in front of a gray wall. Every 2 ms of simulation the example
renders a brightness frame and the camera turns the change since the previous
frame into events. The right image draws the events of the last 16 ms on white:
blue where a pixel got brighter (ON) and red where it got darker (OFF). The
leading edge of a white blade sweeping over the darker wall fires ON events, its
trailing edge OFF events, and the still wall fires none.

The camera has the imperfections of a real sensor: thresholds of 0.25 in log
brightness that differ by 0.03 from pixel to pixel, a 0.5 ms refractory period
and 0.05 noise events per pixel per second, the scattered dots on the white.

## Target

CMake target: `rayrai_event_camera`.

## Run

From the repository root, build the target and run it:

```bash
source ./raisim_env.sh
cmake --build build-examples --target rayrai_event_camera --parallel 2
./build-examples/examples/rayrai_event_camera
```

See [Build examples](../../BuildAndTest.md#build-examples) to configure a new
build directory. On Windows, run `rayrai_event_camera.exe` instead. This
example renders in process with rayrai and does not need `rayrai_tcp_viewer`.

## The camera

<<< @/../examples/src/rayrai/sensors/rayrai_event_camera.cpp#sensor{cpp}

## Frames

The renderer draws copied physics snapshots, so the example renders the color
image of the camera and passes the frame to the event camera with the time of
the snapshot:

<<< @/../examples/src/rayrai/sensors/rayrai_event_camera.cpp#frame{cpp}

The event camera interpolates the log brightness of each pixel linearly between
frames and times every event where its threshold is crossed. 500 frames a second
keep the blades, whose tips move less than a pixel (about 0.7) per frame, within that
approximation. See [Event camera](../../Sensors.md#event-camera).
