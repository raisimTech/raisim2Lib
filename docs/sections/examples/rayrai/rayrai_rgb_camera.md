# Rayrai Example: RGB Camera

<video class="doc-video" src="../../../../rsc/docs/video/examples/rayrai_rgb_camera.mp4" poster="../../../../rsc/docs/video/examples/rayrai_rgb_camera.jpg" controls loop muted playsinline preload="metadata" aria-label="A Go1 lies on the floor facing a blue box and a red sphere; the inset window shows its RGB camera's image of them"></video>

## Overview

Renders the Go1 RGB camera into an ImGui window and draws the camera frustum in the scene. It demonstrates the RGB sensor rendering path and UI texture display.

## Screenshot

![rayrai_rgb_camera example](../../../../rsc/docs/image/rayrai_rgb_camera.png)

## Target

CMake target: `rayrai_rgb_camera`.

## Run

Run the build-tree executable:

```bash
./build-examples/examples/rayrai_rgb_camera
```

On Windows, run `rayrai_rgb_camera.exe` instead.
This example renders in process with rayrai and does not need `rayrai_tcp_viewer`.

## Details

- Loads Go1 with the D455 module and fetches the RGB camera.
- Renders the RGB frame with an external camera and shows it in ImGui.
- Adds a camera frustum overlay for debugging intrinsics.
