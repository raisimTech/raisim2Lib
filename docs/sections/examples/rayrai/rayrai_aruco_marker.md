# Rayrai Example: Aruco Marker

![rayrai_aruco_marker example](../../../../rsc/docs/image/rayrai_aruco_marker.png)

<video class="doc-video" src="../../../../rsc/docs/video/examples/rayrai_aruco_marker.mp4" poster="../../../../rsc/docs/video/examples/rayrai_aruco_marker.jpg" controls loop muted playsinline preload="metadata" aria-label="Black and light-grey blocks of an ArUco marker rendered face-on with flat lighting, with the red and blue axes of a coordinate frame meeting at a green dot"></video>

## Overview

Uses an orthographic camera and flat lighting to render a textured mesh marker for detection-style pipelines. It is tuned for consistent marker appearance.

## Target

CMake target: `rayrai_aruco_marker`.

## Run

Run the build-tree executable:

```bash
./build-examples/examples/rayrai_aruco_marker
```

On Windows, run `rayrai_aruco_marker.exe` instead.
This example renders in process with rayrai and does not need `rayrai_tcp_viewer`.

## Details

- Loads the textured `aruco_marker/aruco_marker.dae` mesh as a visual and
  rotates it to face the camera.
- Configures a directional light and disables shadows for flat lighting.
- Uses an orthographic camera to render a marker-like view.
