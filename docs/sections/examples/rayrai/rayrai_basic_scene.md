# Rayrai Example: Basic Scene

## Overview

Load the Go1 quadruped and check its standing pose under studio lighting. The low camera angle shows the feet and their reflections on the floor.

## Screenshot

![Go1 standing on the dark studio floor](../../../../rsc/docs/image/rayrai_basic_scene.png)

## Target

CMake target: `rayrai_basic_scene`.

## Run

Run the build-tree executable:

```bash
./build-examples/examples/rayrai_basic_scene
```

On Windows, run `rayrai_basic_scene.exe` instead.
This example renders in process with rayrai and does not need `rayrai_tcp_viewer`.

## Details

- Loads the Go1 URDF, sets a nominal standing pose, and adds a ground plane.
- Uses the High quality preset and the `StudioDark` environment.
- Minimal render loop for a basic rayrai scene.
