# Server Example: Ray Casting

<video class="doc-video" src="../../../../rsc/docs/video/examples/ray_casting.mp4" poster="../../../../rsc/docs/video/examples/ray_casting.jpg" controls loop muted playsinline preload="metadata" aria-label="A red ray from a fixed point above a small hilly terrain sweeps around, a red ball marking its hit point, while a grey ball and a grey capsule roll off the edge; a blue box and a yellow cylinder rest on the terrain"></video>

## Overview

Casts a ray from a fixed origin and visualizes the hit point with a polyline
and a sphere. Use it as the simplest reference for ray casting; see
[Ray Test](../../RayTest.md).

## Screenshot

![ray_casting example](../../../../rsc/docs/image/ray_casting.png)

## Target

CMake target: `ray_casting`.

## Run

Run the build-tree executable:

```bash
./build-examples/examples/ray_casting
```

On Windows, run `ray_casting.exe` instead.
This example uses RaisimServer. Start `rayrai_tcp_viewer` and connect to port 8080.

## Details

- Casts a single ray from a fixed origin every step; the ray direction sweeps
  around the vertical so the hit point traces a spiral.
- Visualizes the hit point with a polyline and marker sphere.
- Uses `World::rayTest` against terrain and primitives.
