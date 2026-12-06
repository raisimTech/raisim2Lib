# Server Example: Ray Scan LiDAR

<video class="doc-video" src="../../../../rsc/docs/video/examples/ray_scan_lidar.mp4" poster="../../../../rsc/docs/video/examples/ray_scan_lidar.jpg" controls loop muted playsinline preload="metadata" aria-label="A Husky drives over pale hilly terrain while the hits of a fan of rays from its sensor, small boxes shaded from red (near) to green (far), move over the ground"></video>

## Overview

Sweeps rays from a frame on a Husky robot to emulate a LiDAR scan and
visualizes the hits with instanced boxes. This is a compact example of
ray-based sensing; see [Ray Test](../../RayTest.md).

## Screenshot

![ray_scan_lidar example](../../../../rsc/docs/image/ray_scan_lidar.png)

## Target

CMake target: `ray_scan_lidar`.

## Run

Run the build-tree executable:

```bash
./build-examples/examples/ray_scan_lidar
```

On Windows, run `ray_scan_lidar.exe` instead.
This example uses RaisimServer. Start `rayrai_tcp_viewer` and connect to port 8080.

## Details

- Sweeps a yaw/pitch grid and uses `rayTest` to emulate LiDAR.
- Displays scan points as instanced boxes colored by range.
- Uses an IMU frame for ray orientation and resets the robot when out of bounds.
