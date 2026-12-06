# Rayrai Example: LiDAR Pointcloud

<video class="doc-video" src="../../../../rsc/docs/video/examples/rayrai_lidar_pointcloud.mp4" poster="../../../../rsc/docs/video/examples/rayrai_lidar_pointcloud.jpg" controls loop muted playsinline preload="metadata" aria-label="Green LiDAR returns flicker over the floor, a red sphere and a large monkey-head mesh around a Go1 lying on the ground, with a blue box, a green cylinder and a yellow capsule nearby"></video>

## Overview

Attaches a Livox LiDAR module to Go1 and visualizes the scan as a point cloud
every frame. Nearby primitives and a static mesh generate richer returns.

## Screenshot

![rayrai_lidar_pointcloud example](../../../../rsc/docs/image/rayrai_lidar_pointcloud.png)

## Target

CMake target: `rayrai_lidar_pointcloud`.

## Run

Run the build-tree executable:

```bash
./build-examples/examples/rayrai_lidar_pointcloud
```

On Windows, run `rayrai_lidar_pointcloud.exe` instead.
This example renders in process with rayrai and does not need `rayrai_tcp_viewer`.

## Details

- Loads Go1 with the `livox_lidar` module and updates the scan each frame.
- Transforms LiDAR points from the sensor frame to the world frame.
- Visualizes the scan as a `raisin::PointCloud`; the point size is set through
  `PointCloud::pointSize`.
