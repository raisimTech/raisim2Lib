# Sensors and depth/LiDAR

This page covers aligning rayrai to RaiSim camera sensors, fisheye lenses,
CPU readback, rendering depth and LiDAR data, and the TCP viewer protocol. For
the general camera control and picking APIs (free-fly, orbit, picking from the
viewer) see [Capture, diagnostics, and headless rendering](./Capture.md).

For physics and camera rendering on separate threads, use
[Physics snapshots](./PhysicsSnapshots.md). It captures the physics scene under the World mutex
and renders from shared frames with copied calibration and poses. Its
Camera-only render and readback calls let physics advance during GPU work.
The live-sensor overloads described below still read the sensor pose at render
time and require the source World to be protected.

## Sensor alignment

rayrai can align rendering to RaiSim camera sensors. Constructing a
`raisin::Camera` from a RaiSim `RGBCamera`, `DepthCamera` or `SegmentationCamera` copies the
sensor's resolution, clip planes, horizontal field of view, and lens model (a GL
context must be current). The sensor overloads of `renderWithExternalCamera`
`renderDepthPlaneDistance` and `renderSegmentation` then copy the sensor's world pose into that
camera on every call; `syncRaisimCameraPose` does the same for other render
paths. RaiSim sensor rendering is world-object-only: custom visuals, instanced
visuals, point clouds, coordinate frames, and other viewer-only helpers are
excluded from RGB, depth, and LiDAR data-generation passes. Use generic
external-camera rendering only when you intentionally want a viewer render that
includes visualization objects.
Note: `syncRaisimCameraPose` updates `Camera::position/front/up/right` directly;
avoid calling `Camera::update()` immediately afterward unless you also update
`yaw`/`pitch`.

For runnable coverage, see
[Rayrai RGB camera](../examples/rayrai/rayrai_rgb_camera.md),
[Rayrai depth camera](../examples/rayrai/rayrai_depth_camera.md),
[Rayrai segmentation camera](../examples/rayrai/rayrai_segmentation_camera.md),
[Rayrai LiDAR point cloud](../examples/rayrai/rayrai_lidar_pointcloud.md), and
[Rayrai ArUco marker](../examples/rayrai/rayrai_aruco_marker.md) for dedicated
sensor examples. `rayrai_complete_showcase` combines RGB/depth cameras, LiDAR
visualization, camera frustums, raw buffer readback, and custom visuals in one
runnable scene. The sensor overview in [Sensors](../Sensors.md) includes a
longer RGB/depth readback example, and describes segmentation images in
[Segmentation camera](../Sensors.md#segmentation-camera).

To investigate stale depth geometry after removing terrain or primitives, use
the optional [Debug Tool: Heightmap Replacement](../debug_tools/rayrai_heightmap_replacement.md) tool.

RGB/Depth camera workflow (manual source + external camera):

```cpp
auto rgbCam = anymal->getSensorSet("d455_front")->getSensor<raisim::RGBCamera>("color");
auto depthCam = anymal->getSensorSet("d455_front")->getSensor<raisim::DepthCamera>("depth");

rgbCam->setMeasurementSource(raisim::Sensor::MeasurementSource::MANUAL);
depthCam->setMeasurementSource(raisim::Sensor::MeasurementSource::MANUAL);

raisin::Camera rgbCamera(*rgbCam);
raisin::Camera depthCamera(*depthCam);

viewer.renderWithExternalCamera(*rgbCam, rgbCamera, {});   // color image
viewer.renderWithExternalCamera(*depthCam, depthCamera, {}); // optional color view of the depth sensor
viewer.renderDepthPlaneDistance(*depthCam, depthCamera);    // linear depth
```

`renderDepthPlaneDistance` does not need the color render before it; render
the depth camera's color image only when you want to show it.

Synchronous and asynchronous CPU readbacks use tightly packed rows in native byte
order, independently of caller pixel-pack settings or a bound pixel-pack buffer.
They preserve those settings, read-color clamping and framebuffer read-buffer
selection. GPU row flipping and color packing also preserve caller wireframe,
rasterizer-discard and color-logic state.

You can read back the camera buffers on CPU. `getRawImage` reads the scene
color target as 8-bit BGRA (`width * height * 4` bytes), each channel clamped
to [0, 1] and rounded to the nearest 8-bit value; the sensor resolution must
match the camera's render target. Hardware and unrecognized renderers convert
the image to 8 bits and, with `flipVertical`, put it in top-to-bottom row order
on the GPU, so the readback is a plain copy (about 0.12 ms for a 640x480 RGB or
depth image on an RTX 5070).

Software OpenGL readbacks preserve the same BGRA8 conversion and depth bytes as
hardware readbacks, including row order, NaNs and infinities. Keep the camera
alive between frames so capture storage can be reused.

`SensorStorageMode::SENSOR_SETTER` (the default) writes directly into the
RaiSim sensor's image instead of a caller buffer. Measurement noise is assigned
to physical pixels in top-left order for either value of `flipVertical`; the flag
changes row storage, including when row noise or dropout is enabled:

```cpp
const auto& prop = rgbCam->getProperties();
const int width = std::max(1, prop.width);
const int height = std::max(1, prop.height);
std::vector<char> bgra(size_t(width) * size_t(height) * 4);
rgbCamera.getRawImage(*rgbCam, raisin::Camera::SensorStorageMode::CUSTOM_BUFFER,
  bgra.data(), bgra.size(), /*flipVertical=*/false);
```

Depth uses a `float` buffer with `width * height` entries. Constructing a
`Camera` from a `DepthCamera` allocates only the linear-depth target; the
color and post-processing targets are allocated if the camera is later used
for a color render. Keep the camera alive across frames to reuse its buffers,
and destroy it while its owning GL context is current. `Camera` cannot be
copied or moved because it owns GL handles.

The `RGBCamera`/`DepthCamera` overloads of `renderWithExternalCamera`
always render without MSAA, temporal AA, or viewer upscaling, whatever the
quality preset. They do run the built-in postprocessing unless
`RenderOverrides::postProcess` is `false`, so enabling
`setLinearHdrRenderingEnabled(true)` (see [Capture, diagnostics, and headless rendering](./Capture.md)) also changes RGB
sensor images; pass `postProcess = false` to keep the previous output.

## Sensor noise

`Camera::getRawImage(sensor, ...)` applies that sensor's configured noise to
both sensor storage and custom buffers. CPU and GPU LiDAR use the same seeded
range/angle model. Defaults keep clean output, and raw camera readback methods
without a sensor keep their existing behavior. See [Sensor noise](../Sensors.md#sensor-noise) for
units, equations, XML configuration, reset/checkpoint behavior, and model limits.

The [sensor noise example](../examples/rayrai/rayrai_sensor_noise.md) renders
clean and noisy captures of the same scene. TCP previews remain clean while
RaiSim applies measurement noise to committed sensor buffers. Depth previews use
the exact logarithmic shade mapping, with opaque black for invalid returns and
finite positive depths included in the measured range. Preview updates preserve
caller pixel-unpack state and texture bindings.

## Asynchronous readback

`getRawImage` is synchronous. For high-rate capture,
`Camera::setAsyncReadbackEnabled(true, ringSize)` (default 3; values below 2
are raised to 2) enables a ring of pixel-buffer objects:
`readSceneColorRgbaAsync(rgba)` (RGBA8, unlike the BGRA of `getRawImage`)
and `readLinearDepthAsync(depth)` start a readback of the current frame and
return `true` once they have copied an earlier one. The first `ringSize`
calls return `false` while the ring fills, and the copied frame then lags the
latest render by `ringSize` calls.

```cpp
rgbCamera.setAsyncReadbackEnabled(true, 3);
std::vector<unsigned char> rgba;
viewer.renderWithExternalCamera(*rgbCam, rgbCamera, {});
if (rgbCamera.readSceneColorRgbaAsync(rgba, /*flipVertical=*/true)) {
  // rgba holds the frame rendered three calls earlier.
}
```

## Many environments {#rayrai-sensor-batch}

A vectorized RL trainer steps many Worlds and needs the sensor data of all of
them every step. Rendering each with a `RayraiWindow` of its own repeats the
scene update, render-target switch and readback per environment.
`raisin::SensorBatchRenderer` (`rayrai/SensorBatchRenderer.hpp`) renders the
cameras and spinning LiDARs of all Worlds together: it mirrors each World from
[physics snapshots](./PhysicsSnapshots.md), loads every mesh file once for all
of them, draws the cameras of one kind, resolution and lens type into tiles of
one render target, and reads their images back with one read per column of
tiles. LiDAR scans are cast on the GPU into tiles of one target as well and
read back with one read. It needs desktop OpenGL 3.3 (4.1 on macOS) and is
not part of the browser build. Create it, render with it and destroy it with
one OpenGL context current: destroyed with another context current, it leaks
its OpenGL objects, meshes and snapshots with a warning rather than delete
names that belong to that context.

```cpp
raisin::SensorBatchRenderer batch;  // an OpenGL context must be current
for (size_t i = 0; i < worlds.size(); ++i) {
  const size_t world = batch.addWorld(*worlds[i]);
  batch.addDepthCamera(world, *depthCameras[i]);
  batch.addSegmentationCamera(world, *segmentationCameras[i]);
  batch.addRgbCamera(world, *rgbCameras[i]);
  lidars[i]->setMeasurementSource(raisim::Sensor::MeasurementSource::MANUAL);
  batch.addSpinningLidar(world, *lidars[i]);
}

// Every step, after integrate():
for (size_t i = 0; i < worlds.size(); ++i) batch.capture(i);  // may run in each env's worker
batch.render();
const auto& depth = batch.depthGroups().front();
// depth.depth holds depth.cameras.size() images of depth.height x depth.width depths,
// each starting at its top row, in the order of depth.cameras.
const auto& rgb = batch.rgbGroups().front();          // rgb.bgra: [camera][row][column][4]
const auto& ids = batch.segmentationGroups().front(); // ids.ids: [camera][object|body|label][row][column]
const float* ranges = batch.lidarRangeImage(0);       // [pitch][yaw sample] of the latest turn
for (size_t camera : depth.cameras) batch.writeDepthToSensor(camera);  // optional
batch.writeLidarToSensor(0);  // optional: SpinningLidar::getScan() as the CPU cast fills it
```

| Sensor | Drawn as | Group array |
| --- | --- | --- |
| `DepthCamera` | `renderDepthPlaneDistance()`: depth along the optical axis, 0 where nothing was hit | `DepthGroup::depth`, `float` |
| `SegmentationCamera` | `renderSegmentation()`: object, body and label ids, -1 where nothing was hit | `SegmentationGroup::ids`, three `int32_t` images per camera |
| `RGBCamera` | simplified shading (below) | `RgbGroup::bgra`, 4 bytes per pixel, as `Camera::getRawImage()` writes |
| `SpinningLidar` | `measureSpinningLidarSingleDrawGPU()`: the same scan, point for point | `lidarRangeImage()`, `float` per ray; `writeLidarToSensor()` |

- `capture(world)` copies the render state of one World and the poses of its
  sensors without OpenGL, and advances the heads of its LiDARs to the World
  time, so each environment's worker can call it right after stepping its
  World. Different Worlds may be captured concurrently, but not while
  `render()` runs.
- Cameras of the same kind, resolution and lens type form one group, whose
  array is contiguous, ready to wrap as a NumPy or tensor view. Adding a camera
  resizes it, so take views after the last `add*Camera()`. Field of view, clip
  planes and image offset may differ within a group. A segmentation camera may
  be at most a third of a render target (4096 pixels) tall, since its three id
  images are arranged on the GPU before they are read.
- Fisheye cameras render a pinhole image of their field of view and resample
  it through the lens as `RayraiWindow` does (see [Fisheye lenses](#fisheye-lenses)),
  except that colors are filtered from the 8-bit image.
- Images are noise-free. `applyDepthNoise()` and `applyRgbNoise()` apply the
  sensor's noise model in place; `writeDepthToSensor()`, `writeRgbToSensor()`
  and `writeSegmentationToSensor()` copy the image into the sensor (and apply
  its noise model), as `Camera::getRawImage()` does, so call either the
  `apply` or the `write` call of a camera, not both. They may run for different
  sensors in parallel, but not during `capture()` of their World. A camera whose
  resolution changed after it was added throws there.
- Each camera skips the meshes outside its view one by one, so a camera mounted
  on a robot does not draw the robot's meshes outside its view. Height maps are split into
  chunks of 32 x 32 cells for this, so a camera draws only the terrain around
  it. Skipped meshes cannot reach a pixel, so the images do not change.
- Height maps with equal samples, extents, center and heights share one
  captured geometry and one set of meshes across all Worlds (for instance the
  copies of a `HeightMapResource` that RL environments draw their terrain
  from), so the memory of the terrain does not grow with the number of
  environments and a reset that swaps in a terrain seen before builds nothing.
- A camera sees only its own World. Because a tile has other window
  coordinates than a render target of its own, depths can differ from the
  single-camera path in their last bits (about 1e-6 relative), and an edge can
  fall on the other side of a pixel centre in rare pixels; a tile at the origin
  of its target matches exactly.
- RGB cameras are shaded for training, not for looks: the albedo of each
  surface (object or mesh color, vertex colors, albedo texture) lit by an
  ambient term and one directional light, without shadows, reflections, fog or
  post-processing, gamma encoded, on a uniform background (`setRgbLighting()`
  sets the light, the background and the gamma; vary them for domain
  randomization). Transparent surfaces are drawn opaque. RGB, depth and
  segmentation images of one pose cover the same pixels.
- LiDARs must use the `MANUAL` measurement source, or `World::integrate()`
  would advance and cast them on the CPU as well. `render()` casts the yaw
  columns swept since the previous `capture()` and writes them into a full-turn
  range image (rows from the lowest pitch up, `+0` where nothing was hit), which
  keeps the other columns of the turn. A second `capture()` before `render()`
  drops the columns of the first, and so does a change of the sample counts. A
  World with LiDARs is read by `render()`: it must not remove objects or change
  collision geometry between its `capture()` and `render()`. Each World keeps
  its own GPU copy of the height maps and meshes its LiDARs see, even where
  Worlds share them.
- A World, a camera and a LiDAR can each be added once, and a sensor only to
  the World of its robot.

`rayrai_sensor_batch_benchmark` measures ANYmal C, each on its own 8 m height
map with six boxes, with 80x60 cameras and 64x512 LiDARs spinning at 10 Hz,
against one `RayraiWindow` per environment (RTX 5070, one thread, World capture
included; for depth and segmentation the faster of reading each image right
after its render or after all renders):

| Sensor | Environments | One RayraiWindow each | SensorBatchRenderer |
| --- | --- | --- | --- |
| Depth | 16 | 1.29 ms | 0.20 ms (6.5x) |
| Depth | 64 | 5.39 ms | 0.77 ms (7.0x) |
| Depth | 256 | 27.4 ms | 3.24 ms (8.5x) |
| Segmentation | 16 | 1.32 ms | 0.24 ms (5.5x) |
| Segmentation | 64 | 5.42 ms | 0.95 ms (5.7x) |
| Segmentation | 256 | 26.6 ms | 4.08 ms (6.5x) |
| RGB | 16 | 2.61 ms | 0.25 ms (10x) |
| RGB | 64 | 13.8 ms | 0.74 ms (19x) |
| RGB | 256 | 77.0 ms | 3.22 ms (24x) |
| LiDAR | 16 | 1.21 ms | 0.74 ms (1.6x) |
| LiDAR | 64 | 5.03 ms | 2.77 ms (1.8x) |
| LiDAR | 256 | 21.5 ms | 10.3 ms (2.1x) |
| All four | 16 | 7.84 ms | 1.37 ms (5.7x) |
| All four | 64 | 36.1 ms | 5.02 ms (7.2x) |
| All four | 256 | 187 ms | 18.4 ms (10x) |

About 1.2 ms of each 256-environment camera step (2.4 ms with LiDARs) is
`capture()`, which environment workers run in parallel during training. The RGB comparison is with
`renderWithExternalCamera()`, which shades fully with shadows, so it measures
the simpler shading as much as the batching. LiDAR casting itself dominates its
time, so batching saves little beyond one synchronization per LiDAR; the same
scans cast on the CPU take 11.5, 46.4 and 190 ms on one thread.

## Fisheye lenses

A RaiSim camera whose `lens` property is an equidistant fisheye model
(`raisim::CameraLensModel::setOpenCvFisheye(fx, fy, cx, cy, k1, k2, k3, k4)`)
is honored by `raisin::Camera`. The `RGBCamera` and `DepthCamera`
constructors copy the lens, `isFisheyeLens()` reports it, and
`renderWithExternalCamera` resamples the rendered color image through the
OpenCV/ROS equidistant model with `k1`–`k4` distortion. The source view is
rasterized with a horizontal field of view of at most 179°. The linear depth of
`renderDepthPlaneDistance` and the ids of `renderSegmentation` are remapped
the same way at the nearest source pixel, so depth, segmentation and RGB of one
fisheye camera line up and a fisheye `DepthCamera`'s `depthToPointCloud()`
gets the depth its rays expect. Pixels beyond half the horizontal field of view
from the optical axis hold no depth (0) and background ids (-1), as the color
image is black there. For a camera that is not built from a RaiSim sensor, call
`Camera::setLensModel(lens, hFovRad)` and set `zoom` (the vertical field of
view of the rasterized source view) yourself.

## Segmentation {#rayrai-segmentation}

`RayraiWindow::renderSegmentation(sensor, camera)` renders a
`raisim::SegmentationCamera` (see [segmentation camera](../Sensors.md#segmentation-camera)):
each pixel of the camera's `RGBA32I` target holds the world index, body index
and label of the world object it sees, or `-1` in all three. It draws the
geometry of `renderDepthPlaneDistance`, without antialiasing, blending,
weather or post-processing, so the depth and segmentation of a camera agree
pixel for pixel. Read the images into the sensor or into your own buffers:

```cpp
auto* segmentation = robot->getSensorSet("camera_link")
                       ->getSensor<raisim::SegmentationCamera>("segmentation");
raisin::Camera camera(*segmentation);           // resolution, clipping, field of view, lens
viewer.renderSegmentation(*segmentation, camera);
camera.getRawImage(*segmentation);              // the images the segmentation type selects

std::vector<int32_t> labels(size_t(camera.rtWidth()) * camera.rtHeight());
camera.readSegmentation(nullptr, nullptr, labels.data(), labels.size());  // skip images with null
```

Rows come top-first unless `flipVertical` is false; `getSegmentationTexture()`
returns the GL texture for further GPU work. One `Camera` can render the color,
depth and segmentation of a pose in turn, which keeps the three aligned.

Pass `drawVisualizationObjects` to include visuals: `Visuals` and
`InstancedVisuals` write their `getSegmentationIds()`, `-2` as object and
body index (`SegmentationCamera::kNotWorldObject`) and label 0 unless set with
`setSegmentationIds()` or `setSegmentationLabel()`;
`InstancedVisuals::setSegmentationExcluded(true)` leaves a visual out. The TCP
viewer gives the visuals it builds for server objects their server world index,
body index and label (`kProtocolFeatureSegmentation`) and excludes the mesh
batches it draws them with, so a TCP render reports what an in-process one does.
The integer target needs desktop OpenGL; the WebGPU backend does not support it.

## TCP viewer protocol

The rayrai TCP viewer protocol is explicitly versioned. The current viewer sends a
protocol header with feature bits before each request, and the server replies with the
negotiated feature set. A viewer rejects newer unsupported protocol versions with a clear
error instead of attempting to parse an incompatible stream.

Current feature bits cover the explicit header, deformable delta streaming, sim
control, contact ownership tags, actuator state, scene files, body-frame
offsets, fluid volumes, application controls, wrench sensors, segmentation
cameras and visual articulated system records. Deformable objects send
mesh topology during initialization or topology changes; ordinary update
frames send vertex positions only. This keeps dynamic cloth/cube streaming
cheaper while avoiding binary compression until network bandwidth is measured
as a bottleneck. Sim-control messages share the same feature-negotiated request
path.

The protocol constants are defined in `rayrai/TcpProtocolReader.hpp`, which
`rayrai/RaisimTcpCommon.hpp` includes (namespace `raisin::tcp_viewer`):

- `kDefaultPort` — default `RaisimServer` port the viewer connects to
  (8080).
- `kProtocolVersion` — the current wire version. Mismatched versions cause
  the viewer to disconnect with a versioned-protocol error.
- `kProtocolFeatureExplicitHeader`, `kProtocolFeatureDeformableDelta`,
  `kProtocolFeatureSimControl`, `kProtocolFeatureContactObjectTags`,
  `kProtocolFeatureActuatorState`, `kProtocolFeatureSceneFiles`,
  `kProtocolFeatureBodyFrameOffsets`, `kProtocolFeatureFluidVolumes`,
  `kProtocolFeatureControls`, `kProtocolFeatureWrenchSensors`,
  `kProtocolFeatureSegmentation`, `kProtocolFeatureVisualArticulatedType`,
  `kProtocolFeatureSensorImageOffset`, and `kProtocolFeatureVoxelMaps` — the currently negotiated feature bits (see [RaisimServer](../RaisimServer.md));
  `kProtocolSupportedFeatures` is the OR of all bits this build understands.
  The viewer rejects a server update that sets any other bit.
- `kMaxMessageBytes` — maximum accepted message size (default 64 MiB),
  overridable at build time via the
  `RAISIM_TCP_VIEWER_MAX_MESSAGE_BYTES` preprocessor define when very large
  scenes need a larger frame budget.

The wire format is a native-endian binary stream. Each TCP frame begins with
an `int32_t` total-frame-size header (including the 4-byte header itself).
Strings in both directions, including sensor names in sensor-update messages,
carry `int32_t` byte-length prefixes.

Custom TCP clients should use `raisin::tcp_viewer::BufferReader` to decode
frames. It is a non-owning view over the received byte buffer (the buffer must
outlive the reader) with bounds-checked accessors:

```cpp
raisin::tcp_viewer::BufferReader reader(buffer);  // const std::vector<char>&
auto version = reader.read<int>();
auto features = reader.read<std::uint64_t>();
auto name = reader.readString();
auto positions = reader.readFloatVector();
if (!reader.ok) {
  // malformed frame; drop the connection
}
```

Each read advances the cursor (`reader.offset()`) and clears `reader.ok` if
there is not enough data left or a length prefix is invalid. The flag is
sticky, so callers can decode an entire frame and check `ok` at the end
rather than after every field. Besides `read<T>()` and `readString()`, the
reader provides `readBool`, `readVec3f`, `readVec4f`, `readQuatWxyz`,
`readFloatVector`, `readIntVector`, `readByteVector`, and
`readColorMap`.

The current viewer also services `MeasurementSource::MANUAL` RGB/depth
requests received in the scene stream. It renders from the streamed camera
pose and lens, returns BGRA or metric-depth buffers in a sensor-update message,
and exposes the latest preview in the selected object's Sensors tab. IMU and
spinning-LiDAR values remain RaiSim-side. See [Rayrai TCP Viewer](../RayraiTcpViewer.md) for the
full request/response sequence and troubleshooting guidance.

## Depth and LiDAR

The renderer supports a linear depth plane and a GPU LiDAR. The depth pass renders RaiSim world
objects only; visualization-only objects are intentionally ignored so they cannot leak into
training observations. The GPU LiDAR scans the collision geometry, exactly like the CPU LiDAR.

- `renderDepthPlaneDistance` renders camera-plane distance into the camera's
  `R32F` linear-depth texture; pixels without geometry are `0`. Its
  optional `drawVisualizationObjects` argument (default `false`) adds custom
  and instanced visuals; only detectable ones are included unless
  `visualizationObjectsMustBeDetectable` is `false`.
- `measureSpinningLidarSingleDrawGPU` advances the LiDAR head with
  `SpinningLidar::advanceSweep` and casts the swept rays on the GPU against
  the collision bodies of the world (`World::getRayCastBodies`): primitives,
  heightmaps, meshes and voxel maps, intersected exactly. It returns the points of
  `SpinningLidar::update`, ray by ray and in the same order, to float
  precision (about 1e-5 of the range), and stores them in the sensor frame with
  `SpinningLidar::setScan`. As on the CPU, rays start at the minimum range and
  the body carrying the sensor is ignored. Pass `objectToExclude` to leave out
  every body of one more object.

Read the depth texture of an external camera with
`Camera::getLinearDepthTexture()`; `getDepthPlaneTexture()` returns the one
of the viewer's internal camera.

The two LiDAR paths share the head state, so a LiDAR can switch between them at
any update. Both return the same points; they differ in cost. A GPU update pays
a fixed synchronous readback of about 0.1 ms and then casts thousands of rays
almost for free; a CPU update costs about 0.1 to 0.3 µs per ray. For an Ouster
OS1-64 (32,768 rays per turn) over a heightmap, updating at the sensor's 100 Hz
rate, the GPU path is about 8 to 9 times faster; called every 1 ms physics step
(330 rays per update) the two are about even.

Voxel maps cost the GPU less than heightmaps: a full OS1-64 turn over an 84 m × 84 m
voxel terrain takes 0.4 to 0.5 ms on an RTX 2070 SUPER (0.8 ms over the same terrain as a
heightmap), against 9 to 10 ms on the CPU. Rays follow the CPU's rules on voxel faces,
edges and corners: a ray along an edge or through a corner enters only the voxels beyond
it. A voxel map is uploaded on its first scan; after that, an edit uploads only the
16³-voxel bricks it changed, so a turn right after carving or filling a sphere takes
0.44 to 0.51 ms. See [Voxel ray casting](../BenchmarkVoxelRayCasting.md) for comparisons with
other voxel libraries.

1. GPU: `measureSpinningLidarSingleDrawGPU`, preferred when rayrai is
   available and each update casts a few thousand rays or more.
2. CPU: `SpinningLidar::update`, needs no GL context.

GPU example:

```cpp
lidar->updatePose();
const glm::dvec3 posW = raisin::toGlm(lidar->getPosition());
const glm::dmat3 rotW = raisin::toGlm(lidar->getOrientation());
viewer.measureSpinningLidarSingleDrawGPU(*lidar, posW, rotW);
```
