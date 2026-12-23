# Sensors and depth/LiDAR

This page covers aligning rayrai to RaiSim camera sensors, lens distortion and
fisheye lenses, rolling shutters, active stereo depth, capture times, CPU
readback, normal and optical-flow images, bounding boxes, rendering depth and
LiDAR data, appearance randomization of many environments, and the TCP viewer
protocol. The camera models themselves (lens
equations, shutter timing, the active stereo and material models, latency) are
described in [Sensors](../Sensors.md); this page covers how rayrai renders them.
For the general camera control and picking APIs (free-fly, orbit, picking from
the viewer) see [Capture, diagnostics, and headless rendering](./Capture.md).
Captured 3D Gaussian Splatting scenes that sensors can see are described in
[Gaussian splat scenes](./GaussianSplats.md).

For physics and camera rendering on separate threads, use
[Physics snapshots](./PhysicsSnapshots.md). It captures the physics scene under the World mutex
and renders from shared frames with copied calibration and poses. Its
Camera-only render and readback calls let physics advance during GPU work.
The live-sensor overloads described below still read the sensor pose at render
time and require the source World to be protected.

## Sensor alignment

rayrai can align rendering to RaiSim camera sensors. Constructing a
`raisin::Camera` from a RaiSim `RGBCamera`, `DepthCamera`, `SegmentationCamera`,
`NormalCamera`, `OpticalFlowCamera`, `ThermalCamera` or `EventCamera` copies the
sensor's resolution, clip planes, horizontal field of view, and lens model (a GL
context must be current), and sets up the [lens remap](#lens-models) a
distorted lens needs. The sensor overloads of `renderWithExternalCamera`,
`renderDepthPlaneDistance`, `renderSegmentation`, `renderNormals`,
`renderOpticalFlow`, `renderThermal` and `renderEvents` then copy the sensor's world pose into that
camera on every call, render a [rolling shutter](#rolling-shutter) band by band
and an [active stereo](#active-stereo-depth) depth camera with both imagers, and
record the [capture time](#capture-times); `syncRaisimCameraPose` copies the pose
for other render paths. RaiSim sensor rendering is world-object-only: custom visuals, instanced
visuals, point clouds, coordinate frames, and other viewer-only helpers are
excluded from RGB, depth, and LiDAR data-generation passes. Use generic
external-camera rendering only when you intentionally want a viewer render that
includes visualization objects. [Gaussian splat scenes](./GaussianSplats.md) are
the exception: those marked detectable (the default) are part of the scene that
sensors see.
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
match the camera's image size (`outputWidth()` x `outputHeight()`, the render
target unless a [lens remap](#lens-models) resamples it). Hardware and unrecognized renderers convert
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
quality preset. They run the built-in postprocessing unless
`RenderOverrides::postProcess` is `false`, but `getRawImage(rgbCamera)` reads
the scene color before it, so postprocessing and
`setLinearHdrRenderingEnabled(true)` (see [Capture, diagnostics, and headless rendering](./Capture.md))
change only the camera's display output (`getFinalTexture()`), not RGB sensor
images.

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
| `NormalCamera` | `renderNormals()`: unit normals facing the camera, in the camera's frame, $(0, 0, 0)$ where nothing was hit | `NormalGroup::normals`, three `float` per pixel |
| `OpticalFlowCamera` | `renderOpticalFlow()`: backward flow to the camera's previous render and the mask flags | `OpticalFlowGroup::flow`, two `float` per pixel, and `OpticalFlowGroup::mask`, one byte per pixel |
| `SpinningLidar` | `measureSpinningLidarSingleDrawGPU()`: the same scan, point for point | `lidarRangeImage()`, `float` per ray; `writeLidarToSensor()` |

- `capture(world)` copies the render state of one World and the poses of its
  sensors without OpenGL, and advances the heads of its LiDARs to the World
  time, so each environment's worker can call it right after stepping its
  World. Different Worlds may be captured concurrently, but not while
  `render()` runs.
- Cameras of the same kind, resolution and lens form one group, whose
  array is contiguous, ready to wrap as a NumPy or tensor view; cameras with a
  distorted lens share a group only with cameras of the same lens (the same
  lookup table). Adding a camera
  resizes it, so take views after the last `add*Camera()`. Field of view, clip
  planes and image offset may differ within a group. A segmentation camera may
  be at most a third of a render target (4096 pixels) tall, since its three id
  images are arranged on the GPU before they are read.
- Fisheye and distorted cameras render a pinhole source image of their rays
  and resample it through the lens as `RayraiWindow` does (see
  [Lens models](#lens-models)), except that colors are filtered from the 8-bit
  image. A group's `lensRemap` flag marks them. Their source is limited to the
  batch's render target: 4096 pixels per side, or less where the GPU's
  texture, renderbuffer or viewport limit is smaller, and a third of that in
  height for segmentation cameras, whose three id images share a tile.
- Rolling-shutter cameras are drawn band by band, each band with the World's
  bodies and the camera moved with their constant twists to the band's time, as in
  [Rolling shutter](#rolling-shutter). Active stereo depth cameras render both
  imagers; their groups hold the return strengths (`DepthGroup::returnStrength`)
  that the camera's stochastic stage reads ([Active stereo depth](#active-stereo-depth)),
  and they see the sensor materials of the bodies as `capture()` copied them. A
  World with active stereo cameras that sets sensor materials and has more
  objects, or an articulated system with more bodies, than the GPU's largest
  texture side (`GL_MAX_TEXTURE_SIZE`) makes `render()` throw
  `std::runtime_error`.
- Images are noise-free. `applyDepthNoise()` and `applyRgbNoise()` apply the
  sensor's noise model in place (for an active stereo camera, with the group's
  return strengths); `writeDepthToSensor()`, `writeRgbToSensor()`
  and `writeSegmentationToSensor()` copy the image into the sensor's capture
  buffers, apply its noise model and commit the capture at the time of the
  World's `capture()` ([capture times](#capture-times)), as `Camera::getRawImage()`
  does, so call either the `apply` or the `write` call of a camera, not both.
  `writeNormalToSensor()` and `writeOpticalFlowToSensor()` copy and commit
  normal and flow images, which have no noise model. They may run for different
  sensors in parallel, but not during `capture()` of their World. A camera whose
  resolution changed after it was added throws there.
- An optical-flow camera's history (its pose, the poses of the bodies and its
  depth image at the previous render) lives in the batch; the first `render()`,
  `OpticalFlowCamera::resetHistory()` and a World time before the previous
  render start a new one.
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
  ambient term, one directional light and up to 16 [mounted lights](../articulated_system/MountedLights.md)
  per World, without shadows, reflections, fog or
  post-processing, gamma encoded, on a uniform background (`setRgbLighting()`
  sets the light, the background and the gamma). Per-World
  [appearance randomization](#appearance-randomization) varies them and the
  colours of the objects. Transparent surfaces are drawn opaque. RGB, depth and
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
- On hardware renderers `render()` reads a page of images back while it renders
  the next ones, through transfer buffers of at most 256 MiB, so a call with
  several sensor kinds or pages takes less than its parts did one by one; the
  images are the same. If `render()` throws (an OpenGL error, or a transfer
  buffer it cannot allocate or map), the LiDARs it read back have their new
  sweeps, the others and its optical-flow cameras keep their previous ones; call
  `render()` again, without `capture()`, to finish. A LiDAR whose transfer lost
  its mapping (a display-mode change can do that) has no sweep until then:
  `lidarSweep()` counts no column and `writeLidarToSensor()` writes an empty scan.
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

### Appearance randomization

Domain randomization trains a policy on images whose lighting and colours vary
from episode to episode, so that it learns to ignore them.
`SensorBatchRenderer::setAppearanceRandomization()` gives every World its own
appearance for the RGB cameras, drawn when `randomizeAppearance(world, episode)`
is called, usually when the World's environment resets:

```cpp
raisin::SensorBatchRenderer::AppearanceRandomization r;
using Distribution = raisin::SensorBatchRenderer::Distribution;
r.seed = 7;
r.lightDirectionMaxAngle = 0.6f;                         // radians
r.lightIntensityScale = Distribution::logUniform(0.5f, 2.f);
r.lightTemperature = Distribution::uniform(3000.f, 9000.f);  // kelvin
r.ambientScale = Distribution::uniform(0.5f, 1.5f);
r.backgroundMix = Distribution::uniform(0.f, 1.f);
r.hueShift = Distribution::uniform(-0.1f, 0.1f);         // turns
r.saturationScale = Distribution::uniform(0.6f, 1.4f);
r.valueScale = Distribution::uniform(0.7f, 1.3f);
r.colorMix = Distribution::uniform(0.f, 0.3f);
batch.setAppearanceRandomization(r);

// When environment i resets for its n-th episode:
batch.randomizeAppearance(i, n);
const auto sample = batch.appearance(i);  // the lighting it drew, for logging
```

| Parameter | Effect |
| --- | --- |
| `lightDirectionMaxAngle` | Turns the light direction by an angle uniform in [0, `lightDirectionMaxAngle`] radians about a uniformly random axis. |
| `lightIntensityScale` | Factor on the light colour. |
| `lightTemperature` | Colour temperature of the light in kelvin, from 1667 to 25000 K (`AppearanceRandomization::kMinLightTemperature` and `kMaxLightTemperature`, the range of the blackbody colour fit), which replaces the light's hue and keeps its luminance; the constant 0 (default) keeps the colour. Clamp a `normal` distribution to this range. |
| `ambientScale` | Factor on the ambient light. |
| `backgroundMix` | Weight of a uniformly random background colour against the base background, mixed in display (gamma-encoded) space, the space of `RgbLighting::background`. |
| `hueShift`, `saturationScale`, `valueScale` | Hue shift (in turns), saturation and brightness factors of every object's albedo, its texture included. |
| `colorMix` | Weight of a uniformly random colour against every object's albedo. |

Each parameter takes a `Distribution`: `constant(v)`, `uniform(a, b)`,
`logUniform(a, b)` (for factors; both bounds positive) or
`normal(mean, std, low, high)`, clamped. The defaults change nothing. Colour
parameters are drawn per object and articulated-system link, so the links of a
robot get different colours. Every draw is a function of the seed, the World
index, the episode, the parameter and the object and body only, so a World's
appearance does not depend on the number of Worlds, the order of the calls or
threads, and `randomizeAppearance(i, n)` with the same `(seed, i, n)` reproduces
it. `clearAppearance(world)` returns a World to the base lighting, and
`appearance(world)` returns the lighting it uses. Setting a new randomization
redraws the Worlds already randomized with their current episodes.

Randomization changes the RGB images only: depth, segmentation, return
strengths and LiDAR scans stay the same, and no material is copied per World.
Gaussian splat scenes keep their captured colours. Invalid distributions (a
`logUniform` bound that is not positive, a temperature distribution that can
leave 1667 to 25000 K, a negative standard deviation, a non-finite value)
throw `std::invalid_argument`. The
[domain randomization example](../examples/rayrai/rayrai_domain_randomization.md)
renders a grid of randomized environments.

## Lens models {#lens-models}

<a id="fisheye-lenses"></a>

A `raisin::Camera` built from a RaiSim camera renders its
[lens](../Sensors.md#camera-lens-models): an ideal pinhole with or without
explicit intrinsics, OpenCV `plumb_bob` and `rational_polynomial` distortion,
and the equidistant fisheye with `k1` to `k4`. Every image the camera produces
(colour, depth, segmentation, return strength, normals, flow) uses the same pixel rays as
RaiSim's CPU cameras, so the CPU and rendered images of a camera line up pixel
for pixel:

- An **ideal pinhole** renders directly. With explicit `fx`, `fy`, `cx`, `cy`
  it renders through the off-axis frustum they define, so an off-centre
  principal point shifts the image as it does on the CPU.
- A **distorted pinhole or fisheye lens** renders an undistorted pinhole image
  (the source) that covers every ray of the lens, and then fills each output
  pixel from the source through a lookup table. The table comes from RaiSim's
  own pixel-to-ray mapping (`raisim::cameraPixelToRay()`), so it is exact for
  every model. Colour is filtered bilinearly; depth, segmentation ids, return
  strengths, normals and flow take the nearest source pixel, so they never mix
  two surfaces.
  Pixels without a ray (beyond a strong lens's fold, or outside a fisheye's
  image circle) are black, hold depth 0 and background ids (-1).

The source is an off-axis pinhole window around the valid rays. Its pixel
density follows the lens, fisheye and distorted pinhole alike: where
neighbouring image pixels look along the closest rays (the centre of a barrel
or fisheye lens), the source still has at least one pixel per image pixel. The
source may therefore be larger than the image, up to three times per axis and
at most 4096 pixels per side. A lens that would need more gets an evenly lower
density, which undersamples its densest part. `Camera::setMaxLensSourceSize(width, height)`
lowers the 4096-pixel limit of later `configureSensorLens()` calls for render
targets that cannot hold more, and `SensorBatchRenderer` limits the source to
its tile capacity ([Many environments](#rayrai-sensor-batch)).
`Camera::rtWidth()` and `rtHeight()` give the render size, `outputWidth()` and
`outputHeight()` the image size that readbacks and sensors use. A fisheye
renders rays up to 89.5° from the axis, an image circle of at most 179°.
Cameras with the same lens, image size, offset and source limits share one
table, and `SensorBatchRenderer` groups them; configuring a camera again with an
unchanged lens keeps its table.

A remapped camera keeps the source and the lens image apart:

- the scene colour (`getSceneColorTex()`, `bindSceneFbo()`) holds the pinhole
  **source**, `rtWidth()` x `rtHeight()` pixels;
- the images the camera produces have its image size, `outputWidth()` x
  `outputHeight()`: depth, segmentation, return strength, normals and flow are
  resampled into targets of that size. An RGB sensor readback (`getRawImage()`)
  reads the scene colour before post-processing, resampled through the lens
  (`getOutputColorTex()`), as the readback of a pinhole camera reads its scene
  colour, so post-processing changes neither. `getFinalTexture()` shows the
  post-processed colour resampled through the lens, for display, and the
  remapped scene colour when post-processing did not run.

The colour render of a remapped camera leaves out screen-space reflections and
screen-space ambient occlusion (GTAO), as the fisheye cameras of earlier
versions did.

For a camera that is not built from a RaiSim sensor, call
`Camera::configureSensorLens(lens, hFovRad, width, height, xOffset, yOffset)`,
which sets the projection and returns the render size to allocate.
`Camera::needsLensRemap()` reports whether a camera renders through a table.
Viewer render scaling (`viewerRenderScale` below 1) keeps the remap.
`RayraiWindow::captureSupersampledRgba()` keeps the off-axis window of explicit
pinhole intrinsics, so each output pixel averages the samples inside it, and
throws `std::invalid_argument` for a remapped camera, whose table maps image
pixels rather than render pixels; render such a camera with
`renderWithExternalCamera()`.

## Rolling shutter

A camera whose [shutter](../Sensors.md#rolling-shutter) is rolling is rendered
by `RayraiWindow`'s sensor overloads (`renderWithExternalCamera(sensor, ...)`,
`renderDepthPlaneDistance(sensor, ...)` for ideal and active stereo depth,
`renderSegmentation(sensor, ...)`, `renderNormals()`, `renderOpticalFlow()`) and by
`SensorBatchRenderer` in bands of rows (or columns). Each band is rendered at
the readout time of its middle row, $\Delta t$ after the capture: every body
and the camera move from their pose at the capture with a constant twist,
their linear and angular velocity at the capture, and the band's rows are
kept. A body whose pivot $\boldsymbol{c}$ moves at $\boldsymbol{v}$ while it
turns at $\boldsymbol{\omega}$ carries each of its points $\boldsymbol{x}$ to

$$
\boldsymbol{c} + \boldsymbol{v}\,\Delta t
  + \boldsymbol{R}(\boldsymbol{\omega}\,\Delta t)\,(\boldsymbol{x} - \boldsymbol{c}),
$$

where $\boldsymbol{R}(\boldsymbol{\omega}\,\Delta t)$ turns by the angle
$\lVert\boldsymbol{\omega}\rVert\,\Delta t$ about $\boldsymbol{\omega}$. The pivot
of a single body is its centre of mass, so a mesh or compound whose centre of
mass lies away from its origin spins about the centre of mass, as it does in
the simulation; the pivot of an articulated-system link is its frame origin,
moving with that point's velocity. Static bodies and terrain stay in place.
The image therefore shows the skew of a camera turning or moving during the
readout and the distortion of fast or spinning objects, exactly while the
velocities stay constant over the readout. The capture keeps the time of the
first row.

`shutter.bands` sets the number of bands, 16 when it is 0, and at most one per
row. A band's rows share one instant, so the timing error of a row is at most
half a band, $T_r / (2N)$ with $N$ bands; with 16 bands and a 30 ms readout,
under 1 ms. Each band is a full render of the camera, so the cost grows with
the number of bands. Gaussian splat scenes are static and stay in place; each
band sees them from the camera's pose at its time. A
rolling-shutter camera needs the sensor overloads, which know the camera's
velocity; the render calls without a sensor draw it with a global shutter.

## Active stereo depth

A depth camera with `depthModel = ACTIVE_STEREO`
([active stereo depth cameras](../Sensors.md#active-stereo-depth-cameras)) is
rendered by `renderDepthPlaneDistance(sensor, camera)` with both imagers: the
left imager's depth and return strength, the right imager's depth from its own
pose, and the check of which left pixels the right imager sees. The right
imager has the camera's lens and image, as on the CPU: with a distorted or
fisheye lens, a point counts as seen only where the lens images it, before its
fold, on a pixel of the image that has a ray, so the invalid band at the left
edge and the stereo shadows follow the lens. The return
strength of every surface comes from the
[sensor material](../Sensors.md#sensor-materials) of its object and body,
looked up from the first collision body of that body; glass is seen through and
mirrors give no return outside the glint angle, as in the CPU ray cast.
The materials are those of the frame drawn, the window's copy of the bound
World or the applied [physics snapshot](./PhysicsSnapshots.md), which carries
them (`PhysicsSnapshot::sensorMaterials`), so a render from a snapshot does not
read the live World. Visualization objects use the default material. A World
that sets sensor materials and has more objects, or an articulated system with
more bodies, than the GPU's largest texture side (`GL_MAX_TEXTURE_SIZE`) is a
fatal error, since the materials are uploaded as one texel per body. Detectable [Gaussian splat scenes](./GaussianSplats.md#what-cameras-see)
are seen by both imagers with the scene's sensor material.
`Camera::getRawImage(sensor)` then reads the depth and the return strengths
(`DepthCamera::getReturnStrengthArray()`) and runs the camera's stochastic stage
on the CPU, which removes stereo shadows, draws detections and adds the
disparity noise. The rendered and CPU-cast images of one camera agree except at
silhouettes, where a rasterized pixel and a ray through the pixel centre can
see different surfaces.

```cpp
auto& p = depth->getProperties();
p.depthModel = raisim::DepthCamera::DepthCameraProperties::DepthModel::ACTIVE_STEREO;
p.activeStereo = raisim::DepthCamera::DepthCameraProperties::realSenseD435().activeStereo;
depth->updateRayDirections();

raisin::Camera camera(*depth);
viewer.renderDepthPlaneDistance(*depth, camera);  // left and right imagers
camera.getRawImage(*depth);                        // depth with stereo holes and noise
```

`SensorBatchRenderer` renders active stereo depth cameras the same way; their
groups have `activeStereo` set and the return strengths in `returnStrength`.
An active stereo camera must be rendered with the sensor overload (or the
batch), which knows its baseline; reading one back without an active stereo
render of the camera is a fatal error.

## Capture times

The sensor overloads record the world time of the scene they rendered in the
camera, for each kind of image separately (`Camera::getSensorCaptureTime(image)`
with a `Camera::ShutterImage`; renders without a sensor, `bindSceneFbo()` for the
color image, `bindLinearDepthFbo()` for the depth image, and a reallocation of
the image's render target clear that time to `NaN`), so one camera that renders a depth image and later a color image
commits each with its own time. `getRawImage(sensor)` with `SensorStorageMode::SENSOR_SETTER` writes the
sensor's capture buffers, applies its noise, and commits the capture at that
time. The sensor's `getUpdateTimeStamp()` then reports when the image was
taken, and a sensor with a [latency](../Sensors.md#capture-latency) delivers it
that much later, in `World::integrate()`. `SensorBatchRenderer`'s
`write*ToSensor()` calls commit at the time of the World's `capture()`, and the
GPU LiDAR commits its scan at the sweep time. A sensor with a latency needs this
time, so reading it back after a render without its sensor is a fatal error;
`setSensorCaptureTime(image, time)` sets the time explicitly for a camera
rendered another way.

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

std::vector<int32_t> labels(size_t(camera.outputWidth()) * camera.outputHeight());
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

## Thermal and event cameras

`RayraiWindow::renderThermal(sensor, camera)` renders a
[thermal camera](../Sensors.md#thermal-camera): it draws the segmentation of
`renderSegmentation()` from the sensor's pose and gives every pixel the apparent
temperature of the body it sees, then writes and commits the sensor's capture.
The temperatures travel with the physics snapshot (`PhysicsSnapshot::thermal`,
a `raisim::ThermalScene`), so a renderer that draws copied snapshots reads them
from the copy. With a snapshot shown, render with the camera overload and read
the result into the sensor:

```cpp
raisim::ThermalCamera thermal(properties, nullptr, {0, 0, 0}, raisim::Mat<3, 3>::getIdentity());
raisin::Camera camera(thermal.getProperties());  // projection and segmentation target
const auto snapshot = capture.capture(*world);
viewer.applyPhysicsSnapshot(snapshot);
// place camera.position, front, up and right
viewer.renderThermal(camera);
camera.setSensorCaptureTime(raisin::Camera::ShutterImage::SEGMENTATION, snapshot->simTime);
camera.getRawImage(thermal);                      // temperatures, noise, quantization, range
```

The camera overload does not know which time it rendered, so set the capture time before
`getRawImage()`; without it, a thermal camera with a [latency](../Sensors.md#capture-latency)
is a fatal error and one without keeps its time stamps.

Pixels agree with the CPU ray cast of the `RAISIM` source wherever both see the
same body; they differ along silhouette edges, where raster sampling and ray
casting pick different sides, and where rayrai draws a visual mesh that is not a
collision body. When `drawVisualizationObjects` is enabled, a visual carrying a body's
segmentation IDs reads that body's temperature. Other visuals read the
ambient temperature.

`RayraiWindow::renderEvents(sensor, camera)` renders an
[event camera](../Sensors.md#event-camera): the color image an RGB camera at the
sensor's pose would see, with the sensor overrides of
`renderWithExternalCamera()`, read as linear luminance
(`Camera::readSceneLuminance()` undoes the camera's display gamma; with
[linear HDR rendering](./RenderQuality.md#linear-hdr-rendering) the scene color
is already linear) and passed to `EventCamera::addFrame()` at the world time.
Render it at the frame rate the scene's motion needs, 500 Hz to 2 kHz for moving
robots, which costs a full render per frame; small images (320 x 240) keep it
cheap. With a snapshot shown, render the color image with
`renderWithExternalCamera(camera, overrides)` and call
`camera.getRawImage(eventCamera, frameTime)` with the snapshot's time.

Lighting matters to an event camera as it does to a real one: shadows that move
fire events, and a uniform dark scene fires few. Tone mapping compresses
highlights, so prefer linear HDR rendering when bright surfaces move.

## Normal and optical-flow images

`RayraiWindow::renderNormals(sensor, camera)` renders a
[normal camera](../Sensors.md#normal-camera) and
`renderOpticalFlow(sensor, camera)` an
[optical-flow camera](../Sensors.md#optical-flow-camera), with the geometry of
`renderDepthPlaneDistance()`, through the camera's lens and shutter. Construct
the `Camera` from the sensor and read the result into the sensor, which commits
it at the [capture time](#capture-times):

```cpp
raisin::Camera normalCamera(*normals);  // allocates only the normal target
raisin::Camera flowCamera(*flow);       // allocates the flow target; keeps the flow history

viewer.renderNormals(*normals, normalCamera);
normalCamera.getRawImage(*normals);     // NormalCamera::getNormalArray() layout
viewer.renderOpticalFlow(*flow, flowCamera);
flowCamera.getRawImage(*flow);          // flow and mask, OpticalFlowCamera layout
```

- **Normals** are the interpolated vertex normals of the visual meshes,
  turned to face the camera and expressed in the sensor's `frame` (the world,
  or the camera's OpenCV optical frame); pixels without a surface hold
  $(0, 0, 0)$. The CPU ray cast reports the normals of the collision shapes,
  face normals for meshes, so the two differ on curved meshes and where visual
  and collision shapes differ. `Camera::readNormals()` reads them into a buffer
  of your own.
- **Optical flow.** The render stores, for every pixel, where its surface
  point was at the camera's previous render, from the pose its body had then
  (bodies matched by object id and body index); the flow, the mask flags and
  the visibility test against the previous depth image are then computed on
  the CPU with RaiSim's lens functions, as `OpticalFlowCamera::update()` does.
  The `Camera` keeps the history (camera pose, body poses per rolling-shutter
  band, and depth image); the first render, a render of another sensor with the
  same `Camera`, an earlier world time, `OpticalFlowCamera::resetHistory()` and
  `setProperties()` start a new one. Visualization objects and deformable
  objects have no previous pose and lack `kHasHistory`. Granular particles are
  not drawn in sensor images at all.

Over a camera that yaws, a translating sphere, a turning articulated link and a
wall uncovered behind a box, the rendered images match the CPU ray casts of the
same cameras within 1 degree for normals and 0.25 px for flow, with the same
mask flags on interior pixels, for a pinhole and a `plumb_bob` lens, in
`RayraiWindow` and in `SensorBatchRenderer` (`addNormalCamera()`,
`addOpticalFlowCamera()`, see [Many environments](#rayrai-sensor-batch)).
Gaussian splat scenes are not drawn in these images.

## Bounding boxes

A segmentation image gives the **tight** 2D box of each instance, around its
visible pixels ([bounding boxes](../Sensors.md#bounding-boxes)). rayrai also
knows each instance's geometry and adds what the image cannot show:

```cpp
viewer.renderSegmentation(*segmentation, camera);
camera.getRawImage(*segmentation);                     // INSTANCE or PANOPTIC, no latency
std::vector<raisim::BoundingBox2D> boxes;
std::vector<raisin::BoundingBox3D> boxes3D;
raisim::computeBoundingBoxes2D(*segmentation, boxes);  // tight boxes
viewer.computeBoundingBoxes(camera, boxes, boxes3D);   // loose boxes, truncation, 3D boxes
```

- The **loose** box (`looseXMin` ... `looseYMax`) is the image extent of the
  whole instance, its hidden parts included, clipped to the image, in
  continuous pixel coordinates (pixel $(i, j)$ covers $[i, i + 1) \times [j, j + 1)$).
  rayrai bounds each of the instance's meshes by its oriented box, clips it at
  the near and far planes and projects it through the lens. Through an
  undistorted pinhole the box contains the image of every point of the
  geometry; it is exact for box-shaped meshes and larger than the silhouette of
  a round shape. Through a distorted or fisheye lens the curved image of each
  edge is sampled at points about 16 pixels apart (at most 32 per edge), so the
  box can miss a slight bulge of an edge between samples.
- `truncation` is the fraction of the extent outside the image, as in KITTI.
  `occlusionRatio` is not computed and stays -1.
- `BoundingBox3D` gives the axis-aligned box of the instance's geometry in its
  body frame (`localMin`, `localMax`), the body's pose (`worldFromLocal`), and
  the box in the camera's OpenCV optical frame: its centre (`centerCamera`),
  edge lengths (`sizeCamera`) and rotation (`quaternionCamera`, `w x y z`).

An instance is one body of one world object with the ids of the segmentation
images. Every instance with a mesh in view, between the clip planes and
overlapping the image, gets a loose box and a 3D box, including instances that no pixel shows:
they are added with zero visible pixels and an empty tight box, as in
Omniverse Replicator's loose boxes. Custom and instanced visuals and ground
planes get no box. The boxes use the World state and camera pose of the last
render (for a rolling shutter, those at the capture time), and the geometry
that render drew: visual meshes, or collision meshes while collision bodies are
shown. A segmentation camera with a [latency](../Sensors.md#capture-latency)
delivers its images later than the render, so take the tight boxes of such a
camera from the images `Camera::readSegmentation()` reads.
`SensorBatchRenderer::segmentationBoundingBoxes(camera, boxes2D, boxes3D)`
gives the tight, loose and 3D boxes of a batch segmentation camera after
`render()` and before the next `capture()` of its World.
`rayrai_segmentation_benchmark` reports the cost of the tight boxes alone and
with the loose and 3D boxes.

## TCP viewer protocol

The rayrai TCP viewer protocol is explicitly versioned. The current viewer sends a
protocol header with feature bits before each request, and the server replies with the
negotiated feature set. A viewer rejects newer unsupported protocol versions with a clear
error instead of attempting to parse an incompatible stream.

Current feature bits cover the explicit header, deformable delta streaming, sim
control, contact ownership tags, actuator state, scene files, body-frame
offsets, fluid volumes, application controls, wrench sensors, segmentation
cameras, visual articulated system records, sensor image offsets, voxel maps
and camera models. Deformable objects send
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
  `kProtocolFeatureSensorImageOffset`, `kProtocolFeatureVoxelMaps`, and
  `kProtocolFeatureCameraModels` — the currently negotiated feature bits (see [RaisimServer](../RaisimServer.md));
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
pose and lens (with `kProtocolFeatureCameraModels`, the OpenCV distortion, shutter
and depth model too), returns BGRA or metric-depth buffers in a sensor-update
message, adds the return strengths for an active stereo depth camera, and
exposes the latest preview in the selected object's Sensors tab. The viewer
has no sensor materials, so every surface of its active stereo renders has the
default material. `RaisimServer` does not ask it for cameras it cannot render:
rolling-shutter cameras (a positive readout time), normal and optical-flow
cameras, and, for a viewer without `kProtocolFeatureCameraModels`, active
stereo depth cameras and pinhole lenses with a non-zero distortion; the server
warns once per camera and client and drops replies for such cameras, and the
viewer refuses a rolling-shutter request itself. IMU and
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
  precision (about 1e-5 of the range), and stores them in the sensor frame in
  the LiDAR's capture scan, applies its noise model and commits the scan at the
  sweep time, so a LiDAR with a [latency](../Sensors.md#capture-latency) delivers
  it later. As on the CPU, rays start at the minimum range and
  the body carrying the sensor is ignored. Pass `objectToExclude` to leave out
  every body of one more object. A LiDAR with the `REFLECTANCE` return model
  ([LiDAR returns from materials](../Sensors.md#lidar-returns-from-materials))
  casts through glass and applies the same return stage as the CPU, from the
  sensor material of each collision body, so the kept points, their
  reflectivity bytes and the random draws are those of `SpinningLidar::update()`
  for the same hits. `SensorBatchRenderer` casts such LiDARs the same way, and
  its `writeLidarToSensor()` applies the return stage; a LiDAR switched to
  `REFLECTANCE` after the `render()` that cast its columns makes it throw
  `std::logic_error`.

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
