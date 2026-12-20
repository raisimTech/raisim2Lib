# Sensors

RaiSim supports these sensor workflows:

- **URDF-attached sensors** for robots. Sensor metadata is loaded from a sensor
  XML file attached to a URDF link. This is the right workflow for IMU, RGB,
  depth, and spinning LiDAR sensors that should move with an articulated system.
- **[Navigation sensors](#magnetometer-barometer-and-gnss)** for magnetic field,
  pressure, geodetic position and velocity. Read the acquisition and delivery
  times separately when modeling latency.
- **[Thermal cameras](#thermal-camera)** for apparent surface temperatures
  in kelvin, and **[event cameras](#event-camera)** for timestamped changes in
  brightness. Use the CPU or in-process rayrai for thermal images. Event
  cameras need luminance frames from rayrai or your own code.
- **rayrai-rendered RGB, depth and segmentation sensors** for camera
  observations. When rayrai is available, use in-process rayrai rendering with
  `Sensor::MeasurementSource::MANUAL` for camera sensor buffers. This is
  the recommended path for rendered images, screenshots, and dataset generation.
- **Ground-truth cameras** for datasets: surface normals
  ([normal camera](#normal-camera)), optical flow
  ([optical-flow camera](#optical-flow-camera)) and 2D bounding boxes
  ([bounding boxes](#bounding-boxes)), with writers for the common file formats
  ([ground-truth files](#ground-truth-files)).
- **World-level CPU depth-camera capture** only as a deterministic headless
  fallback. `World::captureDepthCamera` casts CPU rays from an arbitrary camera
  pose and returns depth, object segmentation, optional hit points, and a
  timestamp without requiring a renderer.

Cameras model real lenses with OpenCV distortion ([lens models](#camera-lens-models)),
a [rolling shutter](#rolling-shutter) and a [delivery latency](#capture-latency).
Depth cameras can model an Intel RealSense-style
[active stereo camera](#active-stereo-depth-cameras), and LiDARs can drop returns by
[material and range](#lidar-returns-from-materials); both see the world through
[sensor materials](#sensor-materials).

The CPU ray-query paths are single-threaded and deterministic. Use in-process
rayrai rendering for RGB/depth images when it is available. A connected TCP
visualizer can also render due `MANUAL` cameras and return their images to
`RaisimServer`; the server applies the sensor noise when committing those buffers.

## Sensor frames and camera convention

Camera and LiDAR sensors use the RaiSim sensor-frame convention:

- `+X`: forward
- `+Y`: left
- `+Z`: up

Camera depth is the distance along the camera `+X` axis, not the Euclidean ray
length. This matches the existing `DepthCamera` convention and is convenient for
pinhole camera models.

### OpenCV optical frame and pixel coordinates

Lens parameters, normals in the camera frame and the images themselves follow
OpenCV and ROS (the `*_optical_frame` of a ROS camera driver):

- the **optical frame** has `x` to the right, `y` down and `z` forward, along
  the optical axis. A vector in the sensor frame converts as
  $x_{\mathrm{cv}} = -y_s$, $y_{\mathrm{cv}} = -z_s$, $z_{\mathrm{cv}} = x_s$;
  ROS publishes this rotation as the fixed transform from `camera_link` to
  `camera_optical_frame` (roll $-\pi/2$, pitch 0, yaw $-\pi/2$);
- **pixel coordinates** $(u, v)$ have `u` to the right and `v` down, and the
  integer coordinate $(i, j)$ is the *centre* of the pixel in column `i` and row
  `j`. Row 0 is the top row of every image buffer, and column `i` of an image
  looks along the ray of $u = i + \mathrm{xOffset}$, row `j` along
  $v = j + \mathrm{yOffset}$ (the camera's image offset).

An ideal pinhole camera images a point $(x, y, z)$ of the optical frame at
$u = f_x x/z + c_x$, $v = f_y y/z + c_y$. A camera without explicit intrinsics
uses $f_x = f_y = \tfrac{W}{2} / \tan(\mathrm{hFOV}/2)$ (pinhole) or
$\tfrac{W}{2} / (\mathrm{hFOV}/2)$ (fisheye) for an image $W$ pixels wide and
$H$ high, and the image centre $c_x = (W-1)/2$, $c_y = (H-1)/2$ as principal
point. Explicit `fx`, `fy`, `cx` and `cy` (see [lens models](#camera-lens-models))
are used by the CPU rays and by rayrai alike; a pinhole camera with an
off-centre principal point renders through the matching off-axis frustum.

::: info Behaviour change
Explicit `cx` and `cy` are OpenCV pixel coordinates. Earlier versions read them
with the image centre at $(W/2, H/2)$, half a pixel from the OpenCV value, and
only fisheye cameras used them for their rays. Subtract 0.5 from the `cx` and
`cy` of a fisheye camera calibrated for an earlier version to keep its rays;
values from an OpenCV, Kalibr or ROS calibration can be used as they are.
Cameras without explicit intrinsics see exactly what they saw before.
:::

## Camera lens models

Every camera (RGB, depth, segmentation, normal and optical flow) has a `lens`
property of type `raisim::CameraLensModel` (`raisim/sensors/CameraLens.hpp`):
a projection, optional intrinsics and the distortion coefficients of the
projection. The models are those of OpenCV's `calib3d` module, so a camera
calibrated with OpenCV, Kalibr, COLMAP or a ROS camera driver can be simulated
with its calibration file:

| Model | `projection` | Coefficients | Also known as |
| --- | --- | --- | --- |
| Ideal pinhole | `PINHOLE`, distortion `NONE` | none | `pinhole`, `perspective`, `rectilinear`, `simple_pinhole` |
| Brown-Conrady | `PINHOLE`, distortion `PLUMB_BOB` | $k_1, k_2, p_1, p_2, k_3$ | ROS `plumb_bob`, Kalibr `radtan`, COLMAP `OPENCV`, `brown_conrady`, `opencv` |
| Rational polynomial | `PINHOLE`, distortion `RATIONAL_POLYNOMIAL` | $k_1, k_2, p_1, p_2, k_3, k_4, k_5, k_6, s_1, s_2, s_3, s_4, \tau_x, \tau_y$ | ROS `rational_polynomial`, COLMAP `FULL_OPENCV`, `opencv_pinhole` |
| Equidistant fisheye | `FISHEYE_EQUIDISTANT` | $k_1, k_2, k_3, k_4$ | ROS and Kalibr `equidistant`, OpenCV `fisheye`, `kannala_brandt`, `equi` |

Model names are case-insensitive. An unknown name is a fatal error (earlier
versions read it as an ideal pinhole without a warning).

**Pinhole distortion.** A point of the optical frame has the normalized
coordinates $x = X/Z$, $y = Y/Z$ and $r^2 = x^2 + y^2$. The lens moves it to

$$
\begin{aligned}
x_d &= x\,\frac{1 + k_1 r^2 + k_2 r^4 + k_3 r^6}{1 + k_4 r^2 + k_5 r^4 + k_6 r^6}
  + 2 p_1 x y + p_2 (r^2 + 2x^2) + s_1 r^2 + s_2 r^4, \\
y_d &= y\,\frac{1 + k_1 r^2 + k_2 r^4 + k_3 r^6}{1 + k_4 r^2 + k_5 r^4 + k_6 r^6}
  + p_1 (r^2 + 2y^2) + 2 p_2 x y + s_3 r^2 + s_4 r^4,
\end{aligned}
$$

tilts the sensor plane by $\tau_x$ and $\tau_y$ (OpenCV's tilted-sensor model),
and images it at $u = f_x x_d + c_x$, $v = f_y y_d + c_y$. Negative $k_1$ gives
barrel distortion, positive $k_1$ pincushion distortion. `PLUMB_BOB` uses
$k_1, k_2, p_1, p_2, k_3$ only.

**Fisheye.** A ray at the angle $\theta$ from the optical axis lands at the
image radius $f\,\theta_d$ with
$\theta_d = \theta (1 + k_1\theta^2 + k_2\theta^4 + k_3\theta^6 + k_4\theta^8)$,
in the direction of the ray around the axis. A fisheye camera sees rays up to
half its horizontal field of view from the axis, and at most 89.5°: its image
is a circle of diameter `hFOV` (at most 179°), and pixels outside the circle
have no return.

**Pixels without a ray.** RaiSim maps every pixel back to its ray by inverting
the model numerically. A strong distortion can fold over: beyond some radius,
further pixels would map to rays nearer the axis. Pixels beyond the fold, and
pixels outside a fisheye's image circle, have no ray. They hold no return in
every image: `NaN` depth, background ids (-1) in segmentation, a zero normal,
and zero flow with an empty mask. They are black in rendered colour images.
CPU ray casts and rayrai images use the same inverse and agree pixel for pixel.

::: info Behaviour change
CPU depth and segmentation cameras with a fisheye lens now apply the `k1`
to `k4` coefficients (earlier versions applied them in rayrai only), and their
pixels outside the image circle have no return instead of a ray past the
field of view.
:::

### Setting a lens in C++

`setOpenCvPinhole()` takes the camera matrix and distortion vector of an OpenCV
calibration or of a ROS `CameraInfo` (`K` and `D`); `D` may have 0, 4, 5, 8, 12 or
14 values in OpenCV order, and its length selects the model (4 or 5:
`PLUMB_BOB`, more: `RATIONAL_POLYNOMIAL`, none: `NONE`). `setOpenCvFisheye()`
takes the four fisheye coefficients:

```cpp
auto& p = depth->getProperties();
p.lens.setOpenCvPinhole(615.2, 615.7, 323.1, 238.4,             // fx, fy, cx, cy (pixels)
                        {-0.28, 0.074, 0.0019, -0.0011, 0.0});  // k1 k2 p1 p2 k3
depth->updateRayDirections();

auto rgbProperties = rgb->getProperties();
rgbProperties.lens.setOpenCvFisheye(285.0, 285.0, 424.5, 400.5,  // fx, fy, cx, cy
                                    -0.0063, 0.0405, -0.0369, 0.0062);  // k1..k4
rgbProperties.hFOV = 2.8;                                         // image circle, radians
rgb->setProperties(rgbProperties);
```

`setModel(name)` selects a model by name and keeps the coefficients.
`cameraMatrix(lens, width, height, hFOV)` returns `K` (row-major) with the
derived values filled in, `cameraDistortionCoefficients(lens)` returns `D` as a
ROS `CameraInfo` stores it, and `lens.distortionModel()` its
`distortion_model` string (`plumb_bob`, `rational_polynomial`, `equidistant`
or `none`).

### Mapping pixels and rays

`cameraPixelToRay(lens, intrinsics, u, v, ray)` gives the unit direction of
the ray through the pixel $(u, v)$ in the optical frame, and
`cameraRayToPixel(lens, intrinsics, ray, u, v)` the pixel at which the lens
images a direction, for example to project known points into an image.
`intrinsics` are the camera's resolved intrinsics,
`resolveCameraIntrinsics(lens, width, height, hFOV)`. Both use the model the
sensors use, and both return `false` where the lens has no answer:

- a pixel beyond the fold of a strong distortion has no ray;
- a direction at or beyond the fold has no pixel. The lens would image it on a
  pixel that belongs to another direction, nearer the axis, so a point outside
  the field of view would appear inside the image;
- a direction on or behind the image plane of a pinhole camera has no pixel,
  and neither has the direction opposite a fisheye's axis.

The fold is where the image radius stops growing with the angle of the ray
from the axis. For a pinhole lens it is the normalized radius $r$ at which the
radial profile
$r\,(1 + k_1 r^2 + k_2 r^4 + k_3 r^6)/(1 + k_4 r^2 + k_5 r^4 + k_6 r^6)$ stops
increasing, or at which its denominator reaches zero; for a fisheye it is the
angle at which $\theta_d(\theta)$ stops increasing. A lens without distortion
does not fold. The image circle of a fisheye is a property of the camera, set
by its `hFOV` (`fisheyeMaxRayAngle(hFOV)`), not of the lens: these functions
also map pixels and directions outside it, where the camera itself has no ray.

Each of these calls prepares the inverse of the lens anew. To map many points
through one lens, build a `raisim::CameraLensInverse` once. It finds where the
lens folds and how far its distorted image reaches, and then gives the results
of `cameraPixelToRay()` (`pixelToRay()`), `cameraRayToPixel()`
(`rayToPixel()`), `undistortNormalizedPoint()` (`undistort()`) and
`undistortFisheyeAngle()` without that work per point. `foldLimit()` returns
the fold: the squared normalized radius $x^2 + y^2$ for a pinhole lens, the ray
angle for a fisheye, and infinity for a lens that does not fold. The CPU ray
tables and rayrai's lens remap are built this way.

```cpp
const auto& p = camera->getProperties();
const raisim::CameraIntrinsics k =
    raisim::resolveCameraIntrinsics(p.lens, p.width, p.height, p.hFOV);
const raisim::CameraLensInverse lens(p.lens);
for (const std::array<double, 3>& point : pointsInOpticalFrame) {  // x right, y down, z forward
  double u = 0., v = 0.;
  if (!lens.rayToPixel(k, point, u, v)) continue;  // behind the camera or beyond the fold
  const double column = u - p.xOffset, row = v - p.yOffset;
  // inside the image if column and row lie in [-0.5, width - 0.5) and [-0.5, height - 0.5)
}
```

### Lenses in URDF and sensor XML

A camera element takes the model as a `projection` (or `lens`, or
`distortion_model`) attribute, and the intrinsics and coefficients in a
`<lens>`, `<intrinsics>` or `<distortion>` child, each optional, read in that
order. A child can name the model too, as `type` (or `projection`, or
`distortion_model`); the last name read wins. Coefficients are named attributes (`k1` ... `k6`, `p1`, `p2`, `s1` ...
`s4`, `tau_x`, `tau_y`) or one `d` list in OpenCV order:

```xml
<camera horizontal_fov="1.2" projection="plumb_bob">
  <image width="640" height="480"/>
  <clip near="0.1" far="20"/>
  <intrinsics fx="615.2" fy="615.7" cx="323.1" cy="238.4"/>
  <distortion d="-0.28 0.074 0.0019 -0.0011 0.0"/>
</camera>

<camera horizontal_fov="2.8">
  <image width="848" height="800"/>
  <clip near="0.05" far="20"/>
  <lens type="equidistant" fx="285" fy="285" cx="424.5" cy="400.5"
        k1="-0.0063" k2="0.0405" k3="-0.0369" k4="0.0062"/>
</camera>
```

Without a model name, named pinhole coefficients select `PLUMB_BOB` if only
$k_1, k_2, p_1, p_2, k_3$ are nonzero, and `RATIONAL_POLYNOMIAL` if any other is.
A `d` list selects the model by its length, as `setOpenCvPinhole()` does. A
fisheye takes `k1` to `k4` only. Giving both `d` and named coefficients, a `d`
of another length, `PLUMB_BOB` with rational, prism or tilt terms, or a camera
named undistorted (`none`, `pinhole`, `perspective`, `rectilinear`) with a `d`
list or nonzero coefficients other than `k1` to `k4` is an error. World XML files written by
`World::exportToXml()` store the model as `distortion` (0: none, 1: plumb_bob,
2: rational_polynomial) and the coefficients as `distortion_k1` ...
`distortion_tau_y`.

::: info Behaviour change
RaiSim 2.19.0 stored the `k1` to `k4` of every lens element as fisheye
coefficients, so they had no effect on a pinhole camera. A camera without a
model name whose `<lens>`, `<intrinsics>` or `<distortion>` element has nonzero
`k1`, `k2` or `k3` is now distorted as `PLUMB_BOB`, and one with a nonzero `k4`
as `RATIONAL_POLYNOMIAL`, where $k_4$ is a coefficient of the denominator; name
a model to make the intent explicit. A camera named undistorted (for example
`projection="pinhole"`) whose only nonzero coefficients are `k1` to `k4` is
read as 2.19.0 read it: the coefficients are ignored with a warning naming the
camera. World XML files
that 2.19.0 exported kept such coefficients as fisheye `k1` ... `k4` of a
pinhole camera; they also load with a warning and without those coefficients,
so the camera sees what it saw before. Export the world again to drop them.
:::

## How to attach a sensor to a link

Before further explanations, we clarify some terms used throughout this page.
**sensor** means one measurement stream, such as an RGB camera, a depth camera,
an IMU, or a LiDAR scan. **sensor_set** means a set of sensors contained in one
link. For example, an Intel RealSense-like link can contain RGB, depth, and IMU
sensors.

Create a link for a sensor set and give it a `sensor` attribute:

```xml
<link name="realsense_d435" sensor="realsense435.xml"/>
```

Such a link must be empty: its inertial, visual and collision elements are
defined in the sensor XML file. The sensor XML file should be stored in the same
directory as the URDF file. If it is not found, RaiSim searches
`[urdf_dir]/sensor`, `[urdf_dir]/sensors`, `[urdf_dir]/..`, and
`[urdf_dir]/../sensors`. For a URDF given as a string, the resource directory
passed to `World::addArticulatedSystem()` takes the place of `[urdf_dir]`.
An example sensor file is
[realsense435.xml](https://github.com/raisimTech/raisim2Lib/blob/master/rsc/anymal_c/sensors/realsense435.xml).
An example URDF is
[anymal_sensored.urdf](https://github.com/raisimTech/raisim2Lib/blob/master/rsc/anymal_c/urdf/anymal_sensored.urdf).

## Measurement source and update modes

The update method is selected with `raisim::Sensor::setMeasurementSource`:

- `RAISIM`: measurement is computed by RaiSim. The owning articulated system
  refreshes it during `World::integrate()` on a fixed grid of deadlines
  `1 / update_rate` apart, at the first step that reaches each deadline
  (see [Update timing](#update-timing)). This is the default for IMU,
  spinning LiDAR, magnetometer, barometer and GNSS sensors. `DepthCamera` and `SegmentationCamera` support
  RaiSim-side CPU ray updates, but use this for headless fallback rather than
  for rendered camera images when rayrai is available. `NormalCamera` and
  `OpticalFlowCamera` support it too, and `ThermalCamera` ray-casts the
  temperatures. `RGBCamera` and `EventCamera` cannot use it, and neither can
  a camera with a [rolling shutter](#rolling-shutter): a ray cast sees the world at
  one instant, so selecting `RAISIM` for it is a fatal error.
- `MANUAL`: user code writes the buffers. This is the default for RGB, depth,
  segmentation, normal, optical-flow, thermal and event cameras. Use it for in-process rayrai
  rendering or real hardware integration.

### Update timing

RaiSim-sourced IMUs, depth cameras and LiDARs count their deadlines in physics
steps: the time of a deadline is the sum of the time steps since the grid
started, not the world time. A sensor takes each deadline at the first step
that reaches it and drops the deadlines a step goes past, without shifting the
grid. It takes at most one sample per step, so its long-run rate equals
`update_rate` up to the physics rate, even when the period is not a multiple of
the time step. A 30 Hz depth camera at 1000 Hz is updated 34, 33, 33, 34, 33,
33, ... steps apart, 30 times per simulated second, and a 500 Hz IMU at
2000 Hz exactly every fourth step, without slipping.

A sample is stamped with the world time at the end of its step and describes
the world at that instant: ray-cast cameras and LiDARs run after every object
of the step has moved, and IMUs and navigation sensors read their system after
it moved, so all sensors of a step agree with each other and with a manual
`update()` or a rayrai render made after the step.

The world time stamps the samples (`getUpdateTimeStamp()`). Changing it with
`World::setWorldTime()` between steps does not move the grid, so a world clock
that disagrees with the time step (time kept in whole nanoseconds at 3000 Hz)
does not slip the samples. A step that ends before the last step the sensor
counted starts a new episode: the grid starts again with an update at once.
Setting the world time back by more than one step does this; setting it back
by one step or less goes unnoticed, as the next step then ends at or after the
last one (at the same time, it counts as already done). The grid also starts
again, with an update at once, when `setUpdateRate()` changes the rate. When the
world time moves forward by more than one and a half time steps between two
steps the sensor counts (it was not updated for some steps, for example while
its source was `MANUAL`, or the world time was set forward), that time counts
as physics time. A spinning LiDAR's head still turns
by the world time between its updates (see [Spinning LiDAR](#spinning-lidar)).
Force and tactile sensors keep their own acquisition clock.

`MANUAL` cameras also retain a nominal sample grid when scheduled
through `Sensor::isUpdateDue(worldTime)` and `setUpdateTimeStamp(acquisitionTime)`.
The first acknowledged image anchors the grid. Later images retain the remainder
after their deadlines: at 1000 Hz, a 30 Hz camera uses 34, 33, 33, ... step
intervals instead of waiting 34 steps after every image (29.4 Hz). A 300 Hz camera
uses 4, 3, 3, ... steps; relative to its first image, updates occur at
0, 4, 7, 10, 14, ... ms. Polling does not consume a deadline, and acknowledging the same
image twice does not advance it twice. Missed deadlines are skipped without
shifting the remaining grid.

`RaisimServer` schedules viewer images from a compensated clock advanced by the
configured physics time steps, for cameras on both world robots and visual-only
articulated systems. It records this clock and the world timestamp when it
requests an image. A delayed reply acknowledges that acquisition time, so render
or transport delays do not restart the period. `getUpdateTimeStamp()` remains the
acquisition world time, not the reply arrival time. Checkpoints preserve the
camera grid and its clock. When a camera's image size (or a segmentation
camera's type) changes, the server sends the new properties to the viewer
before requesting the camera again; an image the viewer was rendering with the
old properties is dropped and does not count as a sample.

For viewer scheduling, a world-time correction applied after an integration step
and no larger than half that step leaves the camera clock unchanged. Larger
jumps, and time changes without an intervening integration since the preceding
clock edit, adjust it. Setting the current time again has no effect. A backward
acquisition timestamp or a rate/source change establishes a new grid at the next
acknowledged image.

Outside `RaisimServer`, the public polling/acknowledgment API uses the timestamps
the application supplies. In-process rendering remains application-driven; use
this API when enforcing a camera update rate.

There is no `VISUALIZER` measurement source in the RaiSim API. TCP camera
requests use `MANUAL` sensors: a connected visualizer renders requested frames,
and `RaisimServer` writes the returned images and acquisition timestamps.

Recommended RGB/depth usage with rayrai sets camera sensors to `MANUAL` and
lets the renderer fill or read back the buffers. See [Using sensors with rayrai](#using-sensors-with-rayrai)
for a complete example. Use `RAISIM` CPU depth updates only when rayrai is not
available or when a deterministic headless ray-query fallback is required.

For RGB sensors, RaiSim does not synthesize color in the physics engine. Write
the buffer manually, preferably from in-process rayrai rendering when it is
available, or from real hardware:

```cpp
auto* rgb = sensorSet->getSensor<raisim::RGBCamera>("color");
rgb->setMeasurementSource(raisim::Sensor::MeasurementSource::MANUAL);
std::vector<char> rgba(size_t(rgb->getProperties().width) *
                       size_t(rgb->getProperties().height) * 4);
rgb->setImageBuffer(rgba);
```

When reading sensor buffers from another user-managed thread, use
`std::scoped_lock`:

```cpp
{
  std::scoped_lock lock(*depth);
  const auto& image = depth->getDepthArray();
  // read image here
}
```

## Rolling shutter

A camera's `shutter` property (`raisim::CameraShutter`, in
`raisim/sensors/SensorModels.hpp`) selects a global or a rolling shutter. A
global shutter exposes every pixel at the capture time. A rolling shutter, as
in most CMOS cameras, starts the exposure of one row after the other: the
capture's timestamp is the exposure start of the **first** row (the Kalibr
convention), and with $H$ rows read in the readout time $T_r$, row $r$ starts
$r\,T_r/(H-1)$ later:

| Field | Default | Meaning |
| --- | --- | --- |
| `type` | `GLOBAL` | `GLOBAL` or `ROLLING`. |
| `readoutTime` | 0 | $T_r$ in seconds, from the first row's exposure start to the last row's. A rolling shutter with $T_r = 0$ acts as a global one. |
| `readoutDirection` | `TOP_TO_BOTTOM` | `TOP_TO_BOTTOM`, `BOTTOM_TO_TOP`, `LEFT_TO_RIGHT` or `RIGHT_TO_LEFT`; the last two read columns instead of rows. |
| `bands` | 0 | Number of bands a renderer splits the image into: 16 when 0, at most one per row (or column). |

`CameraShutter::pixelTimeOffset(column, row, width, height)` gives the exposure
start of a pixel relative to the timestamp.

While the camera or the scene moves, the rows see different instants: a camera
yawing at $\omega$ shifts each row by $\omega f_x T_r/(H-1)$ pixels against the one
above, so vertical edges lean, and a fast object is skewed by its own image
speed. rayrai renders rolling-shutter RGB, depth (active stereo included),
segmentation, normal and optical-flow cameras in bands (see
[rolling shutter in rayrai](./rayrai/Sensors.md#rolling-shutter)). Each band
shows the scene at the exposure time of its middle row, so a row is timed up to
half a band's readout time off, $T_r/(2N)$ with $N$ bands: 0.94 ms for a 30 ms
readout in 16 bands. The `RAISIM` ray-cast source sees the world at one instant
and rejects a rolling-shutter camera, and the TCP viewer does not render one
(see [RaisimServer](./RaisimServer.md#sensor-measurements)).

In URDF or sensor XML, a `<shutter>` child of `<camera>` configures it. Kalibr's
`line_delay` (the delay between consecutive rows, $T_r/(H-1)$) may replace
`readout_time`; giving both is an error:

```xml
<camera horizontal_fov="1.2">
  <image width="640" height="480"/>
  <clip near="0.1" far="20"/>
  <shutter type="rolling" readout_time="0.03" readout_direction="top_to_bottom"/>
</camera>
```

World XML files store the fields as `shutter` (0: global, 1: rolling),
`readout_time`, `readout_direction` (0 to 3, in the order above) and
`shutter_bands`.

## Capture latency

A real camera or LiDAR delivers a measurement some time after it was taken.
RGB, depth, segmentation, normal, optical-flow and thermal cameras and spinning
LiDARs have two properties for this, as the IMU and the load sensors have:

- `latency`: the constant delay $L$ from acquisition to delivery, in seconds;
- `latencyJitter`: the width $J$ of an extra delay drawn uniformly from
  $(0, J)$ for every capture.

Both default to zero, and together they may not exceed 60 s. A capture taken
at world time $t_i$ is delivered at the first physics step whose world time
reaches

$$
t^{\mathrm{d}}_i = \max\left(t^{\mathrm{d}}_{i-1},\; t_i + L + J u_i\right),
\qquad u_i \sim \mathcal U(0, 1),
$$

so captures arrive in the order they were taken even with jitter, and latency
is rounded up to whole physics steps. When several captures fall due at one
step, the newest is delivered. Deliveries happen in `World::integrate()` for
the sensors of every articulated system of the world, whatever their
measurement source, so a capture rendered by rayrai and committed now reaches
`getDepthArray()` a few steps later. The visual articulated systems of a
`RaisimServer` are not part of the world, and `World::integrate()` does not
step them; the server delivers their captures against the world time, in
`integrateWorldThreadSafe()` and in every frame it sends, so an image the TCP
viewer renders for such a camera also arrives after the latency. The jitter comes from a stream derived from
the sensor's noise seed, so it is reproducible and does not change the noise
draws.

| Accessor | Meaning |
| --- | --- |
| `getDepthArray()`, `getImageBuffer()`, `getObjectImage()`, `getScan()`, ... | The delivered capture. Until the first delivery they keep what they held before (zeros for a new sensor). |
| `getUpdateTimeStamp()` | Acquisition time of the delivered capture; negative before the first delivery. (`SpinningLidar::getTimeStamp()`, the time of its delivered scan, starts at 0, so use `getUpdateTimeStamp()` or `getDeliveryTimeStamp()` to tell whether a scan has arrived.) |
| `getDeliveryTimeStamp()` | World time at which the delivered capture arrived. |
| `getAcquisitionTimeStamp()` | Acquisition time of the newest capture, delivered or not. The `MANUAL` sample grid (`isUpdateDue()`) follows it. |
| `getPendingCaptureCount()` | Captures on their way. |
| `getDroppedCaptureCount()` | Captures dropped because 256 were already on their way. A warning is printed at the first drop; reduce the latency or the update rate. |
| `capturesDelayed()` | Whether the sensor has a latency or jitter. |

Setting the world time back before the newest acquisition (a new episode)
discards the captures on their way. Changing the properties resets the queue,
the drop counter and the jitter stream. World checkpoints save the captures on
their way, and a restored world delivers them at the same steps.

Every writer of a capture, the CPU `update()`, rayrai and `RaisimServer`, fills
the sensor's capture buffers and commits them with the acquisition time:

```cpp
auto& depth = depthCamera->getCaptureDepthArray();  // the delivered image if there is no latency
std::copy(myDepth.begin(), myDepth.end(), depth.begin());
depthCamera->applyNoise();                           // noise model (and active stereo stage)
depthCamera->commitCapture(world.getWorldTime());    // queued, delivered after the latency
```

The capture buffers are `getCaptureImageBuffer()` (RGB),
`getCaptureDepthArray()`, `getCaptureReturnStrengthArray()` and
`getCapture3DPoints()` (depth), `getCaptureObjectImage()`,
`getCaptureBodyImage()` and `getCaptureLabelImage()` (segmentation),
`getCaptureNormalArray()`, `getCaptureFlowArray()`, `getCaptureMaskArray()` and
`getCaptureScan()` (LiDAR). Without latency they are the delivered buffers
themselves, so committing copies nothing and the sensor behaves exactly as
before. A capture needs a finite acquisition time, and a commit whose time or
capture buffers are invalid is rejected before it acknowledges the sample, so
the sensor's timestamps and `MANUAL` sample grid stay as they were. The manual setters (`setDepthArray()`, `setImageBuffer()`,
`setScan()`, ...) still replace the delivered data at once, for hardware data
and playback.

::: info Behaviour change
rayrai commits the captures it writes into a sensor: `Camera::getRawImage(sensor)`
with `SensorStorageMode::SENSOR_SETTER` after one of `RayraiWindow`'s sensor
overloads (`renderWithExternalCamera(sensor, ...)`,
`renderDepthPlaneDistance(sensor, ...)`, `renderSegmentation(sensor, ...)`,
`renderNormals()`, `renderOpticalFlow()`),
`SensorBatchRenderer`'s `write*ToSensor()` calls and the GPU LiDAR now set
`getUpdateTimeStamp()` to the world time of the rendered scene and acknowledge
the sample on the `MANUAL` sample grid; applications no longer need to call
`setUpdateTimeStamp()` after a readback. A sensor with a latency must be
rendered with a sensor overload, since its capture needs that time; a readback
after a render without the sensor is then a fatal error, while one into a
sensor without latency keeps its timestamps.
:::

In URDF or sensor XML, `latency` and `latency_jitter` are attributes of the
`<sensor>` element, in seconds; World XML uses the same names:

```xml
<sensor name="depth" type="depth" update_rate="30" latency="0.033" latency_jitter="0.004">
  <data/>
  <camera horizontal_fov="1.2">
    <image width="640" height="480"/>
    <clip near="0.1" far="20"/>
  </camera>
</sensor>
<sensor name="lidar" type="spinning_lidar" update_rate="10" latency="0.05">
  <!-- yaw, pitch, range, spin and model elements as usual -->
</sensor>
```

## Depth camera

`raisim::DepthCamera` stores a float array with `width * height` entries.
Finite values are plane depth in meters. CPU ray captures use `NaN` for
missing pixels; clean raw renderer captures may retain a different missing-return
encoding. Active noise models normalize invalid depths to `NaN`.

CPU-only fallback update:

```cpp
auto* depth = anymal->getSensorSet("depth_camera_front_camera_parent")
                ->getSensor<raisim::DepthCamera>("depth");
depth->setMeasurementSource(raisim::Sensor::MeasurementSource::RAISIM);

world.integrate();     // refreshes the image at the sensor's update rate
depth->update(world);  // optional: ray-cast a new image now

const auto& z = depth->getDepthArray();
const int w = depth->getProperties().width;
const int h = depth->getProperties().height;
float centerDepth = z[(h / 2) * w + (w / 2)];
```

Convert depth to a point cloud:

```cpp
std::vector<raisim::Vec<3>> pointsWorld;
depth->depthToPointCloud(depth->getDepthArray(), pointsWorld, false);

std::vector<raisim::Vec<3>> pointsSensor;
depth->depthToPointCloud(depth->getDepthArray(), pointsSensor, true);
```

The camera intrinsics are defined by width, height, horizontal field of view
(`hFOV`), optional pixel offsets and the [lens](#camera-lens-models). If you
modify camera properties after loading, call `updateRayDirections()` before the
next update.

### Active stereo depth cameras

The default depth model (`depthModel = IDEAL`) reports the exact optical depth
of every surface, plus the optional [noise](#sensor-noise-models). With
`depthModel = ACTIVE_STEREO`, a depth camera behaves like an Intel RealSense
D400 camera: an infrared projector paints a dot pattern, and the camera finds
each pixel of its left infrared imager in the image of a right imager a
`baseline` $B$ away. The disparity $d$ of a match gives the depth
$z = f_x B / d$. The depth image is aligned with the left imager, which is the
sensor frame; the right imager sits at $(0, -B, 0)$, to the right in the image.
The model reproduces the artifacts that follow from this:

- **Stereo shadows.** A point the right imager does not see has no depth: a
  nearer surface hides it, or it is outside the right imager's image. Since the
  right imager is to the right, the holes lie along the left side of
  foreground objects, and a band about $f_x B / z$ pixels wide along the left
  edge of the image has no depth, as in real RealSense images.
- **Minimum range.** The matcher searches disparities up to `maxDisparity`
  pixels, so surfaces closer than $z_{\min} = f_x B / d_{\max}$ have no depth.
- **Depth noise that grows with distance.** The disparity has an error of
  standard deviation $\sigma_d$ (`subpixelNoiseStd`, Intel's "subpixel RMS"), so
  the depth error grows with the square of the distance,
  $\sigma_z \approx z^2 \sigma_d / (f_x B)$, and the disparity is rounded to
  `disparityResolution` pixels, which gives depth steps that also grow as $z^2$.
  The error is white, or correlated over `noiseCorrelationLength` pixels.
- **Edges.** Depth edges jitter sideways by `edgeShiftStd` pixels, and the
  depth of a foreground surface spreads up to `edgeFatteningPixels` pixels over
  the background, as the matching window of a real camera does.
- **Material holes.** The projector's light must come back strong enough. A
  surface at depth $z$ returns the strength
  $S = \rho_{\mathrm{eff}} \cos\theta / z^2$, with $\rho_{\mathrm{eff}}$ its
  effective near-infrared reflectance ([sensor materials](#sensor-materials))
  and $\theta$ the angle between the ray and its normal. The camera's
  specification states that a Lambertian target of reflectance
  $\rho_{\min}$ (`minReflectance`) at the range $r_{\min}$
  (`minReflectanceRange`) is detected with probability 0.9, which sets the
  threshold $S_{\mathrm{th}} = \rho_{\min}/r_{\min}^2$; the detection law is
  below. Dark surfaces, far surfaces and surfaces seen at grazing angles lose
  their depth first. Glass is seen through, so the camera measures what is
  behind it, and a mirror gives no depth, unless either faces the camera within
  the glint angle.

A pixel whose surface returns the strength $S$ is detected with probability

$$
P(S) = \frac{1}{1 + \exp\left(-\dfrac{\ln (S/S_{\mathrm{th}})}{\sigma_s} - \ln 9\right)},
$$

where $\sigma_s$ is `detectionSoftness`, the width of the transition in
$\ln S$. With $\sigma_s = 0$, a pixel is detected exactly when
$S \ge S_{\mathrm{th}}$. The probability is 0.9 at the specified threshold,
so with $\sigma_s > 0$ a target slightly weaker than specified is still often
seen, and much weaker ones rarely.

The geometric part (depths, which surfaces each imager sees, return
strengths) comes from the CPU ray cast (`update()` with the `RAISIM` source) or
from rayrai ([active stereo in rayrai](./rayrai/Sensors.md#active-stereo-depth)).
Both give the right imager the camera's lens and image: it sees a point when
the lens images the point, before its fold, on a pixel of the image that has a
ray and nothing nearer hides it, so the invalid band at the left edge follows
a distorted or fisheye lens.
It fills `getReturnStrengthArray()`, one float per pixel next to the depth:
$\rho_{\mathrm{eff}} \cos\theta$ of the surface seen, or a negative value where
the right imager does not see it. `applyNoise()` then turns the capture into a
measurement: it removes the stereo shadows, draws the detections, moves the
edges and adds the disparity noise. Its draws are keyed by the capture and the
pixel, so a pixel's noise does not depend on the others. The ordinary noise
fields (`mean`, `std`, `stdDepthSquared`, `resolution`, `dropoutProbability`)
apply afterwards; leave them off unless you want both.

| Property | XML attribute | Meaning |
| --- | --- | --- |
| `depthModel` | `type` | `IDEAL` (default) or `ACTIVE_STEREO`. |
| `activeStereo.baseline` | `baseline` | Distance from the left to the right imager, m. |
| `activeStereo.maxDisparity` | `max_disparity` | Largest disparity searched, px; 0 disables the minimum range. |
| `activeStereo.subpixelNoiseStd` | `subpixel_noise_std` | Disparity noise $\sigma_d$, px. |
| `activeStereo.disparityResolution` | `disparity_resolution` | Disparity step, px; 0 disables rounding. |
| `activeStereo.noiseCorrelationLength` | `noise_correlation_length` | Correlation length of the disparity noise, px; up to 1 is white noise. |
| `activeStereo.edgeShiftStd` | `edge_shift_std` | Sideways jitter of depth edges, px. |
| `activeStereo.edgeFatteningPixels` | `edge_fattening_pixels` | Spread of foreground depth over the background, px. |
| `activeStereo.detection.minReflectance` | `min_reflectance` | $\rho_{\min}$ of the detection specification, 0 to 1. |
| `activeStereo.detection.minReflectanceRange` | `min_reflectance_range` | $r_{\min}$ of the detection specification, m. |
| `activeStereo.detection.detectionSoftness` | `detection_softness` | $\sigma_s$; 0 is a hard threshold. |
| `activeStereo.detection.glintAngle` | `glint_angle` | Angle from the normal within which glass and mirrors return a glint, rad (default 0.035). |

Two presets set the camera to a RealSense depth stream. Values not given in a
data sheet are stated as such:

| Field | `realSenseD435()` | `realSenseD415()` | Source |
| --- | --- | --- | --- |
| Image | 848 x 480 | 1280 x 720 | Depth stream resolution with the lowest minimum range. |
| `fx`, `fy` | 430.1 px | 920 px | Calibrated imagers shipped with SAPIEN's RealSense presets; `hFOV` follows, 89.2° and 69.6° (data sheet: 87° and 65° nominal). The principal point is the image centre. |
| `baseline` | 50 mm | 55 mm | Intel RealSense D400 series data sheet. |
| `clipNear` | 0.195 m | 0.45 m | Data sheet minimum depth (Min-Z) at this resolution. |
| `maxDisparity` | 110 px | 112 px | $f_x B / z_{\min}$: the minimum depth is the disparity search limit. |
| `clipFar` | 10 m | 10 m | SAPIEN's maximum depth; the data sheet only states more than 3 m. |
| `subpixelNoiseStd` | 0.08 px | 0.08 px | Keselman et al. 2017 (R200, static); Intel quotes 0.05 to 0.1 px. At 2 m this gives $\sigma_z$ = 15 mm (D435, 0.74 %, as measured in arXiv 2501.07421) and 6 mm (D415). |
| `disparityResolution` | 1/32 px | 1/32 px | Five subpixel bits of the R200; not published for the D400 series. |
| `noiseCorrelationLength` | 0 | 0 | White noise; the spatial correlation is not published. |
| `edgeShiftStd` | 0.25 px | 0.25 px | Edge jitter of the Habitat (Redwood) and BlenderProc (Azure Kinect) noise models. |
| `edgeFatteningPixels` | 3 | 3 | Half of a 7 x 7 matching window. |
| `minReflectance` | 0.15 | 0.15 | Lower end of the 15–95 % reflectivity over which Microsoft specifies the Azure Kinect's range; Intel publishes none. |
| `minReflectanceRange` | 3 m | 4 m | Data sheet range ("0.2 m to over 3 m", "0.3 m to over 4 m"). |
| `detectionSoftness`, `glintAngle` | 0, 0.035 rad | 0, 0.035 rad | No published values. |
| `shutter` | global | rolling, `readoutTime` 0 | Data sheet imager shutters; Intel does not publish the D415 readout time, so set it to simulate one. |

The presets have no latency; Intel states only that the depth latency is
about one frame, so set `latency` to the frame time (1/30 s at 30 fps) to model
it. Apply a preset in C++ and keep the sensor's names:

```cpp
auto& p = depth->getProperties();
const std::string name = p.name, fullName = p.full_name;
p = raisim::DepthCamera::DepthCameraProperties::realSenseD435();
p.name = name;
p.full_name = fullName;
depth->updateRayDirections();
```

In URDF or sensor XML, a `<depth_model>` child of `<camera>` selects the model.
Its `preset` (`realsense_d435` or `realsense_d415`) sets the active-stereo
parameters only; the image size, field of view, intrinsics and clip planes come
from the camera element as usual. Attributes override the preset:

```xml
<sensor name="depth" type="depth" update_rate="30" latency="0.033">
  <data/>
  <camera horizontal_fov="1.5565">
    <image width="848" height="480"/>
    <clip near="0.195" far="10"/>
    <intrinsics fx="430.1" fy="430.1"/>
    <depth_model preset="realsense_d435" min_reflectance="0.2"/>
  </camera>
</sensor>
```

`type="active_stereo"` without a preset starts from the defaults of the
properties: a 0.05 m baseline, 0.08 px disparity noise, detection of a 10 %
target at 10 m, and no minimum range, rounding, edge effects or correlation.
World XML stores the model as `depth_model` (0: ideal, 1: active stereo) next
to the attributes above.

## RGB camera

`raisim::RGBCamera` stores an image buffer with `width * height * 4` bytes
(4 bytes per pixel, rows contiguous). RaiSim itself does not render RGB and does
not interpret the channel order; rayrai's `Camera::getRawImage()` writes BGRA.
Use rayrai or manual hardware input; `update()` is a fatal error for an RGB
camera.

Manual buffer update:

```cpp
auto* rgb = anymal->getSensorSet("depth_camera_front_camera_parent")
              ->getSensor<raisim::RGBCamera>("color");

auto& prop = rgb->getProperties();
std::vector<char> rgba(size_t(prop.width) * size_t(prop.height) * 4);

// Fill rgba as R, G, B, A bytes.
for (int y = 0; y < prop.height; ++y) {
  for (int x = 0; x < prop.width; ++x) {
    const size_t k = 4 * (size_t(y) * size_t(prop.width) + size_t(x));
    rgba[k + 0] = char(255);
    rgba[k + 1] = char(0);
    rgba[k + 2] = char(0);
    rgba[k + 3] = char(255);
  }
}

rgb->setImageBuffer(rgba);
```

## Segmentation camera

`raisim::SegmentationCamera` reports what each pixel sees. It fills up to three
`int32` images of `width * height` values, in rows from the top-left pixel
(index `row * width + col`):

- the **object image** holds the world index of the object
  (`Object::getIndexInWorld()`, `World::getObject(index)`),
- the **body image** holds the body of that object, in
  `ArticulatedSystem::getBodyNames()` order (0 for single bodies, compounds,
  height maps and deformables),
- the **label image** holds the semantic label of that body.

Pixels that see nothing between the near and the far plane hold
`SegmentationCamera::kBackground` (-1) in every image. Rayrai visuals that are
not RaiSim objects, drawn only when a render includes visualization objects,
hold `SegmentationCamera::kNotWorldObject` (-2) as object and body index and
label 0, unless `Visuals::setSegmentationIds()` gives them other ids.

The segmentation type selects the images: `SEMANTIC` fills the label image,
`INSTANCE` the object and body images, and `PANOPTIC` (the default) all three.
`getObjectImage()`, `getBodyImage()` and `getLabelImage()` return empty vectors
for the images the type does not select. A world index is the object's index
when the image was taken: `World::removeObject()` moves the last object into
the index it frees.

### Labels and classes

A label is a non-negative integer; 0 means unlabeled. The world keeps a table of
class names for them:

```cpp
const int32_t robotClass = world.addSegmentationClass("robot");
robot->setSegmentationLabel(robotClass);  // every body of the robot
robot->setBodySegmentationLabel("gripper", world.addSegmentationClass("gripper"));
box->setSegmentationLabel(world.addSegmentationClass("box"));

const auto& labels = camera->getLabelImage();
const std::string& name = world.getSegmentationClassName(labels[pixel]);
```

`addSegmentationClass()` returns the label a name already has, or the next free
label (labels start at 1). `setSegmentationClassName(label, name)` names a
label of your choice. A body label set with `setBodySegmentationLabel()` takes
precedence over the object label; `clearBodySegmentationLabels()` removes them.
Links merged into their parent through fixed joints are part of the parent body.
World XML exports and checkpoints keep the labels and the class table.

When displaying the label image, all objects with the same semantic label have
the same color, regardless of their RGB appearance. For example, two boxes
labeled `Box` share a color. Colorize the object image instead to give each
object instance its own color. The [segmentation camera example](./examples/rayrai/rayrai_segmentation_camera.md#semantic-classes-and-object-instances)
shows both modes beside the RGB image.

### URDF, XML and .rscene

A URDF link declares a segmentation camera like a depth camera, with an
optional `<segmentation type="...">` (`semantic`, `instance` or `panoptic`)
inside its `<camera>` element:

```xml
<sensor name="segmentation" type="segmentation" update_rate="30">
  <origin xyz="0.1 0 0" rpy="0 0 0"/>
  <camera horizontal_fov="1.2">
    <image width="640" height="480"/>
    <clip near="0.05" far="20"/>
    <segmentation type="panoptic"/>
  </camera>
</sensor>
```

A `<segmentation>` element placed next to `<camera>` instead of inside it is
not read, and the camera keeps the default type, `panoptic`. The
[lens](#lenses-in-urdf-and-sensor-xml), [shutter](#rolling-shutter) and
[latency](#capture-latency) settings of the other cameras apply as well. In a world
XML file, an object takes `segmentation_label="4"` or `segmentation_class="box"`
(one of the two), an articulated system also takes per-body labels, and
`<segmentation_classes>` names labels:

```xml
<raisim version="1.0">
  <segmentation_classes>
    <class label="1" name="floor"/>
  </segmentation_classes>
  <objects>
    <ground name="floor" segmentation_label="1"/>
    <articulated_system name="arm" urdf_path="arm.urdf" segmentation_class="robot">
      <body_segmentation body="tip" class="gripper"/>
    </articulated_system>
  </objects>
</raisim>
```

In a `.rscene` file, the `semanticClass` key of an object or articulated record
labels it with that class.

### Measuring segmentation images

With rayrai, render the camera and read the images back. The images agree pixel
for pixel with `renderDepthPlaneDistance()` from the same camera, without
antialiasing, blending, weather or post-processing; a fisheye or distorted lens
is resampled at the nearest pixel:

```cpp
auto* camera = robot->getSensorSet("head")->getSensor<raisim::SegmentationCamera>("segmentation");
raisin::Camera renderCamera(*camera);

viewer->renderSegmentation(*camera, renderCamera);  // copies the sensor pose
renderCamera.getRawImage(*camera);                   // fills the sensor's images

std::vector<unsigned char> rgba;
raisim::SegmentationCamera::colorize(camera->getLabelImage(), rgba);  // for display
```

`Camera::readSegmentation()` reads the three images into buffers of your own.
A connected `rayrai_tcp_viewer` renders the `MANUAL` segmentation cameras of a
`RaisimServer`'s robots and returns their images, as for RGB and depth cameras.

With the `RAISIM` source, `update(world)` casts one ray per pixel from the near
to the far plane against the collision bodies of the world, ignoring the body
the camera is attached to. Rayrai draws visual meshes, so the two differ where a
body's visual and collision shapes differ. Both follow the camera's lens,
including its distortion, with the same pixel rays.

In Python, `getObjectImage()`, `getBodyImage()` and `getLabelImage()` return
`(height, width)` `int32` arrays, or `None` for images the type does not
select, and `raisimpy.rayrai.Camera.readSegmentation()` returns the three
rendered images.

### Display colors and Python

`SegmentationCamera::colorize(ids, rgba, background)` gives each non-negative id
a fixed color and negative ids the background color (transparent black by
default).

```python
camera = robot.getSensorSet("camera_link").getSensor("segmentation")
camera.setMeasurementSource(raisim.SensorMeasurementSource.RAISIM)
world.integrate()
objects = camera.getObjectImage()  # (H, W) int32, -1 for background
labels = camera.getLabelImage()
colors = raisim.SegmentationCamera.colorize(labels)  # (H, W, 4) uint8
mask = objects == table.getIndexInWorld()
```

## Normal camera

`raisim::NormalCamera` (`raisim/sensors/NormalSensor.hpp`, sensor type
`normal`) reports the unit normal of the surface each pixel sees, as ground
truth for training and evaluating normal estimation. Its image holds
`width * height * 3` floats, row-major from the top-left pixel
(`(row * width + column) * 3 + axis`). Every normal faces the camera (a
surface seen from behind reports its flipped normal), and pixels that see
nothing between the clip planes hold $(0, 0, 0)$.

The `frame` property selects the frame of the normals: `WORLD` (the default)
or `CAMERA`, the [OpenCV optical frame](#opencv-optical-frame-and-pixel-coordinates)
of the camera, in which a surface facing the camera has a negative `z`
component. The camera has the geometry of the other cameras: image size and
offset, clip planes, field of view, [lens](#camera-lens-models),
[shutter](#rolling-shutter) and [latency](#capture-latency).

With the `RAISIM` source, `update(world)` casts one ray per pixel against the
collision geometry of the world (ignoring the body the camera is mounted on)
and stores the geometric normal of the shape it hits: the face normal of a
mesh, the exact normal of a primitive or height map. With `MANUAL` (the
default) a renderer writes the image, which then holds the normals of the
visual meshes (see
[normal and optical-flow images in rayrai](./rayrai/Sensors.md#normal-and-optical-flow-images)).
The TCP viewer does not render normal cameras; `RaisimServer` leaves them out
of the frames it sends and warns once for each `MANUAL` one.

```xml
<sensor name="normals" type="normal" update_rate="30">
  <camera horizontal_fov="1.2">
    <image width="640" height="480"/>
    <clip near="0.1" far="20"/>
    <normal frame="camera"/>
  </camera>
</sensor>
```

```cpp
auto* normals = robot->getSensorSet("head")->getSensor<raisim::NormalCamera>("normals");
normals->setMeasurementSource(raisim::Sensor::MeasurementSource::RAISIM);
world.integrate();                                      // updates at the camera's rate
const std::vector<float>& n = normals->getNormalArray(); // n[(row * width + col) * 3 + axis]
```

## Optical-flow camera

`raisim::OpticalFlowCamera` (`raisim/sensors/OpticalFlowSensor.hpp`, sensor
type `optical_flow`) reports how far each pixel's surface point moved in the
image since the camera's previous capture. The flow is **backward** and
**causal**: for the point seen at pixel $\boldsymbol{p}$ now, the flow is
$\boldsymbol{p}_{\mathrm{prev}} - \boldsymbol{p}$, where
$\boldsymbol{p}_{\mathrm{prev}}$ is where the same material point was imaged in
the previous capture of this camera, through the same lens. Both components are
in pixels: $\Delta u$ to the right and $\Delta v$ down. A point on a rigid body
moves with that body, so the flow contains the motion of the camera and of
every body, including articulated links. This is the convention of the motion
vectors of Isaac Lab and Omniverse Replicator and the backward flow of
BlenderProc; datasets such as KITTI and Sintel store forward flow, from a frame
to the next, which differs not only in sign but in the pixel it is stored at.

The flow image holds `width * height * 2` floats
(`(row * width + column) * 2 + {0: du, 1: dv}`), and a mask image holds one
byte of flags per pixel:

| Flag | Value | Set when |
| --- | --- | --- |
| `kHit` | 1 | The pixel sees a surface between the clip planes. |
| `kHasHistory` | 2 | There is a previous capture, and the surface's body existed then. |
| `kInFrame` | 4 | The lens images the point at $\boldsymbol{p}_{\mathrm{prev}}$ (in front of a pinhole camera, before the fold of the lens), and $\boldsymbol{p}_{\mathrm{prev}}$ lies inside the image on a pixel that has a ray (inside a fisheye's image circle). |
| `kVisible` | 8 | The point was not hidden at the previous capture: its previous depth matches the previous depth image at $\boldsymbol{p}_{\mathrm{prev}}$ within 1 % + 1 cm. |

KITTI's "occ" ground truth corresponds to `kHit | kHasHistory | kInFrame`
(7), and its "noc" ground truth to all four flags (15). A point that a
strongly distorted lens could image only beyond its fold, or that a fisheye
would image outside its image circle, was outside the field of view at the
previous capture: its pixel lacks `kInFrame`, so the KITTI writer marks it
invalid. A pixel that sees
nothing reports the flow of a point at infinity, which only the camera's
rotation moves, with `kHit` clear. Without a previous capture the flow is zero.

The camera keeps the history it needs: its own pose, the poses of the bodies
in the world (by stable object id and body index) and the depth image of its
previous capture. The history starts again at the first capture, after
`resetHistory()` or `setProperties()`, and when the world time moves before
the previous capture. A body moved with a setter between two captures, for
example by an environment reset, appears to have moved: call
`resetHistory()` after a reset. Deformable objects have no rigid history, so
their pixels lack `kHasHistory`; granular particles are not ray targets, so
ray-cast cameras and LiDARs see through them. With a [latency](#capture-latency),
each capture's flow is relative to the previous *acquired* capture, delivered
or not.

```cpp
auto* flow = robot->getSensorSet("head")->getSensor<raisim::OpticalFlowCamera>("flow");
flow->setMeasurementSource(raisim::Sensor::MeasurementSource::RAISIM);
world.integrate();
const auto& uv = flow->getFlowArray();   // uv[(row * width + col) * 2 + {0, 1}], pixels
const auto& mask = flow->getMaskArray(); // flags per pixel
```

With the `RAISIM` source, `update(world)` ray-casts the collision geometry of
the world, as the depth camera does. With `MANUAL` (the default) a renderer
writes both images (`getCaptureFlowArray()`, `getCaptureMaskArray()`) and
commits them; rayrai computes them with the same lens functions and flags
([normal and optical-flow images in rayrai](./rayrai/Sensors.md#normal-and-optical-flow-images)).
The TCP viewer does not render optical-flow cameras; `RaisimServer` leaves them
out of the frames it sends and warns once for each `MANUAL` one.

## Thermal camera

`raisim::ThermalCamera` (`raisim/sensors/ThermalSensor.hpp`, sensor type
`thermal`) reports the apparent temperature, in kelvin, of the surface each
pixel sees, as a long-wave infrared camera (an uncooled microbolometer)
measures it. Its image holds `width * height` floats, row-major from the
top-left pixel. The camera has the geometry of the other cameras: image size
and offset, clip planes, field of view, [lens](#camera-lens-models) and
[latency](#capture-latency). It has a global shutter.

Start with [Rayrai Example: Thermal Camera](./examples/rayrai/rayrai_thermal_camera.md).

### Surface temperatures and emissivity

Every body has one uniform surface temperature $T$ and emissivity
$\varepsilon$, the fraction of a black body's radiance it emits:

| Call | Sets |
| --- | --- |
| `Object::setTemperature(T)`, `Object::setEmissivity(e)` | every body of the object |
| `ArticulatedSystem::setBodyTemperature(body, T)`, `setBodyEmissivity(body, e)` | one body of an articulated system; `NaN` gives it the object's value again |
| `World::setThermalEnvironment({ambient, sky})` | the air and sky temperatures |

A body without a temperature is at the ambient temperature $T_a$ (default
293.15 K). The default emissivity, 0.95, suits paint, plastics, skin and
vegetation; bare aluminium is about 0.1 and polished metal about 0.05.

A surface emits $\varepsilon$ of a black body's radiance and reflects the rest,
which comes from its surroundings at the ambient temperature. The total radiance
of a black body grows with $T^4$ (Stefan–Boltzmann), so the camera reads the
temperature of the black body that is as bright as the surface:

$$
T_{\mathrm{app}} = \left(\varepsilon\, T^4 + (1-\varepsilon)\, T_a^4\right)^{1/4}.
$$

A shiny part therefore looks almost as warm as the room whatever its own
temperature, as it does to a real thermal camera. A pixel that sees nothing
within the clip planes reads the sky temperature (default 253.15 K; a clear
sky is far colder than the air). The air between the surface and the camera
absorbs nothing, which holds over tens of meters of dry air. Before its first
capture, and after every `setProperties()`, the image reads the default sky
temperature, 253.15 K, whatever the World's thermal environment.

### Noise, quantization and range

The camera adds white noise of standard deviation $\sigma$ (`noiseStd`, the
noise-equivalent temperature difference, 0.03 to 0.1 K for uncooled cameras) to
every pixel of every capture, rounds to the `resolution` $q$ and clamps to
`[minTemperature, maxTemperature]`:

$$
T_{\mathrm{meas}} = \mathrm{clamp}\!\left(q\, \mathrm{round}\!\left(\frac{T_{\mathrm{app}} + n}{q}\right),\,
T_{\min},\, T_{\max}\right), \qquad n \sim \mathcal{N}(0, \sigma^2).
$$

The noise stream derives from `seed`, the sensor identity and the
[World sensor noise seed](#sensor-noise), like the other sensors.

### Measuring

With the `RAISIM` source, `update(world)` casts one ray per pixel against the
collision geometry of the world (ignoring the body the camera is mounted on).
With `MANUAL` (the default), rayrai renders it: `RayraiWindow::renderThermal()`
draws the segmentation of the visual meshes and looks up the temperature of
each pixel's body, so both sources give the same temperatures wherever they see
the same body (see [Thermal and event cameras in rayrai](./rayrai/Sensors.md#thermal-and-event-cameras)).
The TCP viewer does not render thermal cameras.

```xml
<sensor name="ir" type="thermal" update_rate="30" noise_std="0.05" resolution="0.01"
        min_temperature="233" max_temperature="423">
  <origin xyz="0.3 0 0.1"/>
  <camera horizontal_fov="0.9">
    <image width="320" height="256"/>
    <clip near="0.1" far="100"/>
  </camera>
</sensor>
```

```cpp
world.setThermalEnvironment({293.15, 240.0});        // ambient air and sky [K]
robot->setTemperature(305.0);                         // the whole robot ...
robot->setBodyTemperature("LF_HIP", 335.0);           // ... but a hot hip motor
auto* ir = robot->getSensorSet("base")->getSensor<raisim::ThermalCamera>("ir");
ir->setMeasurementSource(raisim::Sensor::MeasurementSource::RAISIM);
world.integrate();                                    // updates at the camera's rate
const std::vector<float>& kelvin = ir->getTemperatureImage();  // kelvin[row * width + col]
std::vector<unsigned char> rgba;
raisim::ThermalCamera::colorize(kelvin, rgba, 270.0, 345.0);   // iron palette for display
```

A body's temperature is a state you set; nothing heats or cools it. Raise a
motor's temperature with its load in your own model if you need it to change.

## Event camera

`raisim::EventCamera` (`raisim/sensors/EventSensor.hpp`, sensor type `event`)
is a dynamic vision sensor: instead of images it reports **events**, each a
pixel whose log brightness has changed by a contrast threshold since its last
event, with the time of the change and its polarity. An event is
`{time, x, y, polarity}`: world time in seconds, the column and row (row 0 at
the top) and `+1` for brighter (ON) or `-1` for darker (OFF).

Start with [Rayrai Example: Event Camera](./examples/rayrai/rayrai_event_camera.md).

### Events from brightness frames

The camera turns a sequence of brightness frames into events
(`addFrame(luminance, count, time)`; rayrai renders the frames). A pixel's
log brightness is

$$
L = \ln(Y + \epsilon),
$$

where $Y$ is its linear luminance and $\epsilon$ is `logEpsilon` (default
$10^{-3}$), which keeps black pixels finite. Each pixel keeps a reference
$L_{\mathrm{ref}}$, its log brightness at its last event. It fires ON events
while $L - L_{\mathrm{ref}} \ge C_+$ and OFF events while
$L_{\mathrm{ref}} - L \ge C_-$, and each event moves the reference by the
threshold, so a change of $\Delta L$ fires $\lfloor \Delta L / C \rfloor$ events.
Between two frames at $t_0$ and $t_1$ the log brightness of a pixel is taken to
change linearly, and every event is timed where its level is crossed:

$$
t_k = t_0 + \frac{L_{\mathrm{ref}} + k\,C - L_0}{L_1 - L_0}\,(t_1 - t_0), \qquad k = 1, 2, \ldots
$$

with $C = C_+$ for ON events and $C = -C_-$ for OFF events. Real sensors respond
to logarithmic contrast, so a dim edge fires as many events as a bright one.

A pixel's first frame sets its reference without events; so does a frame at
or before the previous one, and `resetHistory()` starts over. `getEvents()`
holds the events of the last frame, sorted by time (then row, column and
polarity). `resetNoise()` redraws pixel thresholds and restarts the noise
stream while keeping the previous frame. Use `resetHistory()` as well to
start a fresh episode. `setProperties()` resets both.

**Frame rate.** Interpolation is linear, so render frames often enough that a
pixel's brightness changes smoothly between them. An edge moving at $v$ pixels
per second crosses $v / f$ pixels per frame at frame rate $f$; keep that below
a few pixels (500 Hz to 2 kHz for moving robots), or events of fast edges arrive
in bursts timed at the wrong instants.

### Sensor imperfections

| Property | Effect |
| --- | --- |
| `positiveThreshold`, `negativeThreshold` | $C_+$, $C_-$ (default 0.2, about 22% brightness change; at least 0.01) |
| `thresholdStd` | pixel-to-pixel mismatch: each pixel draws its thresholds once, $C_\pm + \sigma_C\,\mathcal{N}(0,1)$, at least 0.01 |
| `refractoryPeriod` | a crossing within this time after the pixel's previous event is dropped and the reference moves past it |
| `backgroundActivityRate` | noise events per pixel per second, at random pixels, times and polarities. The count follows a Poisson distribution with a normal approximation for means of 50 or more. These events leave the reference and refractory clock unchanged. The total per frame is capped at `kMaxNoiseEventsPerPixel` (64) times the pixel count. Individual pixels can receive more. |
| `seed` | the stream of the thresholds and noise; see [Sensor noise](#sensor-noise) |

In URDF, an event camera is a `<sensor>` of type `event` (or its alias `dvs`)
with a `<camera>` element, as for the other cameras. Its properties are
attributes of the `<sensor>` element in snake case:

```xml
<sensor name="dvs" type="event" update_rate="1000" positive_threshold="0.2"
        negative_threshold="0.2" threshold_std="0.03" refractory_period="0.0005"
        background_activity_rate="0.1" log_epsilon="0.001" seed="7">
  <origin xyz="0.3 0 0.1"/>
  <camera horizontal_fov="1.2">
    <image width="346" height="260"/>
    <clip near="0.05" far="50"/>
  </camera>
</sensor>
```

The measurement source is always `MANUAL`: the events need rendered
brightness. The TCP viewer does not render event cameras.

```cpp
raisin::Camera camera(*dvs);  // a rayrai render camera with the event camera's projection
for (int frame = 0; frame < 10; ++frame) {
  world.integrate();
  viewer.renderEvents(*dvs, camera);  // renders brightness, adds a frame at the world time
  for (const auto& e : dvs->getEvents())
    use(e.time, e.x, e.y, e.polarity);
}
```

`EventCamera::drawEvents(events, width, height, rgba)` draws events on white,
ON events blue and OFF events red.

## Bounding boxes

`raisim::computeBoundingBoxes2D()` (`raisim/sensors/BoundingBoxes.hpp`) finds
the 2D box of every instance in the images of an `INSTANCE` or `PANOPTIC`
[segmentation camera](#segmentation-camera), in one pass over the image. An
instance is one body of one object, so a robot gives one box per link:

```cpp
std::vector<raisim::BoundingBox2D> boxes;
raisim::computeBoundingBoxes2D(*segmentation, boxes);  // sorted by object, then body
for (const auto& box : boxes) {
  // box.objectId, box.bodyId, box.label (-1 for an INSTANCE camera)
  // columns [box.xMin, box.xMax) and rows [box.yMin, box.yMax) hold box.visiblePixels pixels
}
```

The box is **tight**: it encloses the visible pixels of the instance.
`xMin` and `yMin` are the first column and row that show the instance,
`xMax` and `yMax` one past the last, so the box spans
`xMax - xMin` by `yMax - yMin` pixels. Background pixels and visuals that are
not world objects (negative object ids) belong to no box. An overload takes raw
object, body and label images. A `SEMANTIC` camera has no instance images and
is a fatal error.

The other fields of `BoundingBox2D` describe the full extent of the instance
including its hidden parts: the loose box (`looseXMin` ... `looseYMax`, in
continuous pixel coordinates), `truncation` (the fraction of that extent
outside the image, as in KITTI) and `occlusionRatio` (the fraction of the
instance's pixels hidden by other objects). They need the instance's geometry,
which a segmentation image does not have, so `computeBoundingBoxes2D()` leaves
them `NaN` and -1. rayrai, which knows the geometry, fills the loose box and the
truncation and adds 3D boxes
([bounding boxes in rayrai](./rayrai/Sensors.md#bounding-boxes)); it leaves
`occlusionRatio` at -1.

## Ground-truth files

`raisim/sensors/GroundTruthIo.hpp` writes and reads the files that optical-flow,
normal-estimation and detection tools expect. Writers throw
`std::runtime_error` when a file cannot be written, and readers when a file is
missing or malformed.

| Function | Format |
| --- | --- |
| `writeMiddleburyFlow()`, `readMiddleburyFlow()` | Middlebury `.flo`: the tag 202021.25, the width and the height as 32-bit little-endian values, then the $(\Delta u, \Delta v)$ float pairs row by row from the top. |
| `writeKittiFlowPng()`, `readKittiFlowPng()` | KITTI flow PNG: 16-bit RGB with R = $64\,\Delta u + 2^{15}$, G = $64\,\Delta v + 2^{15}$ (clamped to 16 bits) and B = 1 where the flow is valid, 0 elsewhere. A pixel is valid when its mask has all of `requiredBits` (default 7, KITTI's "occ"; pass 15 for "noc"). |
| `writeNormalPng()`, `readNormalPng()` | 16-bit RGB PNG with $\mathrm{round}((n + 1)/2 \cdot 65535)$ per axis, as Kubric writes normals. The frame is the camera's `frame`; background pixels, $(0, 0, 0)$, become mid grey. |
| `cocoDetectionJson()`, `writeCocoDetectionJson()`, `readCocoDetectionJson()` | COCO detection JSON with `images`, `annotations` and `categories`. |
| `encodeCocoRle()`, `decodeCocoRle()` | Uncompressed COCO run-length encoding of a mask. |

The `.flo` and KITTI writers store the camera's backward flow as it is; files
from those datasets hold forward flow (see
[optical-flow camera](#optical-flow-camera)).

The readers check a file before they allocate its images: a `.flo` file must be
exactly $12 + 8\,w\,h$ bytes, a PNG must decode to at most 1 GiB and end with
its `IEND` chunk, and COCO `id` and `image_id` values must be exact 64-bit
integers. Otherwise they throw `std::runtime_error`. The writers throw when the
data cannot be written, including when it fails only while the file is
flushed or closed (a full disk).

`makeCocoImage(segmentation, id, fileName)` turns a segmentation camera's
images into one COCO image with one annotation per instance:

- `bbox` is `[xMin, yMin, xMax - xMin, yMax - yMin]`. COCO measures boxes in
  pixel-edge coordinates, where pixel `i` covers $[i, i + 1)$, so this is the
  tight box exactly (in the OpenCV pixel-centre convention the box spans
  $[x_{\min} - 0.5, x_{\max} - 0.5]$);
- `area` is the number of visible pixels, not the box area;
- `category_id` is the semantic label, `iscrowd` is 0, and the extra fields
  `raisim_object_id` and `raisim_body_id` name the instance;
- `segmentation` is the instance's mask as uncompressed RLE
  (`{"counts": [...], "size": [height, width]}`, runs down the columns).

Annotation ids count from 1 over all images. Without a category list, label `n`
becomes the category `label_<n>`; pass the world's class names to name them:

```cpp
std::vector<raisim::CocoCategory> categories;
const auto& names = world.getSegmentationClassNames();
for (size_t label = 1; label < names.size(); ++label)
  if (!names[label].empty()) categories.push_back({int32_t(label), names[label]});

std::vector<raisim::CocoImage> images = {raisim::makeCocoImage(*segmentation, 1, "000001.png")};
raisim::writeCocoDetectionJson("instances.json", images, categories);
raisim::writeKittiFlowPng("000001_flow.png", width, height, flow->getFlowArray(),
                          flow->getMaskArray());
raisim::writeNormalPng("000001_normal.png", width, height, normals->getNormalArray());
```

## Spinning LiDAR

`raisim::SpinningLidar` uses RaiSim ray casting and returns hit points in the
sensor frame. The world helper `rayTestLidar` performs one frustum-style
broadphase for the scan, then raycasts only the candidate bodies.

Typical robot-attached LiDAR update:

```cpp
auto* lidar = anymal->getSensorSet("lidar_link")
                ->getSensor<raisim::SpinningLidar>("lidar");
lidar->setMeasurementSource(raisim::Sensor::MeasurementSource::RAISIM);  // the default

world.integrate();     // refreshes the scan at the sensor's update rate
lidar->update(world);  // optional: scan now

const auto& scanS = lidar->getScan(); // points in sensor frame
lidar->updatePose();
const auto& p_WS = lidar->getPosition();
const auto& R_WS = lidar->getOrientation();

std::vector<raisim::Vec<3>> scanW;
scanW.reserve(scanS.size());
for (const auto& p_S : scanS) {
  scanW.push_back(p_WS + R_WS * p_S);
}
```

For custom scanning patterns, use `World::rayTestLidar` directly. Yaw and
pitch are each specified as `start angle, signed increment, count`. See
[Ray Test](./RayTest.md) for the exact signature, sampling order, compact-output behavior,
and performance considerations.

`update()` first advances the spinning head with `advanceSweep(worldTime)`,
which returns the yaw columns swept since the last update (`first`, `count`
and `direction`; a sweep longer than one turn covers its last turn, each
column once, and a column on the boundary of two sweeps belongs to the
earlier one) and sets the current yaw and timestamps, and then casts those
columns. The first update after the
sensor is created or loaded, or after `World::setWorldTime()` moved the time back
before the last update, sweeps the time since world time 0, at most one update
interval (`1 / update_rate`). The rays ignore the collision bodies of the body
the LiDAR is mounted on (a link fixed to its parent is part of the parent's body),
so a LiDAR inside its link's housing sees past it. Another ray tracer can
call `advanceSweep()` itself, cast the columns against
`World::getRayCastBodies()` (the collision bodies the ray tests see, with
their world poses), store the points in `getCaptureScan()`, call
`applyNoise()` and commit them with `commitCapture(worldTime)`; a scan stored
with `setScan()` instead bypasses the noise and the
[latency](#capture-latency). rayrai's GPU LiDAR does exactly this and returns
the same points as `update()`.

### LiDAR returns from materials

With the default return model (`returnModel = IDEAL`), every ray that hits a
surface within range returns a point. With `returnModel = REFLECTANCE`, the
LiDAR detects surfaces the way a time-of-flight sensor does, by the light that
comes back:

- rays pass through glass (transparent [sensor materials](#sensor-materials))
  and return the surface behind it, and mirrors return nothing, unless the
  beam meets them within the glint angle of their normal;
- a surface at range $r$ with effective reflectance $\rho_{\mathrm{eff}}$,
  hit at the angle $\theta$ from its normal, returns the strength
  $S = \rho_{\mathrm{eff}} \cos\theta / r^2$, and is detected with the
  probability $P(S)$ of the [active stereo cameras](#active-stereo-depth-cameras):
  a target of reflectance `minReflectance` at `minReflectanceRange` is detected
  with probability 0.9, and with a hard threshold (`detectionSoftness = 0`) the
  largest range at which a surface is seen is
  $r_{\max} = r_{\min} \sqrt{\rho_{\mathrm{eff}} \cos\theta / \rho_{\min}}$.

Data sheets state the detection range in this form; for an Ouster OS1, 90 m for
a 10 % Lambertian target (`minReflectance = 0.1`, `minReflectanceRange = 90`).
Undetected points are left out of the scan, as rays without a hit are. Each kept
point also gets a calibrated reflectivity byte, `getReflectivity()`, parallel to
`getScan()`, in the convention of Velodyne and Ouster sensors: 1 to 100 is
$\rho_{\mathrm{eff}}$ in percent, and 101 to 255 encodes retroreflectors,
$100 + 155 \log_2 \rho_{\mathrm{eff}} / \log_2 864$, saturating at 864 times a
white Lambertian target. `getReflectivity()` is empty with the `IDEAL` model
and after `setScan()`. The range and angle [noise](#sensor-noise-models) applies
to the kept points afterwards.

```xml
<sensor name="lidar" type="spinning_lidar" update_rate="10">
  <!-- yaw, pitch, range, spin and model elements as usual -->
  <return_model type="reflectance" min_reflectance="0.1" min_reflectance_range="90"
                detection_softness="0.2" glint_angle="0.003"/>
</sensor>
```

In C++, set `returnModel` and the `detection` fields of
`SpinningLidarProperties` and apply them with `setProperties()`. A ray tracer of
its own casts the swept rays through passing surfaces
(`SensorMaterialProperties::passesThrough()`), stores the hits in
`getCaptureScan()` and calls `applyReturnModel()` with one
`SensorSurfaceSample` (the absolute cosine of the incidence angle and the
surface's sensor material) per point before `applyNoise()`; the overload of
`World::rayTestLidar()` with a glint angle returns these samples next to the
points. The CPU `update()` and rayrai's GPU LiDAR share this return stage, so
the same hits give the same returns. Each point draws one number from the
LiDAR's random stream, in scan order. World XML stores the model as
`return_model` (0: ideal, 1: reflectance) with the attributes above.

## Sensor materials

Active sensors light the scene themselves, in the near infrared, and see it in a
way the colour of a surface does not describe: black plastic can reflect more
infrared light than its colour suggests, and glass that a camera shows clearly
is invisible to them.
`raisim::SensorMaterialProperties` (`raisim/sensors/SensorModels.hpp`) describes
how [active stereo cameras](#active-stereo-depth-cameras) and
[LiDARs with material returns](#lidar-returns-from-materials) see a surface:

| Field | Default | Meaning |
| --- | --- | --- |
| `nirReflectance` | 0.5 | Diffuse (Lambertian) reflectance at the sensors' wavelength (850 to 905 nm), 0 to 1. |
| `retroreflectivity` | 0 | Retroreflection in multiples of a white Lambertian target (road signs, reflective tape), returned toward the sensor at any incidence. |
| `transmission` | 0 | Fraction of the light transmitted (glass, clear plastic), 0 to 1. |
| `specularity` | 0 | Fraction of the light reflected like a mirror (polished metal), 0 to 1. |

They are assigned to **physics material names**, the names that collision
bodies carry for contact properties (the `material` argument of
`World::addBox()` and the other add functions, or a URDF `<material name>`):

```cpp
world.setSensorMaterial("glass", {0.5, 0.0, 0.9, 0.0});   // seen through
world.setSensorMaterial("mirror", {0.5, 0.0, 0.0, 0.95}); // no return
world.setSensorMaterial("rubber", {0.03, 0.0, 0.0, 0.0}); // dark: holes at range
world.setSensorMaterial("sign", {0.8, 300.0, 0.0, 0.0});  // retroreflector
auto* pane = world.addBox(0.01, 1.0, 1.0, 1.0, "glass");
```

A ray meets a surface at the angle $\theta$ from its normal. With the sensor's
glint angle $\theta_g$ (`glintAngle`, 0.035 rad by default):

- a surface with `transmission` of 0.5 or more, $\theta > \theta_g$ and
  `retroreflectivity` 0 lets the ray pass; the sensor sees what is behind it,
  and no point appears on the glass;
- otherwise, a surface with `specularity` of 0.5 or more, $\theta > \theta_g$
  and `retroreflectivity` 0 reflects the light away and returns nothing;
- otherwise the surface returns light with the effective reflectance

$$
\rho_{\mathrm{eff}} = \rho_{\mathrm{nir}} (1 - s)(1 - t) + \rho_{\mathrm{retro}}
  + \begin{cases} \max(s,\ 0.04\,t) & \theta \le \theta_g, \\
                  0 & \theta > \theta_g, \end{cases}
$$

where $s$ is `specularity`, $t$ `transmission`, and 0.04 the Fresnel
reflectance of glass at normal incidence. The sensor receives the strength
$\rho_{\mathrm{eff}} \cos\theta$ divided by the square of the surface's depth
(active stereo cameras) or range (LiDARs). Seen head-on, glass and mirrors return a
bright glint, like the saturated spots of real sensors. A retroreflector sends
its light back toward the emitter whatever the incidence, so it returns far
more than a white wall at any angle; only its shrinking projected area,
$\cos\theta$, weakens the return at grazing incidence. The camera's projector
and the LiDAR's emitter sit next to their receivers, so they see that light.

Typical diffuse reflectances in the near infrared, from Hesai's reflectivity
table: black cloth 0.02–0.03, black plastic 0.15, wood 0.2, newspaper 0.55,
white cardboard 0.9. Materials without sensor properties use the defaults.
`getSensorMaterial(name)` returns them, `removeSensorMaterial(name)` forgets
them, and `getSensorMaterials()` lists them. Invalid values (outside the ranges
above, or not finite) are a fatal error. World XML files and checkpoints keep
them; in a world XML file they are `sensor_material` children of `material`:

```xml
<material>
  <sensor_material name="glass" nir_reflectance="0.5" transmission="0.9"/>
  <sensor_material name="sign" nir_reflectance="0.8" retroreflectivity="300"/>
</material>
```

rayrai draws visual meshes and gives each the sensor material of the first
collision body of its object and body (`World::getSensorMaterialOfBody()`);
visuals that are not world objects use the defaults, and a Gaussian splat scene
has a sensor material of its own
([Gaussian splat scenes](./rayrai/GaussianSplats.md#what-cameras-see)).
`World::getBodySensorMaterials()` lists the sensor material of every collision
body in one pass, in collision-body order, so the first entry of a body is what
`getSensorMaterialOfBody()` returns for it; renderers copy the materials this
way with each frame they draw.
`World::getSensorMaterialOfHit()` returns the sensor material of a
`rayTest()` hit, and `World::rayTestSensor()` casts a single ray as an active
sensor sees the world, through glass and stopping without a return at mirrors.

<a id="sensor-noise-models"></a>

## Sensor noise

Robot-mounted RGB, depth, and spinning LiDAR sensors support optional measurement
noise. Defaults preserve the clean measurements. Each sensor owns a random stream;
`resetNoise()` restarts it. Seed zero derives a deterministic stream from the
sensor's full name and its owning object's stable World id, decorrelating sensors
on one or several robots. An unnamed detached sensor has no identity to mix.
Nonzero `seed` values select explicit streams, so matching explicit seeds and
models replay the same draws, independently of sensor names.

`World::setSensorNoiseSeed(uint64_t)` mixes an environment seed into all attached
sensor streams. Call it before adding robots, or between complete physics steps
to restart existing random streams. Measurements, IMU bias and filters, the
acquisition clock and delayed samples are preserved. Use `imu->reset()` when
restarting the complete IMU model is intended. The default World seed is zero;
cloned Worlds with the same seeds and object creation order deliberately replay. In parallel environments,
set a distinct World seed from the environment index. All 64 seed bits participate;
this does not alter individual sensor property seeds. World XML and checkpoints
save the environment seed, and checkpoint restoration resumes the saved streams.
Resetting properties also resets the stream; for depth, call
`updateRayDirections()` after editing properties. Repeatability is for the same
build and sequence of captures; floating-point math can differ between platforms.

**Measurement models**

| Sensor | Properties | Meaning |
| --- | --- | --- |
| RGB | `noiseType`, `mean`, `std` | Independent Gaussian or uniform read noise per color channel, in normalized intensity units: 0 is black, 1 is full scale. Alpha is preserved. |
| RGB | `shotNoise`, `rowNoiseStd` | Independent signal-dependent Gaussian noise with variance `shotNoise * intensity`, plus a Gaussian offset shared across each row and its three color channels. |
| Depth | `noiseType`, `mean`, `std`, `stdDepthSquared` | Bias in meters and Gaussian/uniform noise with standard deviation `std + stdDepthSquared * z * z`, where `z` is clean optical depth in meters. |
| Depth | `resolution`, `dropoutProbability` | Quantization step in meters and independent per-valid-pixel dropout probability. Dropped or out-of-range measurements become NaN. |
| LiDAR | `rangeBias`, `rangeNoiseStd`, `angularNoiseStd` | Range bias and Gaussian range noise in meters; independent Gaussian yaw and pitch errors in radians, applied to the returned sensor-frame hits. |
| LiDAR | `resolution`, `dropoutProbability` | Range quantization in meters and independent per-hit dropout. Dropped and out-of-range hits are omitted, preserving the order of surviving hits. |

The legacy `World::captureDepthCamera` has a separate, reseeded-per-capture
noise API and uses a uniform half-range; see [Optional deterministic depth noise](#optional-deterministic-depth-noise).
For attached sensors, Gaussian and uniform `std` both mean standard deviation: the uniform interval
has half-width `sqrt(3) * std`. `NO_NOISE` ignores the additive `mean`/`std`
parameters; RGB shot/row effects and depth quantization/dropout remain independently
configurable. RGB is rounded and clamped to byte values after all noise is added.
Depth and LiDAR are quantized after noise, then checked against their configured
range. Noisy depths outside the finite float32 storage range become NaN before
conversion. Non-finite and missing returns never turn into valid hits. Noise does
not change the acquisition timestamp, pose, scan sweep, or alpha channel.

RGB `shotNoise` is a high photon-count Gaussian approximation in the **rendered
intensity space**, rather than a calibrated photon/electron simulation. It does
not model low-light Poisson statistics or an image signal processor. LiDAR angle
noise perturbs a hit's reported direction; it does not widen the beam or cast a
second ray. These noise models do not depend on the scene: they add no multipath
or motion blur. Effects that do are separate models: the
[rolling shutter](#rolling-shutter), the [capture latency](#capture-latency),
[active stereo depth](#active-stereo-depth-cameras) with stereo shadows and
material holes, and [material-dependent LiDAR returns](#lidar-returns-from-materials).
The shutter, active stereo and LiDAR returns shape a capture before these noise
models, and the latency delays the noisy capture.

Noise is reproducible on the same platform and build when the scene, capture
order, properties and seed match. Floating-point Gaussian transforms may differ
between platforms. LiDAR draws are assigned in retained-hit order: a missing or
extra hit shifts the draws of subsequent hits, so CPU/GPU scans with different
hit sets need not share per-ray errors.

Shipped RealSense sensor definitions explicitly disable camera noise to preserve
clean robot captures. Set `type="gaussian"` or `type="uniform"` with a nonzero
`stddev` to enable it. Third-party files with existing nonzero noise settings
now activate those settings; use `type="none"` to retain clean captures.
Unknown camera noise types raise `std::invalid_argument`.

Disabled depth models preserve raw input bytes, including the renderer's missing
return encoding. Active models normalize non-positive and out-of-clip inputs to
NaN. Depth `resolution` is a quantization step in meters, independent of image
`width` and `height`.

Configure a depth camera in C++:

```cpp
auto& p = depth->getProperties();
p.noiseType = decltype(p.noiseType)::GAUSSIAN;
p.std = 0.002;                 // 2 mm at zero distance
p.stdDepthSquared = 0.001;     // sigma is 18 mm at 4 m
p.resolution = 0.001;          // 1 mm depth steps
p.dropoutProbability = 0.01;
p.seed = 101;
depth->updateRayDirections();
```

For RGB, copy the immutable properties and pass them to `setProperties()`:

```cpp
auto p = rgb->getProperties();
p.noiseType = decltype(p.noiseType)::GAUSSIAN;
p.std = 0.01;                 // about 2.55 byte levels
p.shotNoise = 0.0001;
p.rowNoiseStd = 0.002;
p.seed = 43;
rgb->setProperties(p);
```

In URDF sensor XML, camera noise settings belong on an optional
`<camera><noise>` element; LiDAR takes an optional `<noise>` child of
`<sensor>`. Omitted attributes retain their clean defaults, so effect-only
settings such as `<noise shot_noise="0.001"/>` or
`<noise dropout_probability="0.01"/>` need no dummy read-noise fields.
Read noise defaults to `NO_NOISE`; set `type="gaussian"` or `type="uniform"`
when configuring additive read noise. Unknown noise types are rejected.

```xml
<!-- Inside a depth sensor's <camera>: -->
<noise type="gaussian" mean="0" stddev="0.002"
       std_depth_squared="0.001" resolution="0.001"
       dropout_probability="0.01" seed="101"/>
<!-- Inside an RGB sensor's <camera>: -->
<noise type="gaussian" mean="0" stddev="0.01"
       shot_noise="0.0001" row_noise_std="0.002" seed="43"/>
<!-- Inside a spinning_lidar sensor: -->
<noise range_bias="0.002" range_noise_std="0.01"
       angular_noise_std="0.001" resolution="0.001"
       dropout_probability="0.01" seed="987"/>
```

Noise is assigned to physical pixels in top-left image order. For a raw
bottom-left buffer, call `applyNoise(data, size, false)`; Rayrai passes its
`flipVertical` choice automatically. Resetting the stream before captures in
opposite layouts produces the same seeded measurements with reversed row storage.
Depth point-cloud conversion expects top-left rows; fisheye rays with a nonpositive
forward component have no valid positive optical depth and produce NaN points.

CPU depth/LiDAR `update()` and Rayrai's sensor-aware `getRawImage()` / GPU
LiDAR capture apply noise automatically, including custom output buffers. CPU
`DepthCamera::get3DPoints()` follows the noisy depth image, including its NaNs.
For Rayrai, use `depthToPointCloud()` to reconstruct measured points; readback
does not populate `get3DPoints()`. The point conversion handles pinhole and
fisheye optical depth.

Manual setters such as `setImageBuffer()`, `setDepthArray()`, and `setScan()`
keep hardware/playback data unchanged. Call `applyNoise()` explicitly after a
manual setter to synthesize one measurement. Do not call it again after an
automatic capture. `applyNoise()` acts on the capture buffers, which are the
delivered buffers only without a [latency](#capture-latency); with one, write the
capture buffers, apply the noise and commit them instead. Raw `Camera` readbacks without a RaiSim sensor remain clean.
Asynchronous raw readbacks can be processed explicitly with the sensor's
`applyNoise(pointer, size)` overload when the returned frame is consumed.

For TCP cameras, the visualizer sends clean pixels and RaiSim applies the model
when it commits the received image; an active stereo camera's reply also carries
its return strengths, so the stereo stage runs on the server as well. The
visualizer's preview remains clean while the sensor buffer contains the noisy
measurement.
There are no per-pixel allocations; all-disabled models return before processing
pixels. Rendering resolution, materials, lighting, and shadow quality are unchanged.

See [the sensor noise example](./examples/rayrai/rayrai_sensor_noise.md) for
reproducible RGB/depth comparison images and the exact capture calls.

<a id="imu-sensor-model"></a>

## IMU

`raisim::InertialMeasurementUnit` produces accelerometer and gyroscope
measurements for a frame attached to an articulated system. The default is an
ideal sensor; bias, noise, bandwidth, quantization, saturation and delivery
latency (0 to 60 seconds) are configurable. Sensor measurements do not require enabling inverse
dynamics on the robot.

Start with the runnable [Example: IMU Sensor Model](./examples/server/imu_sensor_model.md) example. It
compares an ideal sensor and a modeled sensor at the same mounting point and
writes CSV without a viewer. [Server Example: Sensor Suite](./examples/server/sensor_suite.md) demonstrates
using an IMU alongside rendered cameras and LiDAR.

### Reading measurements

With `MeasurementSource::RAISIM` (the default), read the IMU after
`world.integrate()`. Getters hold the latest delivered sample between updates;
a changed measurement value is not a reliable way to detect a new sample.

```cpp
auto* imu = robot->getSensorSet("base")
                ->getSensor<raisim::InertialMeasurementUnit>("imu");
double lastAcquisition = -1.0;

// Inside the simulation loop:
world.integrate();
const double acquired = imu->getUpdateTimeStamp();
if (acquired >= 0.0 && acquired != lastAcquisition) {
  lastAcquisition = acquired;
  const Eigen::Vector3d acc = imu->getLinearAcceleration(); // IMU frame, m/s^2
  const Eigen::Vector3d gyro = imu->getAngularVelocity();   // IMU frame, rad/s
  const double delivered = imu->getDeliveryTimeStamp();   // simulation seconds
  // Consume acc/gyro with their acquisition timestamp, not the current world time.
}
```

With `MANUAL`, RaiSim leaves the measurements unchanged. User code can write
hardware data with `setLinearAcceleration()`, `setAngularVelocity()` and
`setOrientation()`, and manage its timestamps through `setUpdateTimeStamp()`.

### How the ideal reading is computed

The IMU uses the completed physics step's pose and angular velocity. Generalized
acceleration is obtained from the solver's velocity change over a physics step
of duration $h$:

$$
\dot v \simeq \frac{v_{\mathrm{after}}-v_{\mathrm{before}}}{h}.
$$

A forward acceleration pass through the joint tree adds joint motion, rotational
and Coriolis terms. For an IMU at world-frame offset $r$ from its body's
reference point, the resulting acceleration is

$$
a_{\mathrm{IMU}} = a_{\mathrm{body}}
  + \alpha\times r + \omega\times(\omega\times r).
$$

The last two terms account for tangential and centripetal acceleration. A sensor
away from a rotation axis therefore measures acceleration even when the body's
reference point is stationary.

Let $R_{WS}$ map sensor coordinates into world coordinates. The ideal
accelerometer reports **specific force**, and the gyro reports angular velocity,
both expressed in the IMU's own axes:

$$
f = R_{WS}^{T}(a_{\mathrm{IMU}}-g), \qquad
\omega_S = R_{WS}^{T}\omega_W.
$$

For an aligned, upright sensor with gravity $g=(0,0,-9.81)$:

**Ideal accelerometer checks**

| Motion | Expected reading |
| --- | --- |
| Stationary and supported | $(0,0,9.81)$ m/s² |
| Free fall without rotation | $(0,0,0)$ m/s² |
| Constant rotation about +Z, zero gravity, sensor 0.1 m along the body's +X axis, $\omega_Z=2$ rad/s | $(-0.4,0,0)$ m/s²; the gyro reads $(0,0,2)$ rad/s |

Rotating the sensor mount rotates these vectors into the sensor frame. The
accelerometer is not a gravity-removed linear-acceleration output.

`getOrientation()` and `getGroundTruthOrientation()` return the same
**ground-truth** sensor-to-world quaternion in `(w, x, y, z)` order. It belongs
to the delivered sample's acquisition time, including when delivery is delayed.
It is not an attitude estimate derived from noisy accelerometer and gyro data;
adding channel noise does not make this quaternion noisy. Validate an attitude
estimator using the raw accelerometer and gyro channels instead.

### Sampling and delivery

Acquisitions follow the step-counted grid of [Update timing](#update-timing):
when a deadline falls between physics steps, acquisition takes place at the
first completed step at or after it, and the next deadline keeps the grid's
phase rather than following the rounded acquisition time. There is at most one
acquisition per physics step, so a requested rate above the physics rate cannot
create additional motion data.

For a simulation starting at time zero with 1 ms physics, a 400 Hz IMU and 3 ms
latency, the first samples are:

**Simulation times in milliseconds**

| Acquisition | Delivery |
| --- | --- |
| 1 | 4 |
| 4 | 7 |
| 6 | 9 |
| 9 | 12 |
| 11 | 14 |

The acquisition intervals alternate between 2 ms and 3 ms. The mean rate remains
400 Hz. `getUpdateTimeStamp()` is the **acquisition** time of the most recently
delivered sample. `getDeliveryTimeStamp()` is when that sample became available.
Both are simulation times, not wall-clock times.

For latency $L$, a sample becomes available at the first physics step that
ends at least $L$ of physics time after its acquisition, counted in time steps
like the sampling grid. Delivery is checked every physics step, including steps
without a new acquisition. Latency is therefore rounded up to whole steps. Acceleration, gyro and ground-truth orientation
are queued together. Before the first delivery, timestamps are negative and the
quaternion is the identity; do not treat those initial buffers as measurements.

Queue storage grows with acquired samples, up to 65,536 pending measurements
(about 6.5 MiB per IMU). If this capacity is exhausted, or growth cannot allocate
memory, new samples are dropped until room becomes available. Existing queued
samples keep their acquisition times and delivery latency. A warning is emitted
on the first loss after `reset()`; `getDroppedMeasurementCount()` reports the
cumulative loss and is preserved by checkpoints. Reduce latency or update rate if
this count is nonzero. The physics timestep continues normally.

Sleeping and fixed bodies continue to produce samples, including specific force
from gravity and the configured stochastic errors. With filtering enabled, the
filter advances every physics step, even when no new output sample is due.

Python RGB, LiDAR and IMU `getProperties()` return independent copies. Edit the
copy and call `setProperties()` to validate and apply it; a rejected edit leaves
the sensor unchanged. Depth retains mutable properties and requires
`updateRayDirections()` after edits.

### Configuring the sensor model

Accelerometer and gyro settings are independent. Prefer const access when copying
properties, then apply the complete configuration with `setProperties()`:

```cpp
#include <utility> // std::as_const

auto properties = std::as_const(*imu).getProperties();
properties.seed = 43;
properties.accelerometer.bias = Eigen::Vector3d(0.01, -0.02, 0.03);
properties.accelerometer.noiseDensity = 0.002;
properties.accelerometer.biasRandomWalk = 0.0001;
properties.accelerometer.cutoffFrequency = 30.0;
properties.accelerometer.resolution = 0.001;
properties.gyroscope.bias = Eigen::Vector3d(0.001, -0.002, 0.003);
properties.gyroscope.noiseDensity = 0.0002;
properties.gyroscope.biasRandomWalk = 0.00001;
properties.gyroscope.cutoffFrequency = 50.0;
properties.gyroscope.resolution = 0.0001;
properties.maxAcc = 16.0 * 9.81; // 16 g, independently on each axis
properties.maxAngVel = 34.906585; // approximately 2000 degrees/s, in rad/s
properties.latency = 0.003;
imu->setProperties(properties);
imu->setUpdateRate(400.0);
```

These are illustrative settings, not a calibrated preset for a specific device.
In the table below, a "channel unit" is m/s² for the accelerometer and rad/s for
the gyro. All channel error settings default to zero (disabled).

**Model parameters**

| Property | Unit | Meaning |
| --- | --- | --- |
| `bias` | Channel units, three axes | Initial offset in sensor coordinates. |
| `noiseDensity` | Channel units / sqrt(Hz) | Continuous white-noise strength; not the per-sample standard deviation. |
| `biasRandomWalk` | Channel units / sqrt(s) | Strength of the Brownian bias increments. |
| `cutoffFrequency` | Hz | First-order low-pass cutoff; zero bypasses filtering. |
| `resolution` | Channel units | Quantization step; zero disables quantization. |
| `maxAcc`, `maxAngVel` | m/s², rad/s | Positive symmetric per-axis clipping ranges. Defaults are effectively unlimited. |
| `latency` | Seconds | Delay between acquisition and availability, from 0 to 60 seconds, shared by all reported channels. |
| `seed` | Unsigned 32-bit integer | Zero derives a stream from sensor identity; nonzero selects an explicit stream. The World environment seed is mixed into both. |

### Bias and unfiltered noise

For each axis, the initial bias is the configured `bias`. With bias random-walk
strength $\sigma_b$, a bias update over elapsed time $\Delta t$ is

$$
b_{k+1}=b_k+\sigma_b\sqrt{\Delta t}\,\xi_k,
\qquad \xi_k\sim\mathcal N(0,1).
$$

Bias is stepped at physics rate for filtered channels and at acquisition times
for unfiltered channels, using the corresponding elapsed time. Its uncertainty
grows with elapsed time; it is not independent additive noise at each sample.
`getAccelerometerBias()` and `getGyroscopeBias()` expose the current simulated
bias state for diagnostics. Those diagnostic states are not delayed to match a
previously acquired measurement.

When `cutoffFrequency` is zero, the ideal signal is sampled at acquisition and
the output before quantization/clipping is

$$
u_k=x_k+b_k+\frac{\sigma_n}{\sqrt{\Delta t_s}}\,\eta_k,
\qquad \eta_k\sim\mathcal N(0,1),
$$

where $\sigma_n$ is `noiseDensity` and $\Delta t_s$ is the actual
acquisition interval. This noise-variance convention assumes ideal noise
averaging/decimation, as in
[Kalibr's IMU noise model](https://github.com/ethz-asl/kalibr/wiki/IMU-Noise-Model).
It does not average the ideal motion signal over that interval. Enable a
suitable cutoff when signal bandwidth and filtering before downsampling matter.

For example, noise density 0.002 m/s²/sqrt(Hz) at a uniform 400 Hz acquisition
rate gives a sample standard deviation of 0.04 m/s² without the explicit filter.
With rounded acquisition intervals, the variance follows each actual interval.
Accelerometer and gyro axes use independent random draws, with separate channel
parameters.

### Low-pass filtering and filtered noise

For a positive cutoff $f_c$, define $\lambda=2\pi f_c$ and
$a=\exp(-\lambda h)$, where $h$ is the physics step. The signal and
bias are filtered together:

$$
s_{k+1}=a\,s_k+(1-a)(x_{k+1}+b_{k+1}).
$$

This is the exact first-order response for a held input over the step. The signal
filter initializes from the first input to avoid an artificial startup transient.
White noise passing through the same bandwidth is advanced separately:

$$
z_{k+1}=a\,z_k+
  \sigma_n\sqrt{\frac{\lambda}{2}(1-a^2)}\,\eta_k.
$$

The filtered reading is $u=s+z$. This is the exact discrete
Ornstein–Uhlenbeck transition for that continuous white-noise model. Its
steady-state variance is $\sigma_n^2\pi f_c$, and its one-physics-step
correlation is $\exp(-2\pi f_c h)$. Unlike drawing independent output noise,
it preserves the temporal correlation created by the sensor bandwidth. The noise
state starts at zero and approaches this stationary distribution after reset.

Filtering advances before output downsampling. Coefficients are cached for a
constant physics timestep and recomputed when the step changes. "Exact" here
refers to these filter transitions; the simulated motion and stepped bias remain
limited by the physics resolution and the held-input assumption.

### Quantization and saturation

At acquisition, each output axis is quantized to step $q$, when configured,
then independently clipped to range $[-M,M]$:

$$
y_i=\operatorname{clip}\left(q\operatorname{round}(u_i/q),-M,M\right).
$$

With `resolution=0`, the rounding stage is skipped. `maxAcc` and `maxAngVel`
are axis limits, so saturation on one axis does not reduce another axis. This
replaces the previous vector-norm scaling behavior.

The legacy `noiseType`, `mean` and `std` settings now add output sample noise
to both channels after the explicit filter and before quantization. Uniform noise
has half-width `sqrt(3) * std`. Prefer the independent channel noise densities
for new models; configuring both mechanisms adds both noise contributions.

### Reset, replay and XML

`setProperties()` rejects invalid model parameters before applying them and
resets measurements, bias, filters, sampling clock, pending delivery queue and
random stream. Sensor `name` and `full_name` are immutable after construction;
changing them through `setProperties()` is rejected.
`resetNoise()` restarts only the random stream, preserving measurements and model
history. `reset()` restarts the current model from its configured biases
and seed; it does not rewind the robot or an application controller. Legacy
mutable `getProperties()` access is supported: valid edits reset the model on
the next update. Invalid edits, including identity changes, restore the last valid
configuration and emit a warning, so they cannot interrupt a world step. Use
`setProperties()` for immediate validation and exceptions before stepping.
Obtaining a mutable reference permanently enables property comparisons on each
update, even when it was obtained only to copy the settings. References remain
tracked after checkpoint restore. Prefer `std::as_const(*imu).getProperties()`
for reading, or call through a const reference.

Repeated motion with the same seed on the same platform/build reproduces the
stochastic output. Cross-platform floating-point results need not be bit-identical.
The IMU uses the same full-width seeded stream and Gaussian sampler as the
camera/LiDAR models, so high seed bits also select different streams. World
checkpoints preserve the complete random state,
bias, filter state, acquisition clock, pending delayed samples and delivery timestamps.
For replay of a running simulation, restore a world checkpoint rather than merely
reapplying the same seed. Application controller and random state still belong to
the application.

URDF declarations support the same configuration:

```xml
<sensor name="imu" type="imu" update_rate="400" seed="43" latency="0.003">
  <origin xyz="0.1 0 0" rpy="0 0 0"/>
  <limit acc_limit="156.96" ang_vel_limit="34.906585"/>
  <accelerometer bias="0.01 -0.02 0.03" noise_density="0.002"
                 bias_random_walk="0.0001" cutoff_frequency="30" resolution="0.001"/>
  <gyroscope bias="0.001 -0.002 0.003" noise_density="0.0002"
             bias_random_walk="0.00001" cutoff_frequency="50" resolution="0.0001"/>
</sensor>
```

Use the channel child elements above as the canonical URDF form. Prefixed
`acc_*`/`gyro_*` attributes remain accepted for serialized world XML; avoid
mixing those attributes with child elements in authored URDF. Legacy additive
sample noise can be configured with a `<noise type="gaussian" mean="0" stddev="0.01"/>` child.

World XML export preserves this configuration, not the evolving stochastic state.
The model fields require matching RaiSim headers and binaries that provide
`InertialMeasurementUnit::ChannelProperties`; older binary packages do not
implement this API.

### Accuracy and performance limits

- Contact impulses contribute acceleration averaged over one physics step.
  Smaller timesteps may be required to resolve short impacts or vibration.
- A first-order filter is a configurable sensor approximation. There is no
  device-specific transfer function, temperature dependence, scale-factor error,
  cross-axis calibration error or attitude-estimation algorithm in this model.
- Delivery occurs only on physics steps. There is no wall-clock scheduling jitter
  or packet-loss model.
- The ideal path bypasses random draws and filtering. The zero-latency path needs
  no delay buffer; positive latency uses reusable queue storage. Acceleration is
  propagated once per articulated system when needed by its IMUs, without the
  inverse-dynamics force sweep.

For engine-side timing, the `imu_sensor_benchmark` target compares baseline
integration, ideal IMUs and the full model on one thread:
`build-benchmark/benchmark/imu_sensor_benchmark --steps=500000 --robots=16`.

## Magnetometer, barometer and GNSS

`raisim::Magnetometer`, `raisim::Barometer` and `raisim::GnssReceiver`
(`raisim/sensors/NavigationSensors.hpp`; sensor types `magnetometer`,
`barometer` and `gnss`) give drones, field robots and boats the measurements a
state estimator fuses with the [IMU](#imu). Start with
[Server Example: Drone Navigation Sensors](./examples/server/drone_navigation_sensors.md).

### Where the world is on the Earth

`World::setGeodeticReference({latitude, longitude, altitude, heading})` places
the world origin on the WGS84 ellipsoid (latitude and longitude in degrees,
altitude in meters above the ellipsoid). The world $z$ axis points up, along the
ellipsoid normal there, and the world $x$ axis points `heading` radians
counterclockwise from east; with heading 0, $x$ is east and $y$ north (ENU).
The sensors take gravity to point along $-z$.

`raisim::geodesy::worldToGeodetic()` and `geodeticToWorld()` convert exactly,
through Earth-centered coordinates: the world frame is the tangent plane at the
origin, so a point 10 km away along $x$ is 7.8 m above the ellipsoid. Use them to
turn waypoints into world coordinates or fixes back into the world.

`World::setMagneticField(B)` sets the uniform magnetic flux density, in tesla
in the world frame. The default,
$(5.5645, 22.8758, -42.3884)\,\mu\mathrm{T}$, is a mid-latitude northern field
with $x$ east and $y$ north. Look up your site's field (for example in the World
Magnetic Model) and rotate it by the heading.

### Noise model

Each axis uses the parameters of its channel (`SensorChannelNoise`). With the
optional random walk and outliers disabled, the measured value follows

$$
y_k = x_k + b + d_k + n_k, \qquad
d_{k+1} = e^{-\Delta/\tau} d_k + \sigma_d \sqrt{1 - e^{-2\Delta/\tau}}\; w_k,
$$

then rounded to `resolution`. Here $b \sim \mathcal{N}(0, \sigma_b^2)$ is a
turn-on bias drawn with the first sample after a reset (`biasStd`), $d$ a first-order Gauss–Markov
drift with stationary standard deviation $\sigma_d$ (`driftStd`) and correlation
time $\tau$ (`driftCorrelationTime`), $n_k \sim \mathcal{N}(0, \sigma_n^2)$ white
noise of each sample (`noiseStd`), $w_k \sim \mathcal{N}(0, 1)$ and $\Delta$ the
time between samples. The drift update is exact for any $\Delta$, so it does not
depend on the update rate. Each axis draws its own bias, drift and noise. The
random stream derives from `seed`, the sensor identity and the World sensor
noise seed. Moving world time back resets it for a new episode.

Two optional terms add to this model before rounding. Both default to zero.

- `randomWalk` sets the change in bias per square root second. After the
  first sample, add a zero-mean Gaussian increment with standard deviation
  `randomWalk * sqrt(elapsedSeconds)` to the accumulated bias. The bias can
  grow without bound. Use `driftStd` for a stationary process.
- `outlierProbability` gives each axis a chance from 0 to 1 per acquisition of
  an extra zero-mean Gaussian error with standard deviation `outlierStd`.
  Both parameters must be positive for spikes. Their frequency per second
  depends on the sensor update rate.

### Magnetometer

The magnetometer measures the World's field in its own frame, through a
soft-iron matrix $\boldsymbol{S}$ (`softIron`) and a hard-iron offset
$\boldsymbol{o}$ (`bias`), in tesla:

$$
\boldsymbol{m} = \boldsymbol{S}\; {}^{SW\!}\boldsymbol{R}\, \boldsymbol{B} + \boldsymbol{o} + \text{noise},
$$

where ${}^{SW\!}\boldsymbol{R} = {}^{WS\!}\boldsymbol{R}^{T}$ rotates world vectors
into the sensor frame. The noise is the [noise model](#noise-model)'s turn-on
bias $b$, drift, white noise and optional random walk and spikes. The hard-iron offset stays fixed. The
reading saturates at `range` on each axis. By default the field is uniform.
An optional `NavigationEnvironment` supplies a world-frame field in tesla at the
sensor position before the frame rotation, hard-iron and soft-iron corrections
and noise.

### Barometer

The barometer measures the static pressure of the International Standard
Atmosphere at its geometric height $z$ = `GeodeticReference::altitude` + the
world $z$ of the sensor, taken as the height above mean sea level. The standard
is written in geopotential altitude

$$
H = \frac{r z}{r + z}, \qquad r = 6356766\ \mathrm{m}
$$

(`raisim::atmosphere::geopotentialAltitude()`), which is 4 m below $z$ at 5 km
and 19 m below at 11 km:

$$
p(H) = p_0 \left(1 - \frac{L H}{T_0}\right)^{\frac{g_0 M}{R L}} \quad (H \le 11\ \mathrm{km}),
\qquad
p(H) = p_{11}\, e^{-\frac{g_0 M}{R T_{11}}(H - 11\ \mathrm{km})} \quad (H > 11\ \mathrm{km}),
$$

with $p_0 = 101325$ Pa, $T_0 = 288.15$ K, $L = 6.5$ K/km, $T_{11} = 216.65$ K
and $g_0 M / (R L) = 5.2559$. The isothermal layer is used above its 20 km top as well.
Near sea level 1 Pa is about 8.3 cm. `bias` adds a
constant offset in pascals; weather drifts the real pressure by hundreds of
pascals over hours, which the drift of the noise model can stand in for.
`getPressureAltitude()` turns the delivered pressure back into a geometric height
(`raisim::atmosphere::standardAltitude()`, then `geometricAltitude()`). Liquid volumes and wind do not
change the reading.

### GNSS receiver

The GNSS receiver measures the geodetic position and the east, north, up
velocity of its antenna, the origin of the sensor frame, so a lever arm from the
body's center adds the velocity of the body's rotation. The position is exact on
the WGS84 ellipsoid; the velocity, and the noise of both, are along the east,
north and up axes at the geodetic reference (the world origin). Far from the
origin these axes turn away from the local east, north and up by the angle the
surface curves, about 1 mrad per 6.4 km, so a receiver 10 km away reads a
vertical velocity off by about 1.6 mm/s per m/s of horizontal speed. The noise is
added in meters (and meters per second) before the position is converted to
latitude, longitude and altitude, with separate channels for the
`horizontalPosition`, `verticalPosition`, `horizontalVelocity` and
`verticalVelocity`. A drift with a correlation time of tens of seconds models
the slowly wandering error of an unaugmented receiver. Every sample has a fix
by default. Check `hasFix()` after delivery. During an outage the receiver
keeps the last valid position and velocity while its timestamp advances.
`getVisibleSatellites()` returns the count at acquisition, or −1 before the
first delivery or without a constellation model.

### Navigation environment

`world.setNavigationEnvironment(&model)` installs a borrowed
`raisim::NavigationEnvironment`. Keep the model alive until you clear it
with `world.setNavigationEnvironment(nullptr)`. At each scheduled acquisition,
RaiSim calls the model after all bodies move. Its `gnss()` callback receives
the antenna position and the indices of its owning object and link for ray
tests. It returns fix validity, satellite count and a position bias in world
axes in metres. The receiver applies the bias before its ordinary sensor
noise. Validity, count and optional position dilution of precision (PDOP)
travel with each delayed measurement. `getPdop()` returns −1 when unavailable. The
`magneticField()` callback supplies the magnetic field at the sensor.
RaiSim City manages this model automatically for attached worlds.
Manual-source sensors and barometers do not call the model.

### Custom navigation noise in C++

This example adds a slowly wandering eastward error and rejects GNSS fixes when
position dilution of precision (PDOP) exceeds 6. Include `<cmath>` and
`<raisim/sensors/NavigationSensors.hpp>`. Install the model once before stepping.

```cpp
using Nav = raisim::NavigationSensor;
gps->setNoiseModel([eastBias = 0.0](Nav::NoiseSample& s) mutable {
  if (!s.first)
    eastBias += 0.04 * std::sqrt(s.interval) * s.random.normal();
  s.values[0] += eastBias;
  if (s.pdop > 6.0) s.fix = false;
}, Nav::NoiseMode::Add);
```

`NoiseMode::Add` runs after built-in channel noise and before quantization.
Omit the mode for `Replace`, which skips built-in channel noise and quantization.
Both modes keep scene effects, calibration, physical limits, GNSS coordinate
conversion and delivery latency. A callback can reject a fix. An outage still
takes precedence. Installing or clearing a model with `gps->clearNoiseModel()`
resets the sensor and discards pending deliveries.

The callback runs once per acquisition. Use `s.time` and `s.interval` in seconds,
`s.position` and `s.orientation` in the world frame, and `s.random.normal()` or
`s.random.uniform()` for repeatable draws. The first interval is the nominal
sample period limited by the physics step. Subsequent intervals use elapsed
simulation time. Edit only the first `s.count` entries of `s.values` and return
finite numbers. GNSS uses east, north and up position in metres followed by
velocity in m/s. A magnetometer uses three sensor-frame components in tesla.
A barometer uses one pressure value in pascals.

Keep private state in mutable **value captures** so reset and in-memory checkpoint
restore reproduce it. External state accessed by pointer or reference stays
under your control. Attach callbacks again after loading XML. Use sample
references only during the callback and leave the world and sensor configuration
unchanged until it returns.

### Sampling, latency and XML

The three sensors sample on the step-counted grid of the IMU (see
[Sampling and delivery](#sampling-and-delivery)) at their `update_rate`, from
the completed physics state, also while their system sleeps. A positive
`latency` (0 to 60 s) delivers each sample that long after its acquisition:
`getUpdateTimeStamp()` is the acquisition time of the delivered sample and
`getDeliveryTimeStamp()` the time it was delivered. With the `MANUAL` source,
user code writes hardware measurements (`setMagneticField()`, `setPressure()`,
`setGeodeticPosition()`, `setEnuVelocity()`).

For example, with a 1 ms step and the GNSS settings below, the receiver
acquires its first fix at 0.001 s and delivers it at 0.101 s. Both timestamps
start at −1. Between deliveries the receiver keeps the previous reading.
Check for a change in `getUpdateTimeStamp()` before feeding a fix to an
estimator. `getDroppedMeasurementCount()` counts samples lost when the
latency queue fills.

```xml
<sensor name="gnss" type="gnss" update_rate="10" latency="0.1">
  <origin xyz="0 0 0.1"/>
  <horizontal_position noise_std="0.3" drift_std="0.8" drift_correlation_time="20"
                       random_walk="0.01" outlier_probability="0.001" outlier_std="3"/>
  <vertical_position noise_std="0.6" drift_std="1.5" drift_correlation_time="20"/>
  <horizontal_velocity noise_std="0.05"/>
  <vertical_velocity noise_std="0.1"/>
</sensor>
<sensor name="barometer" type="barometer" update_rate="50" bias="0">
  <noise noise_std="1.5" drift_std="3" drift_correlation_time="60" resolution="0.25"/>
</sensor>
<sensor name="magnetometer" type="magnetometer" update_rate="100" bias="2e-6 -1e-6 0"
        soft_iron_x="1 0 0" soft_iron_y="0 1 0" soft_iron_z="0 0 1" range="8e-4">
  <noise noise_std="2e-7" resolution="5e-8"/>
</sensor>
```

`gps` and `navsat` are accepted for `gnss`, and `air_pressure` for
`barometer`, the names of Gazebo's sensors. The noise attributes of the
children (`bias_std`, `noise_std`, `drift_std`, `drift_correlation_time`,
`random_walk`, `outlier_probability`, `outlier_std`, `resolution`) can also be
written on the `<sensor>` element, prefixed for
the GNSS channels (`horizontal_position_noise_std`, ...), as world XML exports
them.

```cpp
world.setGeodeticReference({47.3769, 8.5417, 408.0, 0.0});  // Zurich, x east
auto* set = drone->getSensorSet("base");
auto* gnss = set->getSensor<raisim::GnssReceiver>("gnss");
world.setTimeStep(0.001);
for (int step = 0; step < 200 && !gnss->hasFix(); ++step)
  world.integrate();
if (!gnss->hasFix())
  throw std::runtime_error("No GNSS fix in the first 200 ms");
const raisim::GeodeticPosition& fix = gnss->getGeodeticPosition();  // degrees, degrees, m
const Eigen::Vector3d& enu = gnss->getEnuVelocity();                  // m/s
const double height = set->getSensor<raisim::Barometer>("barometer")->getPressureAltitude();
const Eigen::Vector3d& field = set->getSensor<raisim::Magnetometer>("magnetometer")->getMagneticField();
```

## CPU depth camera fallback

Prefer rayrai sensor rendering for RGB/depth observations when rayrai is
available. `World::captureDepthCamera` is a world-level CPU depth camera for
deterministic headless fallback and ray-query validation. It does not require a
robot-mounted sensor, renderer, or visualizer.
It casts one ray per pixel and can return:

- depth image as `std::vector<float>`
- object segmentation ids as `std::vector<int>`
- optional world-frame hit points
- capture timestamp from `World::getWorldTime()`
- optional deterministic Gaussian or uniform depth noise

The segmentation value is the hit object's `getIndexInWorld()`. Background is
`-1`. Depth and points are `NaN` for background pixels.

The camera frame follows the same convention as RaiSim depth sensors:
`+X` is forward, `+Y` is left, and `+Z` is up. The rotation passed to
`captureDepthCamera` maps camera-frame vectors into the world frame.

CPU fallback scene and capture setup:

```cpp
raisim::World world;
world.setWorldTime(1.25);
world.addGround(0.0);
auto* sphere = world.addSphere(0.5, 1.0);
sphere->setPosition(0.0, 0.0, 0.5);

raisim::World::DepthCameraProperties prop;
prop.width = 64;
prop.height = 48;
prop.clipNear = 0.01;
prop.clipFar = 10.0;
prop.hFOV = M_PI / 2.0;
prop.captureDepth = true;
prop.captureSegmentation = true;
prop.capturePoints = true;

// Camera at z=2 looking down. Columns are camera axes in world frame:
// camera +X -> world -Z, camera +Y -> world +Y, camera +Z -> world +X.
raisim::Mat<3, 3> R_WC;
R_WC.setZero();
R_WC(0, 2) = 1.0;
R_WC(1, 1) = 1.0;
R_WC(2, 0) = -1.0;

raisim::World::DepthCameraFrame frame;
world.captureDepthCamera({0.0, 0.0, 2.0}, R_WC, prop, frame);
```

### Depth image

Enable `captureDepth` and read `frame.depth`. The vector has
`frame.width * frame.height` entries in row-major order. Each value is the
distance along the camera forward axis, not the Euclidean ray length. Pixels
with no hit or hits outside `[clipNear, clipFar]` are `NaN`.

```cpp
const int center = (prop.height / 2) * prop.width + (prop.width / 2);
if (std::isfinite(frame.depth[center])) {
  float centerDepthMeters = frame.depth[center];
}
```

### Segmentation object id

Enable `captureSegmentation` and read `frame.segmentation`. A valid pixel
stores the hit object's `getIndexInWorld()`. Background pixels store `-1`.
You can compare this value to object ids kept by the application.

```cpp
prop.captureSegmentation = true;
raisim::World::DepthCameraFrame frame;
world.captureDepthCamera(cameraPos, cameraRot, prop, frame);

const int center = (frame.height / 2) * frame.width + (frame.width / 2);
int objectId = frame.segmentation[center];
if (objectId == static_cast<int>(sphere->getIndexInWorld())) {
  // The center pixel hit the sphere.
}
```

### Optional hit point per pixel

Set `capturePoints` to `true` to fill `frame.points`. Each entry is the
world-frame hit point for the corresponding pixel. This is optional because it
uses more memory than depth-only or segmentation-only capture.

```cpp
prop.capturePoints = true;
raisim::World::DepthCameraFrame frame;
world.captureDepthCamera(cameraPos, cameraRot, prop, frame);

const int center = (frame.height / 2) * frame.width + (frame.width / 2);
const raisim::Vec<3>& hitPointW = frame.points[center];
if (std::isfinite(hitPointW[0])) {
  std::cout << "hit point in world: "
            << hitPointW[0] << ", "
            << hitPointW[1] << ", "
            << hitPointW[2] << std::endl;
}
```

### Timestamp

Each frame stores the current `World` time in `frame.timeStamp`. This is
useful when camera captures are interleaved with control, logging, or dataset
generation.

```cpp
world.setWorldTime(1.25);

raisim::World::DepthCameraFrame frame;
world.captureDepthCamera(cameraPos, cameraRot, prop, frame);

double captureTimeSeconds = frame.timeStamp;  // 1.25 in this example.
```

### Optional deterministic depth noise

Depth noise is disabled by default.

This legacy world-level capture API is separate from the attached
[Sensor noise](#sensor-noise) above. In this API, uniform `depthNoiseStd` is the
**half-range**, while attached `DepthCamera::DepthCameraProperties::std` is a
**standard deviation** (uniform half-range `sqrt(3) * std`). Its generator is
reseeded on each capture: repeat captures with the same input repeat the noise,
rather than advancing an attached sensor's stream. The legacy standard-library
distributions reproduce within a platform/build; their Gaussian samples can differ
between C++ standard libraries. Use attached depth sensors for the shared model,
quantization, dropout, environment seeds and an advancing stream.

To enable it, set `depthNoiseType`, `depthNoiseMean`, `depthNoiseStd`, and
`depthNoiseSeed`. The same world state, camera pose, properties, and seed
produce the same noisy depth image.

```cpp
prop.depthNoiseType =
    raisim::World::DepthCameraProperties::DepthNoiseType::GAUSSIAN;
prop.depthNoiseMean = 0.0;
prop.depthNoiseStd = 0.002;
prop.depthNoiseSeed = 42;

raisim::World::DepthCameraFrame noisyA;
raisim::World::DepthCameraFrame noisyB;
world.captureDepthCamera(cameraPos, cameraRot, prop, noisyA);
world.captureDepthCamera(cameraPos, cameraRot, prop, noisyB);

const int center = (prop.height / 2) * prop.width + (prop.width / 2);
assert(noisyA.depth[center] == noisyB.depth[center]);
```

Use `DepthNoiseType::UNIFORM` for bounded uniform noise in
`[mean - std, mean + std]`.

Self-filtering uses the same `objectId` and `localId` convention as
`rayTest`. This is useful for cameras mounted on a robot:

```cpp
world.captureDepthCamera(cameraPos,
                         cameraRot,
                         prop,
                         frame,
                         robot->getIndexInWorld(),
                         cameraParentLocalBodyId);
```

## Using sensors with rayrai

rayrai can render RaiSim camera sensors in process. This is the recommended
RGB/depth sensor path when rayrai is available because it uses the same sensor
pose and intrinsics while producing renderer-backed color and depth buffers.
Use the CPU camera capture API only when rayrai is unavailable or when a
CPU-only deterministic ray-query result is specifically required.

Current runnable coverage:

- [Rayrai RGB camera](./examples/rayrai/rayrai_rgb_camera.md) uses the Go1
  `d455_front/color` RGB sensor and renders it through `raisin::Camera`.
- [Rayrai depth camera](./examples/rayrai/rayrai_depth_camera.md) uses the Go1
  `d455_front/depth` depth sensor, renders the linear depth plane, reads
  a `float` depth buffer back to the CPU, and draws the projected points as
  instanced cubes.
- [Rayrai LiDAR point cloud](./examples/rayrai/rayrai_lidar_pointcloud.md)
  shows a robot-mounted `SpinningLidar` and visualizes its scan as a rayrai
  point cloud.
- [Rayrai segmentation camera](./examples/rayrai/rayrai_segmentation_camera.md)
  renders a color image and a segmentation image from one camera and shows them
  side by side, colored by semantic class or by object.
- [Rayrai ArUco marker](./examples/rayrai/rayrai_aruco_marker.md) covers
  marker rendering and camera-facing visual output.
- [Rayrai lens distortion](./examples/rayrai/rayrai_lens_distortion.md)
  renders one scene through an ideal pinhole, a Brown-Conrady and a fisheye
  lens and marks where the CPU lens model projects known points.
- [Rayrai active stereo depth](./examples/rayrai/rayrai_active_stereo_depth.md)
  compares ideal depth with a RealSense D435 model on glass, a mirror and dark
  objects.
- [Rayrai rolling shutter](./examples/rayrai/rayrai_rolling_shutter.md) shows a
  yawing camera with a global and a rolling shutter side by side.
- [Rayrai ground truth](./examples/rayrai/rayrai_ground_truth.md) shows
  normals, optical flow and 2D boxes and writes them as `.flo`, KITTI and COCO
  files.
- [Rayrai domain randomization](./examples/rayrai/rayrai_domain_randomization.md)
  randomizes the appearance of many environments in one
  `SensorBatchRenderer`.
- [Rayrai Gaussian splat scene](./examples/rayrai/rayrai_gaussian_splat_scene.md)
  shows robot cameras seeing a Gaussian-splat scene.
- [Rayrai Gaussian splat apartment](./examples/rayrai/rayrai_gaussian_splat_apartment.md)
  shows robot cameras seeing a captured patio that ANYmal C stands in.

Use the package examples above as public reference programs for sensor
rendering workflows.

A typical RGB/depth setup has four parts: load a URDF with sensors, switch the
camera sensors to manual measurements, create rayrai camera objects from those
sensors, and render the sensor views every frame.

```cpp
auto world = std::make_shared<raisim::World>();
world->addGround();

std::vector<std::string> modules = {"d455"};
auto* robot = world->addArticulatedSystem(go1Urdf, modules, go1ResourceDir);

auto* rgbCam = robot->getSensorSet("d455_front")
               ->getSensor<raisim::RGBCamera>("color");
auto* depthCam = robot->getSensorSet("d455_front")
                 ->getSensor<raisim::DepthCamera>("depth");

rgbCam->setMeasurementSource(raisim::Sensor::MeasurementSource::MANUAL);
depthCam->setMeasurementSource(raisim::Sensor::MeasurementSource::MANUAL);

auto viewer = std::make_shared<raisin::RayraiWindow>(world, 1280, 720);
auto rgbCamera = std::make_shared<raisin::Camera>(*rgbCam);
auto depthCamera = std::make_shared<raisin::Camera>(*depthCam);

const auto& rgbProp = rgbCam->getProperties();
const int rgbWidth = std::max(1, rgbProp.width);
const int rgbHeight = std::max(1, rgbProp.height);
std::vector<char> rgbBuffer(size_t(rgbWidth) * size_t(rgbHeight) * 4);

const auto& depthProp = depthCam->getProperties();
const int depthWidth = std::max(1, depthProp.width);
const int depthHeight = std::max(1, depthProp.height);
std::vector<float> depthBuffer(size_t(depthWidth) * size_t(depthHeight));

while (running) {
  world->integrate();

  viewer->renderWithExternalCamera(*rgbCam, *rgbCamera, {});
  viewer->renderWithExternalCamera(*depthCam, *depthCamera, {});
  viewer->renderDepthPlaneDistance(*depthCam, *depthCamera);

  rgbCamera->getRawImage(*rgbCam,
                         raisin::Camera::SensorStorageMode::CUSTOM_BUFFER,
                         rgbBuffer.data(),
                         rgbBuffer.size(),
                         /*flipVertical=*/false);
  depthCamera->getRawImage(*depthCam,
                           raisin::Camera::SensorStorageMode::CUSTOM_BUFFER,
                           depthBuffer.data(),
                           depthBuffer.size(),
                           /*flipVertical=*/false);
}
```

`renderWithExternalCamera` renders from the sensor pose; the `raisin::Camera`
constructed from the sensor carries its intrinsics and resolution.
`renderDepthPlaneDistance` converts the depth camera render into a linear
plane-distance texture and the `float` readback buffer contains one depth
value per pixel. The RGB readback buffer contains four bytes per pixel in BGRA
order.

For LiDAR, `rayrai_lidar_pointcloud` computes the scan of the robot-mounted
`SpinningLidar` on the CPU with `update(world)`, transforms the sensor-frame
points to world coordinates and displays them as a rayrai point cloud. To
measure the scan on the GPU instead, call `measureSpinningLidarSingleDrawGPU`,
which casts the same rays against the same collision geometry and stores the
same sensor-frame points in the LiDAR with `setScan()`:

```cpp
auto* lidar = robot->getSensorSet("livox_lidar_0")
              ->getSensor<raisim::SpinningLidar>("lidar");

lidar->updatePose();
// toGlm(): small conversion helper defined in rayrai_lidar_pointcloud.cpp
const glm::dvec3 posW = toGlm(lidar->getPosition());
const glm::dmat3 rotW = toGlm(lidar->getOrientation());
viewer->measureSpinningLidarSingleDrawGPU(*lidar, posW, rotW);
```

## Examples

- Use the dedicated rayrai RGB, depth, segmentation, LiDAR, and ArUco examples above for
  robot-attached rendered sensor buffers.
- Use `rayrai_complete_showcase` when you need one runnable scene that
  combines RGB/depth cameras, LiDAR visualization, and custom visuals.
- `World::captureDepthCamera` supports depth, segmentation, optional hit
  points, and timestamps without a visualizer, but it is the CPU fallback path.
- The lens distortion, active stereo depth, rolling shutter, ground truth,
  domain randomization and Gaussian splat examples listed in
  [Using sensors with rayrai](#using-sensors-with-rayrai) cover the camera models
  of this page.

## Parent Class API

- [`raisim::Sensor`](/api/raisim/Sensor.md)

## Depth Camera API

- [`raisim::DepthCamera`](/api/raisim/DepthCamera.md)

## Segmentation Camera API

- [`raisim::SegmentationCamera`](/api/raisim/SegmentationCamera.md)

## RGB Camera API

- [`raisim::RGBCamera`](/api/raisim/RGBCamera.md)

## Ground-Truth Camera API

- [`raisim::NormalCamera`](/api/raisim/NormalCamera.md)
- [`raisim::OpticalFlowCamera`](/api/raisim/OpticalFlowCamera.md)
- [`raisim::BoundingBox2D`](/api/raisim/BoundingBox2D.md)

## Camera Model API

- [`raisim::CameraLensModel`](/api/raisim/CameraLensModel.md)
- [`raisim::CameraLensInverse`](/api/raisim/CameraLensInverse.md)
- [`raisim::CameraShutter`](/api/raisim/CameraShutter.md)
- [`raisim::SensorMaterialProperties`](/api/raisim/SensorMaterialProperties.md)
- [`raisim::SensorReturnDetection`](/api/raisim/SensorReturnDetection.md)

## Inertial Measurement Unit API

- [`raisim::InertialMeasurementUnit`](/api/raisim/InertialMeasurementUnit.md)

## Navigation Sensor API

- [`raisim::Magnetometer`](/api/raisim/Magnetometer.md)
- [`raisim::Barometer`](/api/raisim/Barometer.md)
- [`raisim::GnssReceiver`](/api/raisim/GnssReceiver.md)
- [`raisim::NavigationSensor`](/api/raisim/NavigationSensor.md)
- [`raisim::SensorChannelNoise`](/api/raisim/SensorChannelNoise.md)
- [`raisim::GeodeticReference`](/api/raisim/GeodeticReference.md)

## Thermal and Event Camera API

- [`raisim::ThermalCamera`](/api/raisim/ThermalCamera.md)
- [`raisim::ThermalEnvironment`](/api/raisim/ThermalEnvironment.md)
- [`raisim::ThermalScene`](/api/raisim/ThermalScene.md)
- [`raisim::EventCamera`](/api/raisim/EventCamera.md)

## Force/torque and tactile sensors

`ForceSensor` is a six-axis joint load cell. Its force is the force exerted by the
parent on the child subtree, expressed in the sensor frame. Its torque is about
the sensor origin, also in the sensor frame. It includes gravity, inertial loads
and contact loads. No `setComputeInverseDynamics(true)` setting is required.

Use `type="force"` (or `force_torque`) in a link's sensor XML. The incoming joint
of that original link is selected automatically; `joint="wrist_joint"` selects an
explicit joint. Fixed-joint boundaries preserve the original child subtree when
the loader merges fixed bodies. Sensor position and orientation determine the
measurement frame and moment origin; they do not change the selected boundary. For a sensor
added programmatically after robot construction, an empty `joint` selects its
attachment's moving parent subtree. Reattaching it to another moving parent
updates that implicit selection. Set `joint` explicitly to keep the boundary
independent of reattachment.

```xml
<sensor name="wrist_load" type="force" update_rate="500">
  <origin xyz="0 0 0.03" rpy="0 0 0"/>
</sensor>
```

`TactileSensor` aggregates external contact forces over a rectangular pad and a
row-major grid of sensing elements (taxels). Its **+X axis points out of the
pad**; +Y spans its width and +Z its height. Contact force on a loaded pad has a
negative X component. `getNormalForce()` reports positive compressive load.
Only contacts within the pad's width, height and distance `depth` on either side
of its surface plane contribute. The pad observes the owning original link's
collision geometries. Optional `collision` matches a declared URDF collision name
or its generated `link/index` alias. It selects every matching geometry on that
original link, including duplicate names or overlapping aliases. Generated names
remain available to existing APIs. A
programmatically attached pad with an empty `link` observes its moving parent
body. The pad must have matching collision geometry.

```xml
<sensor name="finger_pad" type="tactile" update_rate="500"
        width="0.04" height="0.03" depth="0.005" columns="8" rows="6">
  <origin xyz="0.01 0 0" rpy="0 0 0"/>
</sensor>
```

```cpp
auto* force = robot->getSensorSet("wrist")->getSensor<raisim::ForceSensor>("wrist_load");
auto* pad = robot->getSensorSet("finger")->getSensor<raisim::TactileSensor>("finger_pad");
world.integrate();
const auto& wrenchForce = force->getForce(); // N, in the sensor frame
const auto& wrenchTorque = force->getTorque(); // Nm, about the sensor origin
const auto& taxels = pad->getTaxelForces(); // rows * columns sensor-frame force vectors, N
if (pad->hasCenterOfPressure()) {
  const auto& yz = pad->getCenterOfPressure(); // Y/Z coordinates in metres
}
const auto& slip = pad->getTaxelSlipVelocities(); // load-weighted Y/Z surface velocity, m/s
```

Headers are `raisim/sensors/ForceSensor.hpp` and
`raisim/sensors/TactileSensor.hpp`. Python exposes the same classes, properties
and measurement methods. `getTaxelForces()` returns a copied `(rows * columns, 3)`
NumPy array; `getTaxelSlipVelocities()` returns `(rows * columns, 2)`.

Both sensors collect after the final contact solve, before position integration.
They average impulses over the actual acquisition interval and include every
physics step and deformable substep. The first sample covers the first completed
step. Later acquisitions follow a phase-preserving clock, with at most one sample
per completed physics substep; requesting a higher rate does not fabricate
additional samples. `getAcquisitionStartTime()` and `getUpdateTimeStamp()` delimit
the delivered sample's interval; `getDeliveryTimeStamp()` gives its availability.
Clocks stay negative until a sample is delivered. Moving world time away from
the last collected physics time resets acquisition history before the next
collection or explicit `update()`, including forward jumps and rewinds. Repeated
updates at the current physics time preserve the last reading. Checkpoints
preserve the full history for exact replay.

Changing the registered attachment frame or its fixed offset/orientation clears
accumulation, filtering and queued measurements before the next collection or
explicit `update()`. The delivered timestamp returns to its negative initial
state until a new sample arrives. The sensor noise stream continues across a
remount; ordinary robot motion leaves acquisition history intact. Checkpoints
preserve the attachment signature with the measurement history, including a
checkpoint taken after reattachment but before the next update.

The optional `model` properties apply bias, Gaussian sample noise, first-order
bandwidth, per-axis force/torque saturation and latency to the six net wrench
channels. XML names are `force_bias`, `torque_bias`, `force_noise_std`,
`torque_noise_std`, `cutoff_frequency`, `max_force`, `max_torque`, `latency` and
`seed`. All effects are disabled by default. Taxel readings, center of pressure
and slip remain ideal contact diagnostics. With a noisy or saturated net wrench,
the sum of the ideal grid need not equal that wrench.

Latency is between 0 and 60 seconds. Queue storage grows on demand and retains at
most 1,048,576 channel values. Overflow drops new samples, reports a warning and
increments `getDroppedMeasurementCount()`. `reset()` clears measurements,
accumulators, filters, pending deliveries and random state; `resetNoise()` only
restarts the random stream. World reseeding and checkpoint restoration include
both sensor types. World XML export/import preserves their configuration.

Active physics-backed load sensors keep their contact islands awake so a resting
grasp continues to report its load. The physics implementation is single-threaded
and needs no renderer. The TCP viewer displays net wrenches and tactile grids in
the selected robot's Sensors tab.

The grid reports **contact forces in newtons**, not a calibrated elastomer
pressure field. Its spatial detail is limited by the solver's contact manifold;
increasing grid resolution does not create additional contact information.

For a fixed-joint cut inside a merged body, changing the merged body's inertia
loses the individual link mass distribution. Such edits are rejected during
measurement. Likewise, a direct body-level force or constraint on that partially
selected merged body has no original-link identity and is rejected. Apply those
loads to a distinct moving body below the sensor. External contact loads retain
their original collision-link identity and are supported across fixed cuts, and so
do thruster and gripper loads, which keep the link of their device (and, for a
gripper's pull on another robot, the link of the collider it holds). A gripper pull
on a collider whose link is unknown, on a body that such a sensor splits, is
rejected with `std::logic_error` before any load is applied or time advances.

Run `testWrenchSensors` for analytical-load, contact, sampling, XML and replay
tests. `wrench_sensor_benchmark --steps 100000 --pads 1 --grid 8` measures complete
integration with sensing. Compare `--disabled`, `--force-only`, larger `--grid`
values and `--pads 16` to measure overhead and scaling; run benchmarks on one thread.

The `force_tactile_sensors` example supports `--steps=5000`, an explicit
`--activation-key=/path/to/activation.raisim`, and `--server` for the TCP viewer.
A 2 kg sphere rests on a 1 kg instrumented pad: its tactile load is 19.62 N and
the mounting load is 29.43 N. After one second a lateral force produces motion.

![Joint load cell and tactile grid on an instrumented pad](../../rsc/docs/image/sensors/force_tactile.png)

The showcase uses actual measurements from a 2 kg sphere on a 1 kg pad. Regenerate it from a source build with:

```bash
./build-benchmark/visualizer/rayrai/rayrai_tcp_viewer_test --wrench-showcase /tmp/force_tactile.png /path/to/activation.raisim
```

Rigid, deformable and granular surface contacts contribute to the readings. Granular contact forces retain their collision-geometry identity even across a merged fixed-joint cut. Fluid loading is included in joint reactions, including fixed mounts.

Invalid joint names, missing sensing geometry, geometry on a different moving body, and unsupported merged-body load assignments are rejected before integration advances. Correcting the configuration leaves the world usable, including checkpoints and substepping. Change sensor configuration between complete integration steps. Changing pad dimensions or restoring a checkpoint refreshes the connected viewer sensor description automatically.

Net torque includes rolling/spinning friction couples on fixed sensing geometry.
A pure couple has no unique distribution over point-force taxels, so reconstructing
torque from taxel forces alone can differ from the net torque channel. For rigid
solver contacts, dynamic articulated bodies do not currently support rolling/spinning angular impulses;
sensor readings follow the loads that model actually applies. Granular contact
torques are applied as external loads and remain included for moving pads.

Activate new sensors between complete integration steps so their contact islands
wake and granular contact metadata is captured. A valid pad resize on an already
instrumented system between `integrate1()` and `integrate2()` rebinds before
collection, and disabling a sensor to `MANUAL` stops that acquisition.

The TCP protocol negotiates support for load sensors. Older viewers still receive the physics scene and their supported sensor types; use an updated viewer for the wrench and tactile panels.

Add `--granular` to `wrench_sensor_benchmark` to measure granular contact sensing.

A single-threaded Linux x86 benchmark on a Ryzen 9 3950X, using a Clang 20.1.8
Release build, measured these medians over three serial runs pinned to one CPU.
Times cover the complete integration step, including contact solving and sensor
collection, in microseconds. Python grid copies and viewer serialization are
outside the timed interval. The comparison isolates attachment-history checks,
sparse delayed snapshots, and single-pass external-load routing.

| Scene | Before | After |
| --- | ---: | ---: |
| One pad, 8 x 8, one rigid contact | 1.42 | 1.38 |
| One pad, 64 x 64, one rigid contact | 1.40 | 1.39 |
| One pad, 64 x 64, 20 ms sensor latency | 9.33 | 1.55 |
| 32 links, 256 external loads, 8 force sensors | 86.98 | 88.17 |
| 64 links, 512 external loads, 16 force sensors | 466.36 | 224.46 |
| 64 links, 512 external loads, sensors disabled | 137.84 | 153.34 |
| One pad, 2 x 2, 64 contacts, 20 ms latency | 43.33 | 48.90 |

Runs shared the host with other work; the disabled control also changed, so
smaller timing differences are inconclusive. The large reductions in delayed
sparse-grid work and heavily loaded sensor chains remain visible. That
benchmark matrix has 46 configurations, including disabled controls, force-only
and tactile-only cases, sampling rates, latency, scene clutter, contacts, grids,
multiple pads and multiple joint sensors. The benchmark checks finite readings
and the expected supported load once a measurement has been delivered.

Both sensor types are active in pad rows. Force-only chain rows attach one load
cell at each of the first specified links. Root mounting loads are 333.54 N for
32 links, 647.46 N for 64 links, and 29.43 N for one link. External benchmark
loads act transversely to the joints and do not change these vertical loads.

The immediate tactile path averages and clears touched taxels only. Each taxel
uses three force channels and two load-weighted slip channels; its normal weight
comes from the ideal negative X force. Delayed snapshots contain active taxels
when that representation is smaller, and retain dense storage for dense samples.
This storage change preserves the dense-grid-based queue capacity and drop
policy. Resetting or resizing a pad clears queued samples before its cell layout
changes. Grid serialization and Python copies still scale with the full grid.

Force acquisition sums inertial/fluid loads per selected body and traverses each
external force, constraint load, pin endpoint and spatial tendon site once per
sensor. Body membership selects the appropriate subtree; ambiguous loads on a
partially selected merged body remain rejected.

The benchmark supports `--surfaces N` to place multiple pads on separate fixed
links of one articulated system. Use `--no-contact` to isolate validation and idle
collection, and compare `--disabled` with `--tactile-only`. Matching geometry is
validated using a retained index that rechecks live ownership and names on every
step and rescans when the match changes. Checkpoints preserve the index.

The benchmark supports `--tactile-only`, `--force-only`, `--disabled`, `--rate`,
`--latency`, `--links`, `--contacts`, `--background`, `--loads`, `--force-cells`,
and `--dt`, plus `--epoch` (nonnegative initial world time), in addition to `--pads`, `--grid`, `--steps`, and `--granular`.
`--loads` requires at least two links; `--force-cells` must not exceed the link
count. For many small grains, use a suitable physical time step: the 64-grain
comparison uses `--dt 0.0001`. Examples:

```bash
./build-benchmark/benchmark/wrench_sensor_benchmark --grid 64 --latency 0.02 --steps 15000
./build-benchmark/benchmark/wrench_sensor_benchmark --links 64 --loads 512 --force-cells 16 --force-only --steps 500
./build-benchmark/benchmark/wrench_sensor_benchmark --granular --contacts 64 --dt 0.0001 --steps 4000
```

A further geometry-validation audit measured the workloads below in a Clang 20
Release build. Values are medians of three serial repetitions pinned to one CPU,
in microseconds per complete physics step. The 30-case matrix also checks loaded
force chains, sparse and dense grids, sampling rates, latency and granular loads.

| Pads on one articulated system | Before | After |
| --- | ---: | ---: |
| 64 idle pads, 1 x 1 grids | 15.63 | 9.22 |
| 256 idle pads, 1 x 1 grids | 123.18 | 39.26 |
| Same 256 geometries, sensors disabled | 10.58 | 10.68 |
| 64 loaded pads, 1 x 1 grids | 91.52 | 81.47 |

The retained geometry index removes repeated prefix scans while preserving
validation against live body ownership and both collision-name forms. It is an
existence hint; each contact still checks every applicable sensor's selector.
The disabled control changed by about 1%, whereas the idle 256-pad workload fell
by 68%. Small timing differences in the other workloads remain host-dependent.
Benchmark load, finite-value and grid-sum checks run outside the timed interval.

Regression coverage includes deformable-terrain row-impulse balance against
joint and tactile forces/torques, grid sums and pressure center, with rotated
scenes, both object orders, off-center external loads and checkpoint replay.
Named-geometry tests cover fixed-link merging, XML reload, duplicate aliases,
live ownership/name changes, recovery after rejected configurations and replay.

Load-sensor clock discontinuities are tracked independently of floating-point
world-time magnitude. Even a small explicit clock edit at a large epoch clears
old samples; changing time away and back also clears them. A missed collection
while sensing is disabled starts a fresh interval when sensing resumes, including
when all load sensors were disabled. Repeated reads, an unchanged-time setter,
variable timesteps and normal deformable substeps preserve acquisition history.
Checkpoint restoration restores the clock identity with the complete history.
Finite positive update rates above the physics frequency remain capped to one
new sample per physics substep, including rates near the floating-point maximum.

Contact collection uses sorted original-link groups to find the applicable
pads. Programmatic pads with an empty link and all joint force sensors still
receive each applicable contact once. Every callback retains the live body,
original-link and collision-name checks. Changing link properties or active
sensor membership rebuilds routing; checkpoints restore the routing with sensor
properties. Rigid and granular contacts use the same routing rules.

That benchmark matrix has 46 configurations. Additional cases cover 256
loaded pads, many granular-contact pads, maximum finite update rates, large
initial world times and delayed high-rate grids. Zero-latency samples requested
at or above the physics frequency must carry the current completed-step timestamp;
a finite but stale load therefore cannot pass validation. Examples:

```bash
./build-benchmark/benchmark/wrench_sensor_benchmark --surfaces 256 --grid 1 --tactile-only --steps 1000
./build-benchmark/benchmark/wrench_sensor_benchmark --rate 1.7976931348623157e308 --dt 2 --no-contact --force-only --steps 20000
./build-benchmark/benchmark/wrench_sensor_benchmark --epoch 1000000000 --no-contact --force-only --steps 20000
```

A contact-routing comparison used interleaved old/new runs on one CPU, three
repetitions per binary and configuration, in a Clang 20 Release build. Times are
medians in microseconds per complete physics step. Runs shared the host with
other work; interleaving reduces timing drift but small differences remain
inconclusive.

| Contact-routing workload | Before | After |
| --- | ---: | ---: |
| 64 loaded pads, 1 x 1 grids | 126.56 | 82.77 |
| 256 loaded pads, 1 x 1 grids | 971.93 | 380.82 |
| 64 pads with granular contacts | 157.53 | 113.04 |
| 256 geometries without sensors (idle control) | 12.60 | 12.64 |

The 256-loaded-pad workload is about 2.6 times faster. Sensor sets of four or
fewer retain direct dispatch, avoiding the index lookup for small sets. Larger
sets rebuild the sorted routing only when active identities or link properties
change. The property setter invalidates cached keys; ordinary idle steps do not
repeat string-key comparisons. Regression tests cross the direct/indexed
threshold in both directions and verify fresh samples after reactivation.
That comparison covered 35 configurations; numerical-edge configurations verify
maximum finite rates, large epochs and delayed large grids. Every timed run
checks supported loads and grid consistency after timing.

The wrench measurement model preserves small loads after large transients and
uses stable interpolation for opposite-sign loads and near-unit bandwidth
coefficients. Ordinary representable values keep their physical units internally.
If a finite bias/noise calculation exceeds the double range, an internal power-of-two
exponent retains that intermediate until filtering brings it back into range.
Output saturation still follows filtering. Exact cancellation of a large load and
bias therefore retains a tiny noise term rather than erasing it through a fixed
normalization. Checkpoints preserve the exponent with the filter and random state.
Stable arithmetic can change the last bits of a filtered result; deterministic
replay remains exact within the same platform and build.

Bandwidth coefficients retain finite cutoff-times-duration products, including
extreme cutoffs with very short steps and representable subnormal products.
The ideal path bypasses optional model arithmetic while retaining saturation.
Rigid-body inertia rotation and gyroscopic terms are skipped only when angular
velocity and acceleration are exactly zero; the rotated COM force moment and
all fluid terms are retained.

When a larger physics step makes several delayed samples available together,
only the newest due snapshot is decoded. This produces the same public reading,
acquisition interval and availability time as delivering that due prefix in order.
Earlier due entries are consumed without increasing the capacity-drop counter.
The queue retains its existing memory bound and overflow policy. Wrapped,
partially due and fully due queues share the same behavior for force and tactile
sensors, including dense, sparse and empty tactile payloads.

The benchmark accepts `--noise STD` (force noise STD in N; torque noise STD is
one tenth as large in Nm), `--cutoff HZ`, and `--delivery-batch N`. Sampling uses
an explicit seed for repeatability. The delivery-batch workload alternates N fine
steps with one step N times as long; it reports `microseconds_per_burst` as well
as average step time. This workload supports rigid contacts; granular workloads
retain their configured fixed step. Noise-aware load bounds and ideal grid/normal
checks are evaluated outside timing. That numerical comparison has 61 configurations: 53 standard comparisons and eight numerical edge cases; the latest expanded matrix is described below.

```bash
./build-benchmark/benchmark/wrench_sensor_benchmark --grid 64 --latency 0.032 --delivery-batch 32 --steps 33000
./build-benchmark/benchmark/wrench_sensor_benchmark --noise 0.1 --cutoff 25 --steps 50000
```

The sensor suite contains 78 regressions. Added coverage includes runtime mass,
COM and rotated anisotropic inertia edits checked against Newton-Euler balance,
checkpoint replay, rejection/recovery for ambiguous partial fixed cuts, numerical
signal extremes, tiny bias/noise residuals and overdue-frame delivery across
variable steps and queue wrap. Queue replay is checked from checkpoints captured
both before and after a batch becomes due.

The final Clang 20 Release comparison interleaved old/new binaries on one CPU,
with three repetitions per configuration. Average complete-step time is shown
separately from the coarse step that releases a delivery burst, in microseconds.

| Workload | Metric | Before | After |
| --- | --- | ---: | ---: |
| 64 links, 512 external loads, 16 joint sensors | Average step | 193.42 | 183.06 |
| Same loaded chain, sensors disabled | Average step | 136.29 | 137.32 |
| 16 pads, 64 x 64 grids, 32-sample delivery bursts | Burst step | 31.40 | 20.57 |
| Same 16-pad burst workload | Average step | 19.69 | 19.11 |
| One 8 x 8 pad, 64 contacts, delivery bursts | Burst step | 48.51 | 42.48 |
| One pad, noise STD 0.1 N and cutoff 25 Hz | Average step | 1.51 | 1.61 |

The 16-pad delivery spike fell by about 35%, and the heavily loaded joint-sensor
chain improved by about 5%. The corrected noisy/filter arithmetic costs roughly
4-8% in the measured optional-model cases (around 0.1 microseconds for the small
combined-sensor scene). Most ideal/control cases differ by only a few percent;
the host was shared, so those small differences are inconclusive. The final
46-case matrix includes all load, grid, finite-value and freshness checks after
timing, including noise-aware bounds where the net wrench is stochastic.


Joint boundary resolution uses linear passes through the original link preorder
and body membership. Editing only the measurement model retains that boundary;
changing the joint or the host of an implicit boundary resolves it again. The
benchmark reports `first_step_microseconds` and `reconfigure_step_microseconds`
in addition to steady-state timing. The latter measures the first step after
reapplying force-sensor properties; it excludes the property setter itself.

```bash
./build-benchmark/benchmark/wrench_sensor_benchmark --force-only --no-contact --links 256 --force-cells 256 --steps 1000
```

Representable tiny pin reactions are retained without squaring impulses for zero
checks. Ambiguous external or constraint loads on a partial fixed-joint cut are
rejected even at very small magnitudes. Invalid registered frame parents,
nonfinite poses and improper rotations are rejected before physics advances.
The attachment setter requires its supplied pose to match the registered frame;
register a separate `CoordinateFrame` for a custom sensor offset. Tactile contact
coordinates are checked before grid indexing, and rectangular bounds retain
their meaning for subnormal positive dimensions. Regressions cover rejection and
recovery, custom mounts, tiny pin/load reactions, both subnormal grid axes and
mixed fixed/moving branches through model edits and checkpoint replay.


Fixed-cut inertia is accumulated about the selected center of mass,
preserving small intrinsic terms at large offsets from the body origin. The
large-offset regression covers 100 km and 100,000 km mounts and model-edit replay.
Preflight frame validation leaves acquisition history intact when another sensor
is invalid; repeated failures and successful repair are checked explicitly.

The preceding 49-case comparison interleaved three runs per binary on CPU 3,
with one benchmark thread. Setup timing includes one complete integration step.

| Links / joint sensors | Metric | Before (us) | After (us) |
| --- | --- | ---: | ---: |
| 64 / 64 | First step | 783.05 | 507.91 |
| 64 / 64 | Reconfigured step | 410.95 | 67.82 |
| 64 / 64 | Steady step | 64.90 | 66.18 |
| 128 / 128 | First step | 3723.53 | 1737.82 |
| 128 / 128 | Reconfigured step | 2494.20 | 225.96 |
| 128 / 128 | Steady step | 223.70 | 226.22 |
| 256 / 256 | First step | 20409.19 | 7016.84 |
| 256 / 256 | Reconfigured step | 15856.34 | 836.73 |
| 256 / 256 | Steady step | 821.64 | 826.87 |

The validation checks add measurable cost in some many-pad workloads:

| Workload | Before (us/step) | After (us/step) |
| --- | ---: | ---: |
| 64 idle pads | 8.91 | 9.96 |
| 256 idle pads | 38.03 | 42.11 |
| 64 loaded pads, granular contacts | 69.13 | 76.02 |

Finite/proper-pose checks reuse the exact validated attachment signature until
the pose changes; frame and parent bounds are checked every time. The 256-idle-pad
case adds 4.08 us per step (10.7%). Small differences in other steady-state
workloads remain sensitive to this shared host. All 294 timed runs passed their
load, grid and timestamp checks.


Acquisition now retains scaled per-channel integrals when a finite force times
its duration, a contact moment, or a weighted tactile numerator would overflow
or underflow. Normal inputs use a bounded ordinary-arithmetic path; the scaled
buffer is allocated only when needed and its capacity is reused. Partial
acquisitions, both arithmetic paths and their transition state are checkpointed.
Granular loads carry their actual substep duration through contact routing,
without first converting force to a potentially unrepresentable impulse.
Tiny rolling couples use exact component checks in articulated-body dynamics.

Tactile pressure centers and slip are normalized by raw normal impulses before
conversion to ordinary doubles and before queueing. This avoids overflowing an
intermediate weighted numerator even when its final ratio is finite. Each active
taxel needs two fewer divisions; local contact point/force vectors are reused
when accumulating torque. Packed and dense queue layouts retain their size, and
public measurements and wire units are unchanged.

Sampling uses a compensated phase countdown, and delayed samples use a private
compensated physics clock. Both accumulate the specified physics steps rather
than differences between rounded absolute world-clock tags. Floating-point
allowances scale with the period/delay and cannot consume an entire requested
period, step or positive delay. Public timestamps remain world-clock tags. A
positive delay below the resolution of a large epoch still waits for physics
progress. The queue uses one threshold per search, preserving its monotone due
prefix and newest-due delivery behavior. Repeated subtraction, long latency,
large epochs and coarse/fine step transitions are covered by release-step tests.

Fluid activation is checked once per joint-sensor preparation, and fluid scratch
loads are constructed only when needed. Cached whole-body loads remain available
when the current fluid configuration is inactive. Analytical buoyancy tests cover
whole bodies and original fixed-link cuts through checkpoint replay.

The force/tactile numerical regressions include signed continuous-load extremes, tiny
clock intervals, large epochs, delayed weighted-slip replay, subnormal rounding,
granular substeps, tiny rolling couples checked against inverse dynamics, and
transitions between ordinary and scaled accumulation.

The benchmark adds `--gravity G` and `--explicit-updates` for acquisition and
delivery checks. Tiny supported loads are checked with relative bounds, and
completed acquisitions and delayed readings are checked against the configured
period and latency outside timing. `--fluid-density RHO` adds an ambient medium
to force-only, no-contact, single-surface workloads with analytical buoyancy checks.

```bash
./build-benchmark/benchmark/wrench_sensor_benchmark --force-only --no-contact --gravity 1e-300 --dt 1e-30 --rate 1e30
./build-benchmark/benchmark/wrench_sensor_benchmark --force-only --no-contact --gravity 1e308 --dt 2
./build-benchmark/benchmark/wrench_sensor_benchmark --force-only --no-contact --epoch 1e12 --latency 1e-13 --explicit-updates
./build-benchmark/benchmark/wrench_sensor_benchmark --tactile-only --grid 1 --contacts 256
./build-benchmark/benchmark/wrench_sensor_benchmark --force-only --no-contact --fluid-density 1 --links 16 --force-cells 16
```

The earlier numerical comparison interleaved three old/new runs for 53 configurations on
CPU 3 with one benchmark thread. Eight additional numerical configurations were
run three times with the corrected library; their baseline outcome is recorded
separately rather than treating invalid readings as performance measurements.

| Workload | Before (us/step) | After (us/step) |
| --- | ---: | ---: |
| One joint force sensor | 1.27 | 1.30 |
| Joint sensor and 8 x 8 pad | 1.42 | 1.48 |
| 256 idle pads | 42.02 | 40.14 |
| 64 loaded granular pads | 72.00 | 78.23 |
| Joint sensor and 8 x 8 pad, 64 granular contacts | 12.45 | 14.17 |
| 256-link joint-sensor chain without fluid | 827.59 | 488.04 |
| 64 contacts on one taxel | 40.20 | 41.31 |
| 256 contacts on one taxel | 172.39 | 176.55 |
| One joint sensor with ambient fluid | 1.02 | 1.05 |
| 16-link sensor chain with ambient fluid | 10.01 | 9.89 |

All 342 comparison/current numerical runs passed their physical, grid and timestamp checks. The baseline failed correctness checks in 7 of the eight numerical cases. Small timing differences remain sensitive to the shared host; the table includes validation overhead as well as the arithmetic savings.


Joint load cells retain an immutable reference to the core's initialized merged
mass, COM and central inertia. Partial fixed-link cuts reject any changed value,
including nextafter-sized, subnormal and nonfinite edits, before the first
acquisition or a later integration. Signed-zero edits are accepted, and restoring
the original properties makes the cut usable again. Whole-body cuts continue to
use live properties. A compact body/index list stores inertia caches only for
partial cuts and skips unused recomposition during boundary setup. Inactive-fluid
work is gated once per sensor; zero COM offsets skip rotation arithmetic, and
rotation matrices for angular inertia are loaded only when needed.

Internal pin, tendon and self-contact forces cancel as pairs before being added
to a small supported wrench. Real point-offset moments and applied angular
impulses are retained. Tendon pairs use the solver's stored tangent gradients,
including wrapping and pulley scaling. A tactile pad still measures the local
contact even when both contact participants lie inside a joint sensor's cut.

`integrateNoContactDetection()` followed by `integrate2()` performs the same
sensor preflight and acquisition lifecycle as ordinary stepping. It validates
before changing the split-step state, collects fresh sensors and discards removed
systems from the collection registry. Change sensor and fluid configuration
between completed integration steps. Latency, source changes and checkpoint
replay are covered on this path.

The force/tactile suite now has 78 regressions. New checks cover the no-contact
lifecycle and removal crash, microscale and pre-acquisition property edits,
rotated XML reload, large internal pins and tendons, wrapped/pulley paths,
static and moving self-contacts, tactile loads and replay. Mutation checks confirm
that disabling paired cancellation fails the wrapped-tendon and self-contact tests.

The benchmark adds `--fixed-chain` for original-link cuts inside merged bodies
and `--no-contact-detection` for split stepping (requires `--no-contact`).
`--com-offset X` (meters) checks offset moments, and `--angular-speed W` (rad/s)
checks centripetal forces in rotating fixed chains. Both use `--force-only
--no-contact`; rotation also requires `--fixed-chain`. `--internal-tension T`
adds an internal multi-leg tendon preload in force-only, no-contact scenes.
Partial merged cuts with a tendon are rejected.

```bash
./build-benchmark/benchmark/wrench_sensor_benchmark --fixed-chain --links 256 --force-cells 256 --force-only --no-contact --steps 5000
./build-benchmark/benchmark/wrench_sensor_benchmark --no-contact-detection --no-contact --grid 64 --latency 0.02 --steps 30000
./build-benchmark/benchmark/wrench_sensor_benchmark --internal-tension 1e12 --gravity 5e-8 --force-only --no-contact --steps 30000
./build-benchmark/benchmark/wrench_sensor_benchmark --fixed-chain --links 256 --force-cells 256 --com-offset 0.1 --angular-speed 3 --force-only --no-contact --steps 5000
```

The latest matrix has 80 configurations, run serially on CPU 3 with one
benchmark thread. Values below are medians of three interleaved old/new
Clang 20 Release runs, in microseconds. First-step timing includes integration
and boundary setup. Physical, taxel and timestamp checks run outside timing.

| Workload | Metric | Before (us) | After (us) |
| --- | --- | ---: | ---: |
| One joint force sensor | Steady step | 1.31 | 1.29 |
| Joint sensor and 8 x 8 pad | Steady step | 1.49 | 1.47 |
| 64 links / 64 joint sensors | First step | 492.61 | 131.78 |
| 256 links / 256 joint sensors | First step | 6523.20 | 1320.38 |
| 256 links / 256 joint sensors | Steady step | 488.25 | 313.58 |
| 256-link chain, COM offset 0.1 m | Steady step | 488.64 | 350.63 |
| 256 merged fixed links / 256 cuts | First step | 1663.78 | 1054.52 |
| 256 merged fixed links / 256 cuts | Steady step | 38.04 | 38.02 |
| 256 idle pads | Steady step | 40.11 | 40.58 |
| Joint sensor and 8 x 8 pad, 64 granular contacts | Steady step | 14.00 | 14.14 |
| Internal tendon preload, ordinary gravity | Steady step | 1.05 | 1.03 |
| 256 original cuts on a rotating body | Steady step | 45.22 | 47.05 |

All 462 successful comparison/current runs passed their checks. The baseline
failed correctness in 6 configurations: five active no-contact stepping
cases and the tiny supported load under a large tendon preload. Invalid baseline
readings are excluded from timing comparisons. Small timing differences remain
sensitive to the shared host.

Rotating multi-cut workloads were 4–7% slower in this run. The disabled
no-contact-detection control increased from 0.257 to 0.307 us/step with the
required sensor-registry preflight. These costs are retained in the comparison.
