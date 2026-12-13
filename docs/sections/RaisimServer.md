# Raisim Server

`raisim::RaisimServer` serializes a `raisim::World` and streams it to a
client over TCP. The supported client is `rayrai_tcp_viewer` (see
[Rayrai TCP Viewer](./RayraiTcpViewer.md)). For a comparison between server-based visualization
and in-process rayrai rendering, see [Visualization](./Visualization.md).

Besides the world itself, `RaisimServer` can stream visual-only objects that
take no part in the simulation, such as visuals, polylines, visual articulated
systems and charts. The animation below shows them in a legacy visualizer; see
[Examples](./Examples.md) for runnable examples.

`addVisualHeightMap(name, source)` copies the source height map's samples,
size, and frame translation. It adds the XY translation to the grid center
and applies the Z offset to the visual position. The copy stays unrotated
and follows the placement used by the source's point height queries.

<video class="doc-video" src="../../rsc/docs/image/visuals.mp4" loop muted playsinline preload="metadata"></video>

## Typical usage

Create the server, launch it, and advance the world through the thread-safe
integration helper:

```cpp
raisim::World world;
raisim::RaisimServer server(&world);
server.launchServer(8080);
for (;;) {
  server.integrateWorldThreadSafe();
}
```

`integrateWorldThreadSafe()` locks the world mutex and applies the pending
client pose and force requests. It then decides from the pause and step state
whether this call advances the world. On an advancing call it applies the
interaction-wire and client forces. It runs the callback, if one was given,
integrates the world when allowed, and unlocks the mutex.

`launchServer(port)` starts its thread after the socket is ready to accept
clients. If `port` is already in use or Windows denies the bind because the
port is reserved, the server tries up to 63 more ports. It logs the selected
fallback port after setup succeeds. `getPort()` reports that listening port,
and the discovery beacons advertise it. The server serves one client at a time
and accepts the next one after the current client disconnects. See
[Discovery beacons](#discovery-beacons).

If the port search is exhausted or a required socket operation fails,
`setupSocket()` releases the resources from that attempt and invokes the
fatal callback. If the callback returns, `setupSocket()` throws
`std::runtime_error`. This applies to direct calls and to `launchServer()`,
which starts no thread on setup failure. `killServer()` is safe to call
after a failed launch.

## Thread safety and lifecycle

The server reads the world state from a background thread. If you modify the
world from another thread while the server is running, hold the world mutex
(`lockVisualizationServerMutex()` / `unlockVisualizationServerMutex()`)
to avoid races. `integrateWorldThreadSafe()` takes it for you.

`hibernate()` keeps the client connected but stops sending world updates,
and `wakeup()` resumes them. This does not pause the simulation; for that,
see [Interactive sim control](#interactive-sim-control). Call `killServer()` to stop the server
thread, disconnect the client and close the socket. Call it before the server
object is destroyed.

## Sensor measurements

`RaisimServer` can have the connected rayrai TCP viewer render the images of
RGB, depth and segmentation cameras. When a `MeasurementSource::MANUAL` camera reaches its
next sampling deadline, the regular scene reply includes its pose, lens model,
resolution and clipping range. The viewer renders the camera image and returns
BGRA pixels, metric depth values or segmentation ids in a
`REQUEST_SENSOR_UPDATE` frame. The server validates every entry before it
writes the camera's capture and commits it at the acquisition time, so a camera
with a [latency](./Sensors.md#capture-latency) delivers the image later.

The server does not ask the viewer for a `MANUAL` camera it cannot render:

- normal, optical-flow, thermal and event cameras, which it leaves out of the frames;
- rolling-shutter cameras (`shutter.isRolling()`: a `ROLLING` shutter with a
  positive `readoutTime`): the viewer has no body velocities to sweep the rows
  with and renders every camera with a global shutter, so it also refuses such
  a request itself;
- for a viewer without `PROTOCOL_FEATURE_CAMERA_MODELS` (an older build),
  `ACTIVE_STEREO` depth cameras and pinhole cameras with a non-zero
  `plumb_bob` or `rational_polynomial` distortion, which it would render as
  ideal depth or without the distortion.

It warns once per camera, reason and client, and drops a reply that arrives for
such a camera anyway. It also drops a reply rendered for a request that is no
longer current: for a camera the last frame did not ask for, or whose
properties or measurement source changed after the request (a new baseline or
lens, a switch to `RAISIM`, or a restored `World` checkpoint). Render these cameras in the process with rayrai. The
`RAISIM` measurement source is an alternative only for global-shutter depth,
segmentation, normal and optical-flow cameras and for thermal cameras: RGB and
event cameras have no CPU source, and a rolling-shutter camera cannot use it. Fisheye lenses, which every viewer
renders, are asked for as before.

Requests retain a nominal grid counted in physics time, including cameras on
visual-only articulated systems. A 30 Hz camera at 1000 Hz therefore uses mixed
33/34-step intervals and averages 30 Hz. The server records the acquisition time
with each request. Late replies leave future deadlines on the same grid; missed
slots are skipped when a later acquisition is acknowledged. Repeated `needsSensorUpdate()` calls do not consume a deadline; it walks the World's objects, which the server thread changes for viewer requests, so call it while holding `lockVisualizationServerMutex()`. See
[Update timing](./Sensors.md#update-timing) for clock edits, rate changes and
manual scheduling outside the server. `World::integrate()` delivers the delayed
captures of the world's robots; it does not step visual articulated systems,
so the server delivers theirs itself, against the world time, in
`integrateWorldThreadSafe()` and in every frame it sends.

IMU and spinning LiDAR measurements are always computed by RaiSim; their
metadata is streamed for inspection, but the viewer does not return samples
for them. Use `MeasurementSource::RAISIM` for RaiSim-computed sensors, and
manual RGB/depth cameras when the connected viewer should render the image. See
[RGB/depth sensor round trip](./RayraiTcpViewer.md#rgb-depth-sensor-round-trip) on the TCP viewer page.

## Streamed scene notes

- Spatial tendons, including wires added with `addStiffWire`,
  `addCompliantWire` or `addCustomWire`, are streamed as polylines. The TCP
  viewer includes them in the camera images it renders for the server.
- An object whose appearance is `"hidden"` or `"invisible"`
  (case-insensitive) is still streamed, but rayrai and the TCP viewer do not draw
  it and it cannot be selected.

## Sharing a RaiSim Engine scene

A world built from a `.rscene` file (`raisim::World("scene.rscene")`), or from an XML
world file that includes one, streams its physics bodies like any other world. The rest of the scene (visual-only objects, foliage,
lights, sky, terrain textures and the saved camera) lives only in the file. So the server
also offers the viewer the scene file and every file it uses: meshes, `.rasset`
descriptors and their parts, textures, HDR images, and the buffers and images that glTF,
OBJ and COLLADA meshes reference. `raisim::rscene::referencedFiles()` returns that list.

The viewer looks for each file on its own computer first (at the server's paths when the
server is at a loopback address) and asks its user before downloading anything; see [RaiSim Engine scenes](./RayraiTcpViewer.md#raisim-engine-scenes). Sharing is
on by default:

```cpp
raisim::World world("forest.rscene");
raisim::RaisimServer server(&world);
server.setSceneFileSharing(false); // a remote viewer then shows the bodies only
server.launchServer();
```

- Only the files in the list can be read, and a client addresses them by their index in
  it, never by path.
- The server hashes the files on its network thread, at most 64 MiB per update, so a large
  scene never delays a frame for long. A file edited while the server runs is hashed again
  for the next client.
- Downloads travel in the update replies, at most 8 MiB per reply, and leave room for the
  world update.
- Viewers built before this feature, and worlds that were not built from a `.rscene`
  file, are not affected.

`examples/src/server/visualization/rscene_server.cpp` serves the rayrai forest scene
([Server Example: Rscene Server](./examples/server/rscene_server.md)).

## Synchronous updates (optional)

`processRequests()` handles one request/response exchange with the
connected client. The thread started by `launchServer()` calls it in a loop,
so most programs never call it. A program that wants to serve the client from
its own loop instead skips `launchServer()` and uses `setupSocket()`,
`acceptConnection()`, `waitForMessageFromClient()` and
`processRequests()` directly; see
`examples/src/server/synchronous_server_update.cpp`. In this mode no discovery
beacons are sent, so the viewer must connect by host and port. A loop that
calls `world.integrate()` itself also never applies the client's pause, step,
force, torque, pose or generalized-coordinate requests, which only
`integrateWorldThreadSafe()` applies.

On native platforms, a synchronous `setupSocket()` call can replace the
listener while an accepted client remains connected. The current listener
stays open until the replacement is ready. If replacement fails, the
current listener and the port reported by `getPort()` stay in place.

`processRequests()` returns `false` if the client does not respond, uses
another protocol version, or sends a request frame the server rejects (see
[Request validation](#request-validation)). It then closes the connection, since the rest of a
message that failed part way could not be told from the next one, and ends a
drag of the client's: call `acceptConnection()` for the next client. With no
client connected, `waitForMessageFromClient()` returns `true` at once and
`processRequests()` returns `false`, so the example's loop goes on to accept
the next client. `acceptConnection()` closes a client still connected before
it accepts another. A frame to the client must leave within 10 s plus a second
per 256 KiB, as a client's message must arrive, and `killServer()` does not
wait for a client that stopped reading.

## Protocol versioning and deformable streaming

The TCP wire protocol is versioned. Each request starts with a protocol header
that advertises the client's feature bits. The server requires the client's
protocol version to equal its own and rejects unknown feature bits: it logs a
warning and closes the connection rather than misparse the stream. The feature
bits are:

- `PROTOCOL_FEATURE_EXPLICIT_HEADER`: every request and reply starts with
  the explicit protocol version and feature header.
- `PROTOCOL_FEATURE_DEFORMABLE_DELTA`: deformable mesh topology is sent only
  at initialization or when the topology changes; normal frames send vertex
  positions only.
- `PROTOCOL_FEATURE_SIM_CONTROL`: when both ends advertise this bit, the
  client may pause, resume and step the simulation and push external forces,
  torques, body poses and articulated-system generalized coordinates. The
  server applies no authentication: if the connection is open, the client can
  drive the simulation. See [Interactive sim control](#interactive-sim-control) below.
- `PROTOCOL_FEATURE_CONTACT_OBJECT_TAGS`: each streamed contact identifies
  both participating objects, enabling per-object contact counts and plots.
- `PROTOCOL_FEATURE_ACTUATOR_STATE`: the detailed state of the selected
  articulated system also carries its actuators (see [Actuators](./Actuators.md)): motor
  parameters, the motor state of the last step, and the velocity and actuator
  torque of every driven joint. The viewer plots these in the selected
  object's **Actuators** tab.
- `PROTOCOL_FEATURE_SCENE_FILES`: every reply carries the state of the
  world's `.rscene` file list, and the client may ask for the list and for
  file chunks (see [Sharing a RaiSim Engine scene](#sharing-a-raisim-engine-scene)).
- `PROTOCOL_FEATURE_BODY_FRAME_OFFSETS`: the initialization record of each
  visual of an articulated system or compound carries its position and
  rotation relative to its body.
- `PROTOCOL_FEATURE_FLUID_VOLUMES`: every reply carries the world's volumes of
  liquid ([Fluids](./Fluids.md)) while it has any, and the viewer draws their
  water, also when it replays a session log. Volumes with a sampler have no
  fixed surface and are not sent.
- `PROTOCOL_FEATURE_CONTROLS`: a reply carries the application's sliders
  (see [Sliders](#sliders)) after connecting and whenever one changes, and the
  viewer sets their values with `CR_SET_CONTROL` requests.
- `PROTOCOL_FEATURE_WRENCH_SENSORS`: joint force/torque and tactile sensors are
  sent with their metadata and measurements.
- `PROTOCOL_FEATURE_SEGMENTATION`: segmentation cameras are sent with the other
  cameras, and the viewer renders the `MANUAL` ones and returns their images
  ([Segmentation camera](./Sensors.md#segmentation-camera)). Every world object
  record ends with the object's world index and the segmentation labels of its
  bodies, which the viewer's segmentation images report. A segmentation reply
  carries the segmentation type it was rendered with.
- `PROTOCOL_FEATURE_VISUAL_ARTICULATED_TYPE`: visual articulated systems
  (`addVisualArticulatedSystem()`) are sent with an object type of their own.
  Without it they share one with visual objects, and a viewer reads a system
  with fewer than two visuals, such as a camera rig without geometry, as a
  visual object.
- `PROTOCOL_FEATURE_SENSOR_IMAGE_OFFSET`: the description of every RGB, depth
  and segmentation camera carries the camera's image offset in pixels
  (`xOffset`, then `yOffset`, as two 32-bit integers) right after its lens
  parameters, and the viewer shifts its rendered image the same way the CPU
  cameras shift their rays.
- `PROTOCOL_FEATURE_VOXEL_MAPS`: voxel maps ([Voxel Map](./VoxelMap.md)) are
  sent with the other objects. Without it the server leaves them out of the
  scene. The occupancy goes out as the map's stored 16 x 16 x 16 bricks, with
  completely empty and completely full 4 x 4 x 4 blocks sent as bits, on the
  first record and again after the map is edited; the viewer builds the
  surface from it.
- `PROTOCOL_FEATURE_CAMERA_MODELS`: the description of every RGB, depth and
  segmentation camera carries its camera models after the image offset: the
  OpenCV distortion model (`int32`) and its 14 coefficients ($k_1, k_2, p_1,
  p_2, k_3, k_4, k_5, k_6, s_1, s_2, s_3, s_4, \tau_x, \tau_y$, doubles), then the
  shutter (`int32` type, `double` readout time, `int32` readout direction,
  `int32` bands). A depth camera adds its depth model (`int32`) and the
  [active stereo](./Sensors.md#active-stereo-depth-cameras) parameters (baseline,
  maximum disparity, subpixel noise, disparity resolution, noise correlation
  length and edge shift as doubles, edge fattening as `int32`, and the four
  detection parameters as doubles). The viewer renders the distortion of the
  lens, and a depth reply carries the depth model it was rendered with, followed,
  for an active stereo camera, by one `float` return strength per pixel after
  the depths, from which the server runs the camera's stochastic stage. Sensor
  materials are not sent: the viewer renders every surface with the default
  material, so glass and mirrors return like matte surfaces in its images.
  Normal and optical-flow cameras are never sent to viewers, rolling-shutter
  cameras are never requested, and a viewer without this bit is asked for no
  active stereo camera and no camera with pinhole distortion (see
  [Sensor measurements](#sensor-measurements)).

The rayrai TCP viewer negotiates all fifteen bits automatically.
`sendUpdateRequest()` in `rayrai/RaisimTcpCommon.hpp` advertises every bit
the client build supports; a custom client that writes its own request frames
may advertise any subset (see [Rayrai TCP Viewer](./RayraiTcpViewer.md)).

## Interactive sim control

When `PROTOCOL_FEATURE_SIM_CONTROL` is negotiated, a connected client such as
`rayrai_tcp_viewer` can drive the simulation instead of only observing it.
The viewer's **Objects** tab has a *Simulation* row with icon buttons to pause
or resume, step one frame and step ten frames.

Client requests added by this feature:

- `CR_PAUSE` / `CR_RESUME`: set or clear a pause flag that
  `integrateWorldThreadSafe()` checks. While paused, `world_->integrate()`
  is not called, but the network thread keeps streaming the state.
  `CR_RESUME` also drops queued steps.
- `CR_STEP_N`: queue *N* single steps to advance while paused.
- `CR_APPLY_FORCE`: apply an external force at a world-space point on a
  body. The server multiplies the force command by the body's mass, so the
  command acts as an acceleration.
- `CR_APPLY_TORQUE`: apply an external torque on a body (not scaled by
  mass).
- `CR_SET_POSE`: teleport a single-body object to a position and a
  quaternion in (w, x, y, z) order. A valid pose for a nonzero tag that
  does not identify a World object is ignored.
- `CR_SET_GC`: set the generalized coordinate of an articulated system. Its
  orientations (the floating base and ball joints) must be unit quaternions.

Scene-editing requests predate this feature and are accepted from any client
with the same protocol version, whether or not `PROTOCOL_FEATURE_SIM_CONTROL`
is negotiated: `CR_SPAWN_*` (box, sphere, cylinder, capsule, mesh,
articulated system, ground plane, PNG height map), `CR_REMOVE_OBJECT` (an
object or a spatial tendon, by visual tag), `CR_SAVE_THE_WORLD` (export the
world as XML), and the interaction wire `CR_ATTACH_WIRE` /
`CR_DRAG_OBJECT`. File paths in these requests are opened and written on the
server host. The wire is released when the client disconnects.
`CR_SAVE_THE_WORLD` writes a file only after the application called
`setViewerWorldExport(true)`; otherwise the server ignores the request with a
warning, because any viewer (including a web page on an allowed origin) could
otherwise overwrite files on the server host.

There is no authentication or per-client authorization: once the connection is
open, the client can issue any request negotiated by both ends, plus every
scene-editing request. The bind address is the only access control the server
provides:

```cpp
raisim::RaisimServer server(&world);
server.setBindLoopbackOnly(false);  // listen on all interfaces; call before launchServer()
server.launchServer();
```

Keep the default (`127.0.0.1` only) for development. Open the bind to a wider
network only when you trust every host that can reach the port.

Your own simulation code can use the same pause and step state, for example
to drive a headless server:

```cpp
server.pauseSimulation();
// ... the world is not integrated while paused; state streaming keeps running ...
server.stepSimulation(10);   // queue 10 single steps
// ... or resume completely ...
server.resumeSimulation();
if (server.isSimulationPaused()) { /* … */ }
```

Pose and generalized-coordinate requests are applied at the next
`integrateWorldThreadSafe()` call, also while paused. A force or torque
request starts or refreshes a client force that is held for 0.12 s of
simulation time and applied on every integration step until it expires. It
also ends when the world clock moves back before the request
(`setWorldTime()`, `restoreCheckpoint()`). While
paused, the force can be refreshed, but it is not applied until a step or a
resume lets `integrateWorldThreadSafe()` integrate the world.
`stepSimulation(N)` queues N single steps; each paused
`integrateWorldThreadSafe()` call consumes one. Unlike `CR_RESUME`,
`resumeSimulation()` only clears the pause flag: steps queued earlier stay
queued and run the next time the simulation is paused.

### Request validation

The server decodes and validates a whole request frame before applying any of
it. It rejects the frame when a request contains, for example:

- a non-finite number, or a quaternion that is zero or not of unit length;
- a non-positive mass or dimension in a spawn request (a capsule's height may
  be zero);
- a file that does not exist on the server; height maps must be PNG,
  articulated systems URDF or XML, and meshes need a file extension;
- a body index that does not exist on a force, torque or wire target. A force,
  torque or generalized-coordinate request whose target does not exist (the
  application removed it after the viewer's last frame; an unknown tag is
  treated the same) is dropped, and a wire whose target no longer exists is
  simply detached;
- a pose target with a zero tag or a tag belonging to a World object other
  than a single body, or a generalized-coordinate vector whose size does
  not match the articulated system;
- an object removal with a zero tag;
- a sim-control request on a connection that did not negotiate
  `PROTOCOL_FEATURE_SIM_CONTROL`, or a step count outside 1 to 1,000,000;
- a `CR_SAVE_THE_WORLD` request that is not the only request in its frame.

A rejected frame is logged as `Rejecting malformed client frame: <reason>`,
nothing from it is applied, and the client is disconnected. If a model file
passes validation but then fails to load, the server removes the objects that
frame had already spawned, logs the failure and disconnects the client.

### Custom mutation under the world mutex

Programs that spawn, move or modify world objects every tick can pass a
callback to `integrateWorldThreadSafe()`. The callback runs under the world
mutex on every call, also while paused. It runs after the client requests and
forces are applied, and before `world_->integrate()` on calls that advance
the world:

```cpp
int previousStep = -1;
for (;;) {
  server.integrateWorldThreadSafe([&]() {
    // count simulated steps, not calls: the callback also runs while paused
    const int step = int(std::lround(world.getWorldTime() / world.getTimeStep()));
    if (step == previousStep) return;
    previousStep = step;
    if (step % 600 == 0) {
      auto* ball = world.addSphere(0.1, 1.0);
      ball->setPosition(0, -2, 0.8);
      ball->setVelocity(0, 10, 0, 0, 0, 0);
    }
  });
}
```

The callback overload keeps all the pause, step, force and pose behavior of the
overload without arguments, so the viewer can still drive the simulation while
the program changes the world every tick. A script that counts calls instead
of simulated steps keeps running while the viewer pauses the world.

The world mutex is not recursive. Inside the callback, do not call `World::lock()`
or the server methods that take the world mutex: `lockVisualizationServerMutex()`,
`integrateWorldThreadSafe()`, `focusOn()`, `setCameraPositionAndLookAt()`,
`startRecordingVideo()`, `stopRecordingVideo()`, `requestSaveScreenshot()`,
`hibernate()`, `wakeup()` and `killServer()`. They wait for the mutex the
callback holds and never return; call them between `integrateWorldThreadSafe()`
calls instead. See
`examples/src/server/basics/dynamic_object_addition.cpp` and
`examples/src/server/terrain/dynamic_heightmap.cpp` for working uses, and
`examples/src/server/sim_control_demo.cpp` for a minimal scene to try the
viewer's simulation controls on.

## Viewer requests

The server can also ask the connected viewer to act. `rayrai_tcp_viewer`
carries these requests out on the next scene update (see [Rayrai TCP Viewer](./RayraiTcpViewer.md)):

- `requestSaveScreenshot()`: save a PNG of the scene in the viewer's output
  folder, as its `F12` key does.
- `startRecordingVideo(name)` / `stopRecordingVideo()`: record the scene
  to the viewer's output folder, using the file name and extension of
  `name` (`.mp4` when it has none or one other than `.mp4`, `.m4v`, `.mov`,
  `.mkv` and `.avi`; characters other than ASCII letters, digits, `.`, `_`
  and `-` become `_`; a name already taken gets `_1`, `_2`, ...). A viewer
  without `ffmpeg` writes numbered PNGs to `<stem>_frames/` in the output
  folder instead. The viewer ignores the request while a recording started
  in the viewer is running.
- `setCameraPositionAndLookAt(pos, lookAt)`: place the viewer camera at
  `pos`, aimed at the point `lookAt`.
- `focusOn(object)`: frame `object` in the viewer and select it.

The viewer's output folder is its `--screenshot-dir` or the folder chosen in
its **Record** tab. Screenshot and recording requests stored in a recorded
session are ignored when the session is replayed.

## Sliders

An application can let the viewer's user set its values while it runs, such as
the speed of a current or the gain of a controller. [Viewer Sliders](./raisim_server/Sliders.md)
walks through them, with C++ and Python programs and their wire format:

```cpp
raisim::RaisimServer server(&world);
const size_t speed = server.addSlider("Stream speed [m/s]", 0.0, 3.0, 0.8);
server.launchServer(8080);
for (;;) {
  const double streamSpeed = server.getSlider(speed);
  server.integrateWorldThreadSafe([&] { /* put streamSpeed into the world; it steps after */ });
}
```

- `addSlider(name, min, max, value)` adds a slider labelled `name`, from `min`
  to `max`, starting at `value`, and returns its index. A server holds up to 64.
- `getSlider(index)` returns its value as the viewer's user last set it, within
  `[min, max]`. It may be called from any thread.
- The rayrai TCP viewer shows the sliders in its **Controls** window, at the
  lower right of each pane connected to the server (see
  [Rayrai TCP Viewer](./RayraiTcpViewer.md#controls-window)). A value the user
  sets reaches the application with the next scene update. Viewers without
  `PROTOCOL_FEATURE_CONTROLS` do not show them, and a replayed session does not.

The [fluid stream](./examples/server/fluid_stream.md) and
[fluid stream with ANYmal](./examples/server/fluid_stream_anymal.md) examples set
the speed of a stream with a slider.

## Default bind address

`RaisimServer` binds to `127.0.0.1` by default rather than `INADDR_ANY`,
which prevents accidental exposure on a shared LAN. To accept connections from
other machines, call this before `launchServer()`:

```cpp
server.setBindLoopbackOnly(false);
```

Treat the bind address as a security boundary: once the server is reachable
from a wider network, any client on that network can pause, step, apply
forces, spawn and remove objects. There is no token or authorization layer to
fall back on.

## Browser viewers

The same port also accepts browser viewers, such as the
[browser TCP viewer](./WebAssembly.md): the server recognizes their WebSocket
upgrade request and then sends them the same stream a TCP viewer gets. Because a
browser connects on behalf of whatever page is open, the server serves only pages
from `https://raisim.com` and from this computer (`localhost`, `127.0.0.1`,
`[::1]`), and refuses others with HTTP 403. To accept a page served from another
address, name its origin before `launchServer()`:

```cpp
server.allowWebViewerOrigin("http://192.168.0.5:8000");
```

Clients outside browsers send no origin and are served as TCP viewers.

## Discovery beacons

While the server is running, `RaisimServer` advertises itself with a UDP
beacon once per second on port `59312`. The beacon payload contains the
RaiSim TCP protocol version, TCP port, host name, executable name (on Linux;
other platforms send `RaisimServer`), bind mode (`loopback` or `all`),
connection status, process id, and `websocket=1` for browser viewer support. `rayrai_tcp_viewer` lists only beacons whose protocol
version equals its own, in the server table of a pane without a session and
in the endpoint popup of the **Connection** tab.

With the default loopback bind, beacons stay on this computer: each is sent to
`127.0.0.1` and to the multicast group `239.255.59.12` on the loopback
interface. A datagram to `127.0.0.1` reaches only one of the sockets that
share port `59312`, so a listener of your own should join that group on
`127.0.0.1`, as `rayrai_tcp_viewer` and `web/serve.py` do. After
`server.setBindLoopbackOnly(false)`, they are broadcast on the local network
so another machine can discover the server. Discovery is only a convenience
layer: clients may always connect directly to the TCP endpoint with
`--connect host:port` or equivalent custom-client code.

For Windows LAN use, allow both the TCP server port (`8080` by default) and
UDP port `59312` through the firewall. If UDP broadcast is blocked, manual
TCP connection still works.

## RaisimServer API

- [`raisim::RaisimServer`](/api/raisim/RaisimServer.md)

## Visuals API

- [`raisim::Visuals`](/api/raisim/Visuals.md)

## Polyline API

- [`raisim::PolyLine`](/api/raisim/PolyLine.md)

## ArticulatedSystemVisual API

- [`raisim::ArticulatedSystemVisual`](/api/raisim/ArticulatedSystemVisual.md)
