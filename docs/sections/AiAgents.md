# AI Agents (MCP)

RaiSim speaks the [Model Context Protocol](https://modelcontextprotocol.io) (MCP), so an AI agent
such as Claude Code can build a World, step it, read its state and look at it. The agent calls
**tools**: `add_robot`, `step`, `get_object`, `render_image` and so on. Each returns JSON, and the
rendering tools return PNG images.

There are two ways to run a server:

- **`raisim_mcp`**, a program that the MCP client starts. It owns its World and talks over
  stdin/stdout. Use it when the agent builds and runs the simulation itself.
- **`raisim::mcp::McpServer`**, embedded in your own program. It answers HTTP requests on the
  loopback interface while your program steps the World. Use it to let an agent inspect or change
  a simulation that is already running.

## Standalone: `raisim_mcp`

`raisim_mcp` is built with the examples (target `raisim_mcp`, source
`examples/src/rayrai/tools/raisim_mcp.cpp`). Register it with your client. For Claude Code:

```bash
claude mcp add raisim -- /path/to/build-examples/examples/raisim_mcp --viewer-port 8080
```

Other clients take the same command in their configuration file:

```json
{ "mcpServers": { "raisim": { "command": "/path/to/raisim_mcp", "args": ["--viewer-port", "8080"] } } }
```

| Option | Effect |
| --- | --- |
| `--world FILE.xml` | Start from a [world configuration file](./WorldConfigurationFile.md) instead of an empty World |
| `--viewer-port PORT` | Stream the World to [`rayrai_tcp_viewer`](./RaisimServer.md) so you can watch the agent work |
| `--no-render` | Leave out the rendering tools (they need OpenGL) |
| `--activation KEY` | Activation key file |

Without an OpenGL context (a server without a display or GPU) `raisim_mcp` starts without the
rendering tools and says so on stderr. An empty World renders with the High quality preset and a
generated sky; a World loaded with `--world` keeps its own lights and background. Simulated time
advances only when the agent calls `step`.

## Embedded: `McpServer`

```cpp
#include <stdexcept>
#include "raisim/World.hpp"
#include "raisim/mcp/McpServer.hpp"
#include "raisim/mcp/WorldTools.hpp"

raisim::World world;
raisim::mcp::McpServer mcp;
raisim::mcp::addWorldTools(mcp, world);
if (!mcp.listen(8765))
  throw std::runtime_error(mcp.lastError());

while (running) {
  mcp.poll(0.0);                  // answers the requests that arrived, in this thread
  world.integrate();
}
```

Connect a client with `claude mcp add --transport http raisim http://127.0.0.1:8765/mcp`.
`McpServer` starts no thread: tools run inside `poll()`, between your steps, so they never race the
simulation. `poll(seconds)` returns when the time is up (`poll(0.0)` answers what is waiting); a
tool that takes longer, such as a long `step`, makes it return later. If a `RaisimServer` also reads the World,
replace `world.integrate()` above with `server.integrateWorldThreadSafe()`.
Register this wrapper before polling so each tool holds the same World lock
for the duration of the call.

```cpp
#include <mutex>

mcp.setToolCallWrapper([&world](const std::function<void()>& call) {
  std::lock_guard<raisim::World> lock(world);
  call();
});
```

To let the agent see the scene, add rayrai's rendering tools with the `RayraiWindow` that draws
it. They render with the viewer's own quality settings, lights and background, in the thread that
calls `poll()`, which must have the viewer's OpenGL context current:

```cpp
#include "rayrai/McpRenderTools.hpp"
raisin::addMcpRenderTools(mcp, viewer, world);
```

[Rayrai Example: MCP Server](./examples/rayrai/rayrai_mcp_server.md) runs a live ANYmal scene with
both sets of tools. `addTool()` adds your own tools; a `ToolResult` carries text, images and
structured JSON.

## Tools

Objects are named by their name, by their index in the World, or as `"#index"`, which always
means the index (results such as `get_contacts` label an unnamed object that way). Lengths are in meters, angles in radians (but
`render_image` takes degrees), quaternions are $(w, x, y, z)$, and vectors are in the world frame
with $+z$ up, except sensor readings: IMU and magnetometer readings are in the sensor frame, GNSS
latitude and longitude are in degrees and its velocity is east, north, up.

| Tool | What it does |
| --- | --- |
| `get_world` | Time, time step, gravity, object count, geodetic, magnetic and thermal settings |
| `list_objects` | Name, index, type, static/kinematic/dynamic, pose, sleeping, degrees of freedom |
| `get_object` | Pose, velocity, mass and shape of a body; joints, bodies, generalized coordinates and velocities, control mode, PD targets and sensors of an articulated system |
| `get_contacts` | Contacts of the last step: position, normal, impulse in the world frame, the two objects |
| `get_sensor_readings` | IMU, magnetometer, barometer and GNSS readings of a robot |
| `ray_test` | First hit of a ray: position, normal, object, distance |
| `step` | Integrate a number of time steps, or a duration |
| `set_robot_command` | Control mode, PD gains and targets, feedforward generalized force |
| `set_state` | Teleport a body or set a robot's generalized coordinates and velocities |
| `apply_external_force` | A force and torque on a body during the next step |
| `add_object` | Sphere, box, cylinder, capsule or ground, with mass, pose, color and material |
| `add_robot` | A URDF file or URDF text |
| `remove_object` | Remove an object (the last object takes its index) |
| `set_world` | Time step, gravity, contact error reduction |
| `checkpoint` | Save, restore or list [checkpoints](./WorldSystem.md) of the World's state |
| `export_world` | Write the World as a configuration file |
| `render_image` | A PNG of the scene, framed automatically around the scene or one object from a view direction, or from a given camera position and look-at point, with supersampling, in the viewer's quality settings |
| `render_sensor` | A PNG of what a robot's RGB, depth (colored near to far) or segmentation camera sees; a camera name used on several links needs its full name `link:sensor` |

### Choose which tools to register

[`WorldToolOptions`](/api/raisim/mcp/WorldToolOptions.md) enables all groups by default.
For a read-only view of a running simulation, replace the `addWorldTools` call
in the embedded example with this one.

```cpp
raisim::mcp::WorldToolOptions options;
options.control = false;
options.edit = false;
raisim::mcp::addWorldTools(mcp, world, options);
```

| Option | Tools it controls |
| --- | --- |
| `inspect` | The six queries from `get_world` through `ray_test` |
| `control` | `step`, `set_robot_command`, `set_state` and `apply_external_force` |
| `edit` | `add_object`, `add_robot`, `remove_object`, `set_world`, `checkpoint` and `export_world` |
| `fileAccess` | With editing enabled, setting this to `false` omits `export_world` and restricts `add_robot` to URDF text without file references |

The rendering tools are registered separately. When control is enabled,
`step` advances one step by default. Pass `steps` for a count or `seconds`
for a duration rounded up to whole steps. `maxStepsPerCall` defaults to
100,000. The server rejects requests above the limit before advancing time.

See the [MCP API](/api/raisim/mcp/index.md) for custom tools, results and
transport settings.

A call with a wrong argument fails with a message the agent can act on, and so does a call that
RaiSim rejects with a fatal error: the process keeps running. RaiSim's messages from the thread
that runs a call are returned with its result and printed to stderr. A program that serves stdio
with `serveStdio()` must keep everything else it prints off stdout, which carries the protocol;
`raisim_mcp` sends all other output to stderr.

## Security

The HTTP server binds to `127.0.0.1` only. It refuses requests whose `Host` header names another
host, and requests from web pages (an `Origin` header) unless `allowOrigin()` allows that origin.
This blocks DNS-rebinding attacks from pages you visit. `setAccessToken()` makes every request carry
`Authorization: Bearer <token>`. Anyone who can reach the port can change the World, so keep the
token on a multi-user machine.

## Protocol

The server implements the 2026-07-28 revision (stateless requests, `server/discover`) and the
2025 revisions that begin with `initialize` (2025-11-25, 2025-06-18, 2025-03-26), over stdio and
Streamable HTTP (single JSON responses, no sessions or server-sent events). It offers tools only:
no resources, prompts or sampling.
