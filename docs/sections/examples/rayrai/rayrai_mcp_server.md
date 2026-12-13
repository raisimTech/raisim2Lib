# Rayrai Example: MCP Server

<video class="doc-video" src="../../../../rsc/docs/video/examples/rayrai_mcp_server.mp4" poster="../../../../rsc/docs/video/examples/rayrai_mcp_server.jpg" controls loop muted playsinline preload="metadata" aria-label="Colored boxes appear one by one into a tower beside an ANYmal robot, a white ball drops onto the tower, then the middle box shoots out sideways and the tower collapses"></video>

## Overview

A live simulation of an ANYmal robot and three boxes that an AI agent can inspect,
change and look at through the [Model Context Protocol](../../AiAgents.md). The window
shows the World in real time; an MCP client connected to `http://127.0.0.1:8765/mcp`
calls the World tools (`list_objects`, `add_object`, `set_state`, ...) and the
rendering tools (`render_image`, `render_sensor`). In the clip a script plays the
agent: it stacks boxes, drops a ball on them and kicks the middle box out with
`set_state`.

## Target

CMake target: `rayrai_mcp_server`.

## Run

From the repository root, build the target and run it:

```bash
source ./raisim_env.sh
cmake --build build-examples --target rayrai_mcp_server --parallel 2
./build-examples/examples/rayrai_mcp_server
```

Then connect a client, for example Claude Code:

```bash
claude mcp add --transport http raisim http://127.0.0.1:8765/mcp
```

and ask it to build something next to the robot or to show you the scene from
above. On Windows, run `rayrai_mcp_server.exe` instead. See
[Build examples](../../BuildAndTest.md#build-examples) to configure a new build
directory.

## The server

<<< @/../examples/src/rayrai/runtime/rayrai_mcp_server.cpp#server{cpp}

`addWorldTools()` adds the tools that inspect, step and edit the World, and
`addMcpRenderTools()` the rendering tools, which draw with the example's own
`RayraiWindow`. `listen()` binds to the loopback interface only.

## The loop

<<< @/../examples/src/rayrai/runtime/rayrai_mcp_server.cpp#loop{cpp}

`poll(0.0)` answers the requests that arrived since the last frame, in the
render thread, so the tools never race the simulation and the rendering tools
have the window's OpenGL context. The World advances by wall-clock time, so a
`step` call fast-forwards it.

For an agent that builds a World from scratch, run the standalone
[`raisim_mcp`](../../AiAgents.md#standalone-raisim-mcp) server instead.
