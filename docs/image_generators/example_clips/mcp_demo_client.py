#!/usr/bin/env python3
"""Plays an AI agent for the rayrai_mcp_server clip: over MCP it stacks boxes beside the robot,
drops a ball on the stack and kicks the middle box out, while the example's window is recorded."""
import json
import sys
import time
import urllib.request

ENDPOINT = "http://127.0.0.1:8765/mcp"
next_id = 0


def call(method, params=None):
    global next_id
    next_id += 1
    body = json.dumps({"jsonrpc": "2.0", "id": next_id, "method": method, "params": params or {}}).encode()
    request = urllib.request.Request(ENDPOINT, data=body, headers={
        "Content-Type": "application/json", "Accept": "application/json, text/event-stream"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def tool(tool_name, **arguments):
    result = call("tools/call", {"name": tool_name, "arguments": arguments})["result"]
    if result["isError"]:
        print(tool_name, "failed:", result["content"], file=sys.stderr)
    return result


def main():
    deadline = time.monotonic() + 90
    while True:
        try:
            call("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                                "clientInfo": {"name": "clip", "version": "1"}})
            break
        except OSError:
            if time.monotonic() > deadline:
                sys.exit("the example did not open its MCP endpoint")
            time.sleep(0.2)
    begin = time.monotonic()
    time.sleep(1.5)
    colors = ["1, 0.35, 0.1, 1", "1, 0.8, 0.1, 1", "0.2, 0.75, 0.3, 1", "0.2, 0.5, 1, 1", "0.6, 0.3, 0.9, 1"]
    for level, color in enumerate(colors):
        tool("add_object", shape="box", name=f"tower{level}", size=[0.25, 0.25, 0.25], mass=1.0,
             position=[0.9, -0.9, 0.4 + 0.3 * level], color=color)
        time.sleep(0.5)
    time.sleep(0.5)
    print(f"mcp_demo_client: ball at {time.monotonic() - begin:.1f} s", file=sys.stderr)
    tool("add_object", shape="sphere", name="ball", radius=0.2, mass=3.0, position=[0.9, -0.9, 3.0],
         color="0.9, 0.9, 0.95, 1")
    time.sleep(1.2)
    print(f"mcp_demo_client: kick at {time.monotonic() - begin:.1f} s", file=sys.stderr)
    tool("set_state", object="tower2", linearVelocity=[0.0, 10.0, 0.0])


if __name__ == "__main__":
    main()
