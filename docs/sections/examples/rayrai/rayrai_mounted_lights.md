# Go1 inspection lights

![Go1 facing two striped posts. Its RGB camera and light controls appear in the inset.](../../../../rsc/docs/image/rayrai_mounted_lights.png)

Build the `rayrai_mounted_lights` target in the [examples build](../../Examples.md).

```sh
cmake --build build-examples --target rayrai_mounted_lights -j12
./build-examples/examples/rayrai_mounted_lights
```

Switch off **Left** or **Right** and watch the post shadows in the camera inset.
Select **Sweep** or start the example with `--sweep` to scan the aisle.
Move **Yaw** to take manual control, then reduce **Intensity** to zero. The camera and
both [lights](../../articulated_system/MountedLights.md) follow the front D455 link.
The rear status strip changes from green to amber when both beams are dark.

The example sets the robot pose directly. It draws the blinking beacon and status
strip as unlit visuals so they consume no light slots. Only the two front
spotlights illuminate the aisle.

The source is `examples/src/rayrai/sensors/rayrai_mounted_lights.cpp`.
