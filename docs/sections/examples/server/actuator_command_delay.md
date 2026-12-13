# Server Example: Actuator Command Delay

<video class="doc-video" src="../../../../rsc/docs/video/examples/actuator_command_delay.mp4" poster="../../../../rsc/docs/video/examples/actuator_command_delay.jpg" controls loop muted playsinline preload="metadata" aria-label="Three two-link arms, green, yellow and red, swinging after the same target marked by white spheres at their tips; the green arm follows it, the yellow one lags and the red one lags and rings"></video>

## Overview

Three identical two-link arms track the same swinging target with the same PD
gains. Only the delay between setting a command and the joints receiving it
differs: 0 ms for the green arm, 15 ms for the yellow one and 30 ms for the red
one. The translucent white spheres mark where the target puts each tip. The
delayed arms lag behind the target, and the delay eats into the damping of the
PD loop, so the red arm overshoots and rings. Every three seconds the console
prints each arm's RMS joint error.

A policy trained without such a delay can do what the red arm does on a real
robot, whose commands cross a bus and wait for a motor driver's cycle.

## Target

CMake target: `actuator_command_delay`.

## Run

Start `rayrai_tcp_viewer`, then run the example:

```bash
source ./raisim_env.sh
cmake --build build-examples --target actuator_command_delay --parallel 2
./build-examples/examples/actuator_command_delay
```

See [Build examples](../../BuildAndTest.md#build-examples) to configure a new
build directory.

## The delay

One call sets it; the PD targets, feedforward forces, actuator torques and
thrusts set afterwards reach the joints that long after they are set:

<<< @/../examples/src/server/robots/actuator_command_delay.cpp#delay{cpp}

See [Command delay](../../articulated_system/DynamicsAndControl.md#command-delay).
