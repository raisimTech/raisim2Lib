# RaisimGymTorch

## What is RaisimGymTorch?

<img src="../../rsc/docs/image/raisimGymTorch.png" alt="RaisimGymTorch overview" style="width: 600px">

RaisimGymTorch is a gym environment example for RaiSim. It comes with a
lightweight PyTorch-based RL framework, but the environments also work with
other RL frameworks. Instead of going through RaisimPy, nanobind wraps a
vectorized environment written in C++, so the parallelization happens in C++.
This improves performance significantly.

## Why RaisimGymTorch?

RaisimGymTorch is designed to collect **tens of billions of state transitions** with a single desktop machine.
Such a number of state transitions can be necessary for challenging tasks. An example of a trained policy is shown below.

<video class="doc-video" src="../../rsc/docs/image/raisimGymTorch_trainedPolicy1.mp4" loop muted playsinline preload="metadata" aria-label="trained policy 1"></video>

<video class="doc-video" src="../../rsc/docs/image/raisimGymTorch_trainedPolicy2.mp4" loop muted playsinline preload="metadata" aria-label="trained policy 2"></video>

Approximately **160 billion time steps** were used to train the above controller.
RaisimGymTorch can process about 500k time steps per second in the above environment (on a Ryzen 9 3950X) with an actuator network whose cost matches that of the physics simulation.

## Dependencies

RaiSim, rayrai, Eigen, and nanobind come with `raisim2Lib`. In addition, you need:

- Python 3.9 or newer in a conda or venv environment, CMake 3.10 or newer, and
  a C++20 compiler.
- PyTorch (<https://pytorch.org/>). To use the GPU, also install the CUDA version
  recommended by PyTorch.
- OpenMP on Linux and Windows. On macOS, OpenMP is used when available;
  otherwise RaisimGymTorch builds without it and runs the environments
  serially.
- The Python packages in `raisimGymTorch/requirements.txt`.

## How to run the example

We provide an ANYmal locomotion example. Its environments parse the ANYmal
URDF once into an `ArticulatedSystemResource` (see
[Shared resources across worlds](./WorldSystem.md#shared-resources-across-worlds)),
and each environment's World creates its own robot from it.
From the `raisimGymTorch` directory:

```bash
pip install -r requirements.txt
python setup.py develop
python raisimGymTorch/env/envs/rsg_anymal/runner.py
```

`runner.py` trains by default. Resume from a checkpoint with
`--mode retrain --weight /path/to/full_N.pt`, and replay a checkpoint with
`raisimGymTorch/env/envs/rsg_anymal/tester.py --weight /path/to/full_N.pt`.

On macOS, source the package environment before building so Python can load the
RaiSim and rayrai dynamic libraries:

```bash
cd ..
source ./raisim_env.sh
cd raisimGymTorch
python setup.py develop
```

If `../raisim` or `../rayrai` is missing, CMake downloads the matching
release package automatically, for example `macos-arm64` on Apple Silicon
(including Rosetta shells) and `macos-x86_64` on Intel when that asset is
available. Install `libomp` if you want OpenMP parallelism on macOS.

With `render: True` in `cfg.yaml`, the first environment runs a
`RaisimServer`; connect `rayrai_tcp_viewer` as described in
[Visualization](./Visualization.md) to watch it. Every `eval_every_n` updates (200 in the
shipped `cfg.yaml`), the runner saves a checkpoint and runs one evaluation
rollout.

With `record_video: True` (the default), the training process renders that
rollout itself with rayrai and saves it as `policy_<N>.mp4` next to
`full_<N>.pt` in the run's data directory; no viewer has to be connected. The
runner prints the saved path, or why the rollout was not recorded. Recording
needs `ffmpeg` on `PATH` and an OpenGL context: a desktop session works, and so
does a headless machine whose GPU driver provides EGL. The camera follows the
first articulated system in the first environment, and the video plays back in
real time (30 frames per second of simulated time). In an environment with depth
cameras (`depthCameras()`), every frame also shows the first camera's depth image
in its top-right corner, near bright and missing or beyond the far plane black, as
`student.py --depth-png` draws it. The evaluation itself runs as
fast as possible, unless a `rayrai_tcp_viewer` is connected, in which case it
runs in real time for watching.
Older RaisimUnity/Unreal visualization workflows have been replaced; see
[Legacy Integrations](./LegacyIntegrations.md) for migration notes.

### Rough terrain with a shared heightmap

`rsg_anymal_terrain` trains the same ANYmal task on fractal terrain:

```bash
python raisimGymTorch/env/envs/rsg_anymal_terrain/runner.py
```

All environments stand on one heightmap. The environment generates it as a
`HeightMapResource` (see
[Shared resources across worlds](./WorldSystem.md#shared-resources-across-worlds)),
and each environment's World adds a `HeightMap` that references the shared
height samples and collision tiles. The terrain is therefore generated and
stored once, however many environments run. The robot model is shared as in
`rsg_anymal`.

The runner calls `curriculum_callback()` once per training iteration. Every
`terrain/randomize_every_n` calls (10 in the shipped `cfg.yaml`), each
environment switches to a new shared heightmap and resets its robot onto it.
The noise frequency, height scale, and step size of each new heightmap are
drawn from the ranges in `cfg.yaml`. Terrain `k` depends only on
`terrain/seed` and `k`. The observation replaces the absolute base height of
`rsg_anymal` with a 7 x 5 grid of base heights above the terrain around the
robot, aligned with its heading. An episode also ends when the robot comes
within 1 m of the terrain edge.

### Walking on rough terrain from depth images

`rsg_anymal_depth` trains ANYmal C to follow velocity commands over rough
terrain using its front depth camera. It follows the two-stage recipe of
[Agarwal et al. 2022](https://arxiv.org/abs/2211.07638) and
[Cheng et al. 2023](https://arxiv.org/abs/2309.14341):

```bash
# 1. Teacher: PPO on proprioception and 270 terrain heights around the robot
python raisimGymTorch/env/envs/rsg_anymal_depth/runner.py
# 2. Student: proprioception and 64 x 48 depth images, trained by DAgger
python raisimGymTorch/env/envs/rsg_anymal_depth/student.py --teacher <teacher dir>/full_3000.pt
# Evaluate on every terrain level, or on one, at a fixed speed, with a video and the camera's view
python raisimGymTorch/env/envs/rsg_anymal_depth/student.py --mode test --weight <student dir>/student_2000.pt
python raisimGymTorch/env/envs/rsg_anymal_depth/student.py --mode test --weight <student dir>/student_2000.pt \
    --level 9 --command 0.8 --video level9.mp4 --depth-png level9_depth.png
# Check every observation entry, reward term, statistic, reset and depth image
python raisimGymTorch/env/envs/rsg_anymal_depth/check.py --teacher <teacher dir>/full_3000.pt
```

`runner.py`, `student.py` and `check.py` share `common.py`, which loads
`cfg.yaml`, creates environments and loads the teacher.

- **Terrain.** Every environment has its own height map with 5 cm between
  samples, drawn at each reset from a pool shared by all environments:
  `terrain/variants_per_type` terrains (one by default) of each type in
  `terrain/types`, on each of 10 levels. The teacher's maps are 128 m wide, so
  that a robot cannot walk to their edge within an episode (an episode ends 1 m
  from the edge, without a reward); reaching the edge would cut its future
  rewards short. The student's maps are 32 m wide (`student/terrain_size`): its
  depth renderer keeps about 110 MB of RAM per 32 m terrain. The types are:
  - rough noise;
  - stepped noise;
  - blocks on rough ground;
  - stairs up and stairs down;
  - rough slopes up and down;
  - gaps: flat rings separated by trenches 0.6 m deep.

  Stairs, slopes and gaps are square rings around the flat 2 m platform where
  the robots spawn. At the top level, rough terrain spans about 0.4 m, terraces
  are 22 cm and stair risers 25 cm (treads 25-35 cm), blocks are up to 26 cm
  high, slopes rise 0.45 m per meter (the lowest friction, 0.5, caps them), and
  gaps are 30 cm wide. With 5 cm samples a stair riser is about 79 degrees
  steep instead of a ramp a policy can exploit. The environments share the
  terrains, in physics (`HeightMapResource`) and in the depth renderer, which
  keeps one set of meshes per distinct terrain: about 110 MB of RAM for each
  32 m terrain, so the 80 terrains take about 9 GB during student training.
- **Curriculum.** Every environment keeps a level for each terrain type. The
  teacher starts all of them at level 0; the student, whose teacher walks every
  level already, starts them at random levels. After an episode, a robot that
  walked 4 m moves up a level on that type; one that ended less than half as
  far from its spawn point as its commands would have taken it (integrating the
  commanded velocity and turning rate, so that a robot told to walk in a circle
  is not expected to get far) moves down; one that passes the top level goes
  to a random level. So
  each kind of terrain gets harder only as the robot masters it: stairs climb
  their own levels instead of following the level a robot earned on easier
  terrain.
- **Teacher.** It tracks forward commands of 1.0 to 3.6 m/s (with up to
  0.6 m/s sideways and 1 rad/s turning), which start at half these ranges and
  approach them over training (`command/initial_scale`), with the legged_gym
  ANYmal C rough-terrain reward (penalties scaled by the 50 Hz control period;
  a step whose costs exceed its rewards counts a tenth of its sum). Above
  1 m/s, the velocity error is measured relative to the commanded speed, and
  all costs count per commanded meter rather than per second, like a cost of
  transport. With legged_gym's fixed kernel and costs per second, the costs of
  running fast exceed what tracking earns, and a policy learns that standing
  still (earning the turning reward) pays more than walking somewhat slower
  than a fast command. Scaling the tracking reward up with the speed instead
  makes a fall cheap next to running fast: such a policy runs into high stairs
  and falls rather than slow down. Style costs on top of it give a natural,
  efficient trot:
  - the mechanical power of the joints
    ([Fu et al. 2021](https://arxiv.org/abs/2111.01674));
  - hip abduction, hip flexion and knee angles away from the nominal stance;
  - base height and tilt;
  - foot slip;
  - swing feet away from 10 cm above the ground they clear (the ground below,
    the far rim of a gap, or a step just ahead), weighted by their speed;
  - the squared downward speed of the feet just before they touch down;
  - a reward for one diagonal pair of feet carrying the robot.

  All costs, the legged_gym penalties and the style costs alike, start at 20%
  of their weight and grow every iteration (`gait/initial_cost_scale`, as in
  [Hwangbo et al. 2019](https://arxiv.org/abs/1901.08652)), so that the robot
  first learns to walk at all. At full weight from the start, the costs of the
  exploring policy exceed anything walking could earn almost everywhere,
  standing still is its cheapest improvement, and training may never get past
  standing. Negative steps count a tenth of their sum rather than nothing (as
  legged_gym's `only_positive_rewards` would have it), so that the energy and
  style costs keep shaping the gait on terrain where they exceed the tracking
  reward; with nothing there, a policy learns a costly gait for hard terrain and
  uses it everywhere. Observation
  noise, random friction, pushes and an 80 Nm torque limit make it robust.
- **Student.** It sees the first 48 observation entries (proprioception and the
  command) and the front depth camera, tilted 50 degrees down (20 more than its
  mount in the URDF, `depth/tilt`) so that, standing on flat ground, every
  pixel sees the ground within the camera's 2 m range, from 0.54 m ahead of the
  base. `VectorizedEnvironment::renderDepth()` renders it for every environment at once
  on the GPU at 10 Hz
  ([Many environments](./rayrai/Sensors.md#rayrai-sensor-batch)). A
  convolutional encoder reads the depth image, and a GRU remembers the terrain
  the camera saw before it passed under the robot. The student drives the
  robots while the teacher labels every visited state; during training the
  depth images get noise, holes and missing columns. Every 100 iterations it
  saves `student_<N>.pt` and, with `record_video: True`, records 10 s of the
  student driving alone, without noise, as `student_<N>.mp4` with the depth
  image in the corner.

`check.py` recomputes what the environment reports from quantities it does
not come from, and prints one line per check (exit status 1 if any fails):

- joint velocities, the angular velocity and the vertical base velocity from the
  change of joint positions, gravity direction and base height over one physics
  step;
- the distance each episode covered, from integrating the observed velocities;
- all 18 reward terms, the total (a tenth of it when negative) and the termination penalty;
- the statistics, the command timing, resets, terminations and the curriculum
  levels of every terrain type;
- the terrain types `terrain/types` selects, written as a YAML list either way;
- the observation noise amplitudes, observation normalization, and the cost
  curriculum;
- the depth images, back-projected through the camera mounting in the URDF onto
  the scanned terrain heights;
- that runs with the same seed are identical on any number of threads.

It takes about 40 s. Without `--teacher` the robots only take random actions,
so the checks that need a walking robot are skipped.

On a 20-core CPU with an RTX 5070, the teacher trains at about 70,000 steps/s
(1024 environments), 3000 iterations in about 38 minutes, in 12 GB of RAM. The
student trains at about 20,000 steps/s (256 environments with depth images),
2000 iterations in about 10 minutes, in 13.6 GB of RAM. `common.py` binds the environment
threads to cores (`OMP_PROC_BIND`) unless the module was built against LLVM's
OpenMP runtime (Clang's libomp): beside PyTorch's libgomp, libomp would put
every environment thread on one core.

Walking straight on level 1, the student reaches 0.89, 1.43, 1.69 and 1.83 m/s
when commanded 1.0, 2.0, 3.0 and 3.6 m/s, at a cost of transport of 0.37, 0.48,
0.58 and 0.62, and falls in 1-5% of its episodes; its teacher reaches 0.87,
1.59, 2.04 and 2.10 m/s.

`student.py --mode test` reports, per level and per kind of terrain, with the
curriculum, noise and pushes off. Over all levels and the full command ranges,
the teacher falls in 11% of its 20 s episodes and the student in 13% (on its
32 m terrains, where fast robots often reach the edge before 20 s). With the
earlier, slower commands (0.5 to 1.8 m/s forward), the teacher falls in 9.5%.
Falls per level, over all terrain types:

| Level | 0 | 1-4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Teacher (terrain heights) | 0% | 2.7-5.4% | 14.9% | 8.7% | 13.8% | 24.7% | 31.8% |
| Student (depth images) | 0% | 3.5-7.1% | 12.9% | 12.9% | 21.8% | 26.4% | 30.6% |

Falls on the top level, from about 100 episodes per kind of terrain with every
environment on it (`--level 9`):

| Level 9 | Rough | Stepped | Blocks | Stairs up | Stairs down | Slope up | Slope down | Gaps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Teacher | 0% | 26% | 28% | 51% | 27% | 13% | 6% | 90% |
| Student | 1% | 30% | 33% | 48% | 22% | 15% | 4% | 75% |

The 25 cm stairs and the gaps remain the hardest: on stairs up the robots stop
after about a meter, and they step into most gaps (a 10 cm terrain scan for the
teacher; a 5 cm scan made it hesitate at gaps and fall more elsewhere). The
teacher climbs stairs up to level 4 (14 cm) and walks down to level 7 (21 cm)
without falling. With one level per robot for all kinds of terrain, the teachers
did not learn to climb stairs at all: a robot promoted on easier terrain met
stairs too high to climb and dropped back.

Trained the same way but with negative steps counting nothing
(`only_positive_rewards`) and half the energy cost, a teacher walked at a cost
of transport of 0.82 at 0.8 m/s, with a stretched stance, its front feet far
ahead and its hind legs trailing: its costs exceeded the reward in a quarter of
the steps, where they shaped nothing.

An environment renders depth images when it defines
`std::vector<raisim::DepthCamera*> depthCameras()`. The Python wrapper then
returns them from `render_depth()` as a `[num_envs, cameras, height, width]`
array. This needs a rayrai with `SensorBatchRenderer`; when building against
another RaiSim / rayrai installation than `../raisim` and `../rayrai`, set
`RAISIMGYM_RAISIM_ROOT` and `RAISIMGYM_RAYRAI_ROOT` before `pip install`.
An environment can also report values for logging, such as its curriculum
level, through `statisticNames()` and `statistics()`; the wrapper returns them
from `get_statistics()`.

## How to debug

A nanobind package, such as your environment, can be difficult to debug
because it is written in C++ but does not run as a normal executable. We
provide a debug app that wraps your environment in an executable. To build the
debug app, build your environment in the Debug configuration:

```bash
python setup.py build_ext --inplace --Debug
```

The debug executable is created next to your nanobind package
(`raisimGymTorch/raisimGymTorch/env/bin`).
If you use CLion (recommended), open the raisimGymTorch directory in CLion.
CLion adds the debug app executable automatically and provides a convenient
GUI for debugging.

You can run the debug app as:

```bash
./<environment name>_debug_app <full path to rsc directory> <full path to the cfg file>
```

or add the arguments to the CLion run configuration.

**On Windows**, make sure that you link against the Debug build of RaiSim.
Executables built with Visual Studio do not work when they link against a
library built with different runtime flags.

## How does it work?

RaisimGymTorch wraps a C++ environment (i.e., `Environment.hpp`) as a Python
library using nanobind.
When you call `python3 setup.py develop`, all environments under `raisimGymTorch/raisimGymTorch/env/envs` are compiled.
The compiled libraries are stored in `raisimGymTorch/raisimGymTorch/env/bin`.

Everything else happens in Python.
You can import your environment from your Python code.
For example, the ANYmal locomotion environment can be imported as `from raisimGymTorch.env.bin import rsg_anymal`.
Your launch file (e.g., `runner.py`) can be customized as needed.

## How to add a custom environment?

Keep the top-level `raisimGymTorch` directory beside the current flat
`raisim` and `rayrai` package directories. Its CMake project discovers
those sibling prefixes directly. After adding or copying an environment under
`raisimGymTorch/raisimGymTorch/env/envs`, rebuild with:

```bash
cd /path/to/raisim2Lib/raisimGymTorch
python setup.py develop
```

Delete the generated `build` and `raisim_gym_torch.egg-info` directories
before a clean rebuild when you change Python interpreters or build
configurations. If you want to keep several environments side by side, you may
want to rename a few items:

- Package name: set in `setup.py` (`name='raisim_gym_torch'`). This is the
  name you will find in the `site-packages` directory of your Python
  environment.
- Directory name: the name of the Python package directory inside the
  top-level `raisimGymTorch` directory. The default name is
  `raisimGymTorch`. If you change it, update the paths in the header of
  `runner.py` and in `CMakeLists.txt`.
- Module name: each directory under `raisimGymTorch/env/envs` is built into a
  nanobind module with the same name. The default is `rsg_anymal`. If you
  rename the directory, update `rsg_anymal` in `runner.py`.
- Environment class name: the Python class that the module exports for your
  `Environment.hpp`. It is set by the `ENVIRONMENT_NAME` macro in
  `raisim_gym.cpp` and defaults to `RaisimGymEnv`. If you change it, update
  the name in `runner.py`.

You can also create another conda or venv environment to avoid name conflicts.

## Code structure (if you are curious)

The `ENVIRONMENT` class defines the dynamics, reward, termination condition, and so on.
This class inherits from `RaisimGymEnv`, which adds basic functionality such as `setSimulationTimeStep`, `setControlTimeStep`, and `getObDim`.
If `RaisimGymEnv` is not general enough for you, you can also make `ENVIRONMENT` independent of `RaisimGymEnv`.

`RaisimGymEnv` is wrapped by `VectorizedEnvironment`, which parallelizes the environment using OpenMP when OpenMP is available.
You can consider it similar to `VectorEnv` in OpenAI Baselines, but RaisimGym parallelization happens in C++, which makes it orders of magnitude faster.

`raisim_gym.cpp` is a nanobind wrapper for `VectorizedEnvironment`.
It defines the interface functions.

Finally, `RaisimGymVecEnv` is a Python class that wraps a Python library created from `raisim_gym.cpp`.

## Common issues and solutions

- If Python scripts complain about a missing `libcudnn.so`, install cuDNN,
  for example with `conda install -c nvidia cudnn`.
- Video recording in `rayrai_tcp_viewer` uses `ffmpeg` from `PATH`
  (or `$RAYRAI_FFMPEG`); without it, the viewer writes a PNG sequence.

## Sensor noise seeds

Each vectorized environment assigns a distinct World sensor seed after `init()`
and before the initial `reset()`: environment index `i` uses `i + 1`.
`VectorizedEnvironment::setSeed(seed)` calls the user `setSeed(seed + i)` hook
and then assigns World seed `uint64_t(uint32_t(seed)) + i + 1`. This works even
when the derived hook does not call the base implementation. Seed assignment is
independent of OpenMP scheduling, so cloned runs with the same environment order
replay their streams. Negative user seeds use their unsigned 32-bit representation
for the World seed; ranges whose final user seed exceeds `INT_MAX` are rejected
before invoking any hooks.

Reseeding restarts sensor random streams. It preserves delivered measurements,
IMU filters and bias, and pending samples. When an episode should also restart
the IMU model, call `imu->reset()` from the environment's `reset()`
implementation.
