## raisimGymTorch

Python and C++ bindings for training RaiSim environments with PyTorch.

### Requirements

- Python 3.9 or newer, with development headers (e.g. `python3.X-dev` on Ubuntu)
- CMake 3.10 or newer
- A C++20 compiler with OpenMP support. On Linux, use GCC (`gcc` and `g++`).
  On Ubuntu, `sudo apt install build-essential` installs both compilers and
  GCC's OpenMP runtime.

RaiSim, rayrai, Eigen, and nanobind are included in the parent repository.

### Install and build

On Linux, run these commands from this directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
CC=gcc CXX=g++ python -m pip install -e . --no-build-isolation
```

This creates an optimized Release build and installs the package in editable
mode. `--no-build-isolation` makes the build use the PyTorch installation from
the active environment. Setting `CC` and `CXX` on the install command selects
GCC for this build even if your shell defaults to Clang. This avoids OpenMP
detection errors when Clang's OpenMP development files are missing.

After changing C++ code, rerun the last command with the same `CC` and `CXX`
settings to rebuild.

### Train ANYmal

`environment.training_solver_iterations` in each ANYmal `cfg.yaml` caps the
contact solver at 50 iterations per physics step during training. This includes
the depth teacher and student, and the rough-terrain training benchmark.
Reaching the cap can change trajectories. Evaluation and testing use RaiSim's
default of 150. Remove the setting to train at the same limit.

```bash
python raisimGymTorch/env/envs/rsg_anymal/runner.py --mode train
```

The runner automatically uses the optimized C++ environment, C++ return
calculation, CPU thread settings, and C++ policy evaluation.
If the C++ TorchScript evaluator is unavailable, evaluation automatically falls
back to PyTorch on CUDA when available, otherwise CPU.

The flat and rough-terrain runners initialize the actor's output layer with
gain 0.01 and zero bias. They keep PPO policy clipping, use an unclipped
value loss, and shuffle the rollout before each training epoch. With
`shuffle_batch=True`, setting `shuffle_seed` gives PPO a separate random
stream for minibatches and allows CUDA graph replay with new indices each
epoch. Loading a checkpoint replaces the initial weights.

To use another network, change `build_actor_network()` and
`build_critic_network()` in `runner.py`. If it needs a special evaluation
wrapper, also change `build_evaluation_network()`. No C++ changes are needed.

Resume from a checkpoint:

```bash
python raisimGymTorch/env/envs/rsg_anymal/runner.py \
  --mode retrain --weight /path/to/full_N.pt
```

Test a checkpoint:

```bash
python raisimGymTorch/env/envs/rsg_anymal/tester.py \
  --weight /path/to/full_N.pt
```

### Train ANYmal on rough terrain

```bash
python raisimGymTorch/env/envs/rsg_anymal_terrain/runner.py --mode train
```

All environments share a heightmap. Every 10 training iterations the runner
checks the success rate across all robots on that map and generates a new one.
At 80% success or higher, the next map moves up one level, up to level 9.
Otherwise the level stays the same. Each level uses a higher range of terrain
frequencies, height scales and step heights.

A robot succeeds if it completes the full 4-second rollout without a reset
and averages at least 0.6 on each tracking score (planar velocity and yaw
rate, before reward weights). TensorBoard logs `Terrain/level` and
`Terrain/success_rate`. Adjust the levels, thresholds and map interval under
`environment.terrain` in `cfg.yaml`.

The default `environment.height_scan: feet` gives the policy 103 observations
with 33 robot state values, 67 terrain measurements and 3 velocity commands.
Every terrain value is the base height minus the terrain elevation in meters.

![Original grid and new foot scans with forward preview, in the reset pose](raisimGymTorch/env/envs/rsg_anymal_terrain/height_scan.svg)

- Each scan follows the center of a foot's collision sphere. In LF, RF, LH,
  RH order, each foot contributes one sample directly under the foot,
  then 4 and 8 samples at radii of 0.12 and 0.34 m. Each ring starts
  forward and runs counterclockwise in the robot's heading frame.
- A 5 × 3 grid measures terrain 0.7 to 1.5 m ahead of the base
  and 0.35 m to either side. This gives the front feet extra preview at speed.

The local rings adapt [Miki et al.'s foot sampling method](https://takahiromiki.com/explainers/perceptive-locomotion/)
to the 0.1 m map resolution. The forward grid is inspired by the
[legged_gym height grid](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py#L49-L51).
Both patterns rotate with heading only.

The final three observations are the commanded body-frame forward speed
(1.0 to 3.6 m/s), lateral speed (±0.6 m/s) and yaw rate (±1 rad/s). Training
starts with a 1.8 m/s forward maximum and half the lateral and yaw limits.
These limits increase gradually while the forward minimum stays at 1.0 m/s.
Each robot samples a command at reset and every 2 seconds. Random standstill
commands are disabled by default. Use `--command 0 0 0` to test standing.
Adjust these defaults under `environment.command` in `cfg.yaml`. The reward
tracks planar velocity and yaw rate and penalizes torque.

To hold a single command for 10 seconds, run

```bash
python raisimGymTorch/env/envs/rsg_anymal_terrain/tester.py \
  --weight /path/to/full_N.pt --command 1.5 0.2 -0.4
```

Omit `--command` to sample changing targets at full range. Add `--headless`
to print measured velocities without a viewer. Keep `meanN.csv` and
`varN.csv` beside the checkpoint. The tester loads the saved terrain level.
The runner's `--mode retrain` also restores the success counts for the current
map. Checkpoints without terrain state start at level 0. Both scripts restore
the checkpoint's scan layout. Existing 71-input policies use `grid` (35 heights).
Start a new training run to learn with `feet`. Older 68-input policies lack
velocity commands and require fresh training.

With `environment.balance_steps: True` (the rough-terrain default), OpenMP
workers take worlds in descending order of the previous contact count. This
gives contact-heavy simulations a head start while keeping action, observation
and reward rows in environment order. Set it to `False` for static assignment.

### Walk on rough terrain from depth images

```bash
python raisimGymTorch/env/envs/rsg_anymal_depth/runner.py                          # teacher (PPO)
python raisimGymTorch/env/envs/rsg_anymal_depth/student.py --teacher <dir>/full_3000.pt   # depth student
python raisimGymTorch/env/envs/rsg_anymal_depth/student.py --mode test --weight <dir>/student_2000.pt
python raisimGymTorch/env/envs/rsg_anymal_depth/check.py --teacher <dir>/full_3000.pt     # sanity checks
```

A teacher learns from terrain heights around the robot; a student then learns
to act as it does from proprioception and front depth images, rendered for every
environment at once on the GPU. Every robot climbs its own curriculum on each
terrain type (rough, terraces, blocks, stairs, slopes, gaps). Depth rendering needs a rayrai with
`SensorBatchRenderer`. To build against other RaiSim / rayrai installations
than `../raisim` and `../rayrai`, set `RAISIMGYM_RAISIM_ROOT` and
`RAISIMGYM_RAYRAI_ROOT` before `pip install`.

### Benchmark

```bash
python raisimGymTorch/env/envs/rsg_anymal/benchmark_rollout.py
```

Compare rough-terrain training throughput with the configured schedule and
with static assignment, using the same seed for both runs.

```bash
python raisimGymTorch/env/envs/rsg_anymal_terrain/runner.py --benchmark 50
python raisimGymTorch/env/envs/rsg_anymal_terrain/runner.py --benchmark 50 --benchmark-static
```

Each run warms up for three iterations, then reports mean rollout time,
mean iteration time and transitions per second. Iterations include PPO and
terrain changes. Benchmark runs skip evaluation, video, checkpointing and the
TensorBoard server, and use a temporary log directory.
