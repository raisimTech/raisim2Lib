"""Check that the observations, rewards, statistics, resets and depth images of rsg_anymal_depth
mean what Environment.hpp says, by recomputing each from quantities it does not come from.

    python raisimGymTorch/env/envs/rsg_anymal_depth/check.py --teacher <teacher dir>/full_N.pt
    python raisimGymTorch/env/envs/rsg_anymal_depth/check.py

In the main rollout, half of the robots follow the teacher (runner.py) and half take random
actions, with observation noise and pushes off. Among other things, the checks compare joint
velocities with the change of the joint positions, the angular velocity with the change of the
gravity direction, the base velocity integrated over each episode with the distance the
environment reports, every reward term with its formula, and the depth images with the terrain
heights of the scan. Without --teacher, every robot takes random actions and the checks that need a
walking robot are skipped. Prints one line per check and exits with status 1 if any fails.
"""
import argparse
import copy
import io
import os
import sys
import xml.etree.ElementTree as ET

from common import HOME_PATH, activation, cfg, iteration, make_env as make_configured_env  # first: sets OMP_*
import numpy as np
import torch
from ruamel.yaml import YAML

import raisimGymTorch.algo.ppo.module as ppo_module
from raisimGymTorch.env.RaisimGymVecEnv import RaisimGymVecEnv as VecEnv
from raisimGymTorch.env.bin import rsg_anymal_depth

parser = argparse.ArgumentParser()
parser.add_argument('--teacher', default='', help='teacher checkpoint (full_N.pt from runner.py)')
parser.add_argument('--num-envs', type=int, default=128, help='environments of the main rollout')
parser.add_argument('--steps', type=int, default=1100, help='control steps of the main rollout')
parser.add_argument('--seed', type=int, default=7)
args = parser.parse_args()

env_cfg = cfg['environment']
dt = env_cfg['control_dt']
depth_cfg = env_cfg['depth']

# What Environment.hpp defines, restated here so that the checks do not reuse its code.
GRAVITY, LINEAR, ANGULAR, COMMAND = slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12)
SCAN_X, SCAN_Y, SCAN_SPACING, SCAN_BACK = 18, 15, 0.1, -0.5
JOINT_POSITION, JOINT_VELOCITY, ACTION = slice(12, 24), slice(24, 36), slice(36, 48)
SCAN = slice(48, 48 + SCAN_X * SCAN_Y)
OBSERVATION_DIM, ACTION_DIM = SCAN.stop, 12
HIPS = [12, 15, 18, 21]
HIP_FLEXION_AND_KNEES = [13, 14, 16, 17, 19, 20, 22, 23]
BELOW_BASE = SCAN.start + round(-SCAN_BACK / SCAN_SPACING) * SCAN_Y + SCAN_Y // 2  # the scan point at the base
SCAN_OFFSET = 0.5         # subtracted from the base height above each scan point (m)
SPAWN_HEIGHT = 0.56       # base height above the highest foot position at a reset (m)
ACTION_CLIP = 5.
MAX_TILT = 0.4            # smallest gravity z of a robot that has not fallen
COMMAND_STEPS = round(10. / dt)
LEVEL_UP_DISTANCE = 4.
EDGE_MARGIN = 1.
SPAWN_RANGE = 0.5         # spawn points are uniform in [-0.5, 0.5] m on both axes, on the flat platform
# Depth images are rendered on the student's terrains: the renderer cannot hold the teacher's large ones.
TERRAIN_SIZE = cfg['student']['terrain_size']
TERMINAL_REWARD = -2.
NEGATIVE_REWARD_SCALE = 0.1  # a step whose terms sum below zero counts this much of the sum
COST_CURRICULUM_RATE = 0.997
NOISE = {'gravity': (GRAVITY, 0.05), 'linear velocity': (LINEAR, 0.1), 'angular velocity': (ANGULAR, 0.2),
         'joint position': (JOINT_POSITION, 0.01), 'joint velocity': (JOINT_VELOCITY, 1.5), 'scan': (SCAN, 0.05)}
SENSOR_LINK = 'depth_camera_front_camera_parent'
SENSOR_ORIGIN = np.array([0., -0.03, 0.019])  # the depth sensor in SENSOR_LINK (robotUrdf())
STATISTICS = ['terrainLevel', 'commandSpeed', 'forwardSpeed', 'episodeLevel', 'episodeDistance', 'episodeFell',
              'episodeTerrain', 'power', 'baseHeight', 'hipSplay', 'footSlip', 'swingHeight', 'touchdownSpeed']
TERRAIN_TYPE_COUNT = len(env_cfg['terrain']['types'])
ST = {name: i for i, name in enumerate(STATISTICS)}

failures, skipped = [], []


def report(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name:<34s} {detail}", flush=True)
    if not ok:
        failures.append(name)


def skip(name, reason):
    print(f"SKIP  {name:<34s} {reason}", flush=True)
    skipped.append(name)


def make_env(num_envs, seed, changes):
    """An environment from cfg.yaml without observation noise or pushes, with `changes` applied
    ('terrain/curriculum': False changes cfg['terrain']['curriculum'])."""
    env = make_configured_env({'num_envs': num_envs, 'observation_noise': 0., 'push_interval': 0.,
                               'terrain/size': TERRAIN_SIZE, **changes}, seed)
    # Mean 0 and variance 1 leave observe()'s output unscaled (1 + 1e-8 rounds to 1 in float).
    env.wrapper.setObStatistics(np.zeros(env.num_obs, np.float32), np.ones(env.num_obs, np.float32), 0.)
    return env


class Teacher:
    def __init__(self, path):
        checkpoint = torch.load(path, map_location='cpu')
        network = ppo_module.MLP(list(checkpoint.get('policy_net', cfg['teacher']['policy_net'])), activation,
                                 OBSERVATION_DIM, ACTION_DIM)
        network.load_state_dict(checkpoint['actor_architecture_state_dict'])
        self.network = network.architecture.eval()
        directory, n = os.path.dirname(path), iteration(path)
        self.mean = np.loadtxt(f'{directory}/mean{n}.csv', dtype=np.float32)
        self.std = np.sqrt(np.loadtxt(f'{directory}/var{n}.csv', dtype=np.float32) + 1e-8)

    def __call__(self, obs):
        with torch.inference_mode():
            return self.network(torch.from_numpy((obs - self.mean) / self.std)).numpy()


class RandomActions:
    """Smoothly varying random actions, a few of them beyond the action clip."""

    def __init__(self, num_envs, seed, smoothing=0.8, scale=0.8):
        self.rng = np.random.default_rng(seed)
        self.action = np.zeros((num_envs, ACTION_DIM))
        self.smoothing, self.scale = smoothing, scale

    def __call__(self):
        self.action = self.smoothing * self.action + self.rng.normal(0., self.scale, self.action.shape)
        spikes = self.rng.random(self.action.shape) < 0.02
        self.action[spikes] = self.rng.uniform(-8., 8., np.count_nonzero(spikes))
        return self.action.astype(np.float32)


def rollout(env, steps, policy, depth_every=0):
    """Observations and statistics before and after every step, with what the step returned.
    O[t] and S[t] precede step t; depth[t] is rendered in the state of O[t]."""
    n = env.num_envs
    run = {'O': np.zeros((steps + 1, n, env.num_obs), np.float32),
           'S': np.zeros((steps + 1, n, len(env.get_statistic_names())), np.float32),
           'A': np.zeros((steps, n, env.num_acts), np.float32),
           'R': np.zeros((steps, n), np.float32),
           'D': np.zeros((steps, n), bool),
           'I': np.zeros((steps, n, len(env.get_reward_names())), np.float32),
           'reward_names': list(env.get_reward_names()),
           'depth': {}}
    run['O'][0] = env.observe(False)
    run['S'][0] = env.get_statistics()
    for t in range(steps):
        if depth_every and t % depth_every == 0:
            run['depth'][t] = env.render_depth()[:, 0].copy()
        run['A'][t] = policy(run['O'][t])
        run['R'][t], run['D'][t] = env.step(run['A'][t])
        run['I'][t] = env.get_reward_info()
        run['O'][t + 1] = env.observe(False)
        run['S'][t + 1] = env.get_statistics()
    since = np.zeros((steps + 1, n), np.int64)  # steps already taken in the episode of O[t]
    for t in range(steps):
        since[t + 1] = np.where(run['D'][t], 0, since[t] + 1)
    run['since'] = since
    return run


def heading_frame(g):
    """Rotations from the base frame to the frame that turns with the base heading only, from the
    gravity direction in the base frame (the third row of the base orientation)."""
    g = g / np.linalg.norm(g, axis=-1, keepdims=True)
    side = np.stack([np.zeros_like(g[..., 0]), g[..., 2], -g[..., 1]], -1)
    side /= np.linalg.norm(side, axis=-1, keepdims=True)
    return np.stack([np.cross(side, g), side, g], -2)


def rotate2(angle, v):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


def relative_rms(error, signal):
    return float(np.sqrt(np.mean(error ** 2) / np.mean(signal ** 2)))


def check_layout(env):
    report('dimensions', env.num_obs == OBSERVATION_DIM and env.num_acts == ACTION_DIM,
           f'observation {env.num_obs} (48 proprioceptive + {SCAN_X * SCAN_Y} scan), action {env.num_acts}')
    shape = (1, depth_cfg['height'], depth_cfg['width'])
    report('depth image shape', tuple(env.depth_shape) == shape, f'{tuple(env.depth_shape)}, configured {shape}')
    names = list(env.get_reward_names())
    report('reward names', sorted(names) == sorted(env_cfg['reward'].keys()), ', '.join(names))
    report('statistic names', list(env.get_statistic_names()) == STATISTICS, ', '.join(env.get_statistic_names()))


def check_finite(run, label):
    arrays = [run['O'], run['S'], run['R'], run['I']] + list(run['depth'].values())
    bad = sum(int(np.count_nonzero(~np.isfinite(a))) for a in arrays)
    report(f'finite values ({label})', bad == 0, f'{bad} non-finite entries in observations, statistics, '
           f'rewards, reward terms and depth images')


def check_resets(run):
    O, D = run['O'], run['D']
    rows = np.concatenate([O[0], O[1:][D]])
    up = np.zeros_like(rows[:, GRAVITY])
    up[:, 2] = 1.
    zero = np.concatenate([rows[:, LINEAR], rows[:, ANGULAR], rows[:, JOINT_POSITION],
                           rows[:, JOINT_VELOCITY], rows[:, ACTION]], 1)
    below = rows[:, BELOW_BASE]
    spawn_clearance = SPAWN_HEIGHT - SCAN_OFFSET
    report('reset observations',
           np.abs(rows[:, GRAVITY] - up).max() < 1e-6 and np.abs(zero).max() == 0. and
           np.abs(below - spawn_clearance).max() < 1e-4,
           f'{len(rows)} resets: upright, at rest, nominal joints, no action; base {below.min() + SCAN_OFFSET:.3f}-'
           f'{below.max() + SCAN_OFFSET:.3f} m above the flat spawn platform (spawned {SPAWN_HEIGHT} m above it)')


def check_gravity_and_commands(run):
    O, D, since = run['O'], run['D'], run['since']
    norm = np.linalg.norm(O[..., GRAVITY], axis=-1)
    report('gravity is a unit vector', np.abs(norm - 1.).max() < 1e-5, f'largest |norm - 1| {np.abs(norm - 1.).max():.1e}')
    alive = ~D
    tilt = O[1:][alive][:, 2]
    report('robots that continue are upright', tilt.min() >= MAX_TILT,
           f'smallest gravity z after a step that did not end the episode {tilt.min():.3f} (falls below {MAX_TILT})')

    command = O[..., COMMAND]
    c = env_cfg['command']
    # Without curriculum updates, commands are drawn from the configured ranges times initial_scale.
    scale = c['initial_scale']
    low, high = scale * c['min_forward'], scale * c['forward']
    lateral, yaw = scale * c['lateral'], scale * c['yaw_rate']
    inside = ((command[..., 0] >= low - 1e-6) & (command[..., 0] <= high + 1e-6) &
              (np.abs(command[..., 1]) <= lateral + 1e-6) & (np.abs(command[..., 2]) <= yaw + 1e-6))
    filled = (command[..., 0].min() < low + 0.05 * (high - low) and command[..., 0].max() > high - 0.05 * (high - low)
              and np.abs(command[..., 1]).max() > 0.95 * lateral and np.abs(command[..., 2]).max() > 0.95 * yaw)
    report('commands within the configured range', inside.all() and filled,
           f"forward {command[..., 0].min():.3f}-{command[..., 0].max():.3f} ({low:.2f}-{high:.2f}), "
           f"lateral {command[..., 1].min():.3f}-{command[..., 1].max():.3f} (+-{lateral:.2f}), "
           f"yaw rate {command[..., 2].min():.3f}-{command[..., 2].max():.3f} (+-{yaw:.2f}): the configured ranges "
           f"times initial_scale {scale}, nearly filled")

    changed = np.any(command[1:] != command[:-1], axis=-1) & alive
    k = since[:-1] + 1  # episode steps after the step
    resample = k % COMMAND_STEPS == 0
    unexpected = int(np.count_nonzero(changed & ~resample))
    into = np.nonzero(alive & (k == COMMAND_STEPS))
    missed = int(np.count_nonzero(~changed[into]))
    report('commands change every 10 s only', unexpected == 0 and missed == 0,
           f'{unexpected} changes within a 10 s period; {len(into[0]) - missed} of {len(into[0])} episodes that '
           f'reached 10 s got a new command')


def check_action_echo(run):
    O, A, D = run['O'], run['A'], run['D']
    clipped = np.clip(A, -ACTION_CLIP, ACTION_CLIP)
    echoed = np.where(D[..., None], 0., clipped)
    error = np.abs(O[1:, :, ACTION] - echoed)
    beyond = np.count_nonzero(np.abs(A) > ACTION_CLIP)
    report('previous action', np.all(error <= 1e-6 * np.abs(echoed)) and beyond > 0,
           f'equals the action clipped to +-{ACTION_CLIP} ({beyond} entries were beyond it), 0 after a reset')


def rotate(v, rotation_vector):
    angle = np.linalg.norm(rotation_vector, axis=-1, keepdims=True)
    axis = rotation_vector / np.maximum(angle, 1e-12)
    return (v * np.cos(angle) + np.cross(axis, v) * np.sin(angle) +
            axis * np.sum(axis * v, -1, keepdims=True) * (1. - np.cos(angle)))


def check_kinematics(env, steps, seed):
    """With one physics step per control step, semi-implicit Euler makes the observations exact
    differences of each other: q1 = q0 + dt qd1 for the joints, g0 = Exp(dt w1) g1 for the gravity
    direction and the base angular velocity in the base frame, and z1 = z0 + dt (g1 . v1) for the
    base height, where the terrain below the base is flat."""
    step = env_cfg['simulation_dt']
    actions = RandomActions(env.num_envs, seed, smoothing=0.98, scale=0.3)
    run = rollout(env, steps, lambda obs: actions())
    alive = ~run['D']
    o0, o1 = run['O'][:-1][alive].astype(np.float64), run['O'][1:][alive].astype(np.float64)
    difference = (o1[:, JOINT_POSITION] - o0[:, JOINT_POSITION]) / step
    error = relative_rms(difference - o1[:, JOINT_VELOCITY], difference)
    negated = relative_rms(difference + o1[:, JOINT_VELOCITY], difference)
    report('joint velocity', error < 1e-4,
           f'relative RMS difference from the change of joint positions {error:.1e} (negated: {negated:.2f})')

    g0, g1, w1 = o0[:, GRAVITY], o1[:, GRAVITY], o1[:, ANGULAR]
    error = relative_rms(rotate(g1, step * w1) - g0, g1 - g0)
    negated = relative_rms(rotate(g1, -step * w1) - g0, g1 - g0)
    report('angular velocity', error < 1e-4,
           f'relative RMS difference from the rotation of the gravity direction {error:.1e} (negated: {negated:.2f})')

    rise = o1[:, BELOW_BASE] - o0[:, BELOW_BASE]
    predicted = step * np.sum(g1 * o1[:, LINEAR], -1)
    measurable = np.abs(predicted) > 1e-5
    error = np.abs(rise - predicted)[measurable] / np.abs(predicted[measurable])
    negated = np.abs(rise + predicted)[measurable] / np.abs(predicted[measurable])
    report('linear velocity (vertical)', np.median(error) < 0.01 and np.median(negated) > 1.,
           f'base rise over each step differs from dt (g . v) by {np.median(error):.1e} (median, relative; '
           f'negated: {np.median(negated):.2f}) on level 0; the integrated-velocity check covers horizontal motion')


def check_statistics(run):
    O, S, D = run['O'], run['S'], run['D']
    alive = ~D
    levels = env_cfg['terrain']['levels']
    level = S[..., ST['terrainLevel']]
    ok = (np.all(level == np.round(level)) and level.min() >= 0 and level.max() <= levels - 1 and
          np.all(np.isin(S[..., ST['episodeFell']], [0., 1.])) and S[..., ST['power']].min() >= 0. and
          np.all(np.isin(S[..., ST['episodeTerrain']], np.arange(-1, TERRAIN_TYPE_COUNT))) and
          S[..., ST['footSlip']].min() >= 0. and S[..., ST['hipSplay']].min() >= 0. and
          S[..., ST['swingHeight']].min() >= 0. and S[..., ST['swingHeight']].max() < 1.5 and
          S[..., ST['touchdownSpeed']].min() >= 0.)
    report('statistic ranges', ok, f'levels {int(level.min())}-{int(level.max())} of 0-{levels - 1}, '
           f'episodeFell 0 or 1, episodeTerrain one of {TERRAIN_TYPE_COUNT} types, power, foot slip, hip splay and '
           f'touchdown speed non-negative, swing height {S[..., ST["swingHeight"]].max():.2f} m at most')

    after, stats = O[1:], S[1:]
    forward = np.abs(stats[..., ST['forwardSpeed']] - after[..., LINEAR.start]).max()
    command = np.abs(stats[..., ST['commandSpeed']] - np.linalg.norm(after[..., COMMAND.start:COMMAND.start + 2], axis=-1)).max()
    splay = np.abs(stats[..., ST['hipSplay']] - np.abs(after[..., HIPS]).mean(-1))[alive].max()
    below = after[..., BELOW_BASE][alive]
    unclamped = np.abs(below) < 0.999
    height = np.abs(stats[..., ST['baseHeight']][alive][unclamped] - (below[unclamped] + SCAN_OFFSET)).max()
    report('statistics match observations', max(forward, command, splay, height) < 2e-5,
           f'largest differences: forwardSpeed {forward:.1e}, commandSpeed {command:.1e}, hipSplay {splay:.1e}, '
           f'baseHeight vs the scan point below the base {height:.1e}')


def check_rewards(run, cost_scale, label):
    O, S, A, R, D, I, since = run['O'], run['S'], run['A'], run['R'], run['D'], run['I'], run['since']
    names = run['reward_names']
    coeff = {name: float(env_cfg['reward'][name]['coeff']) for name in names}
    term = {name: I[..., i] for i, name in enumerate(names)}
    alive = ~D
    o, p = O[1:], O[:-1]
    previous_action = np.concatenate([np.zeros_like(A[:1]), A[:-1]])
    previous_action = np.where(since[:-1, :, None] > 0, previous_action, 0.)
    power = S[1:, :, ST['power']]
    height = S[1:, :, ST['baseHeight']]
    slip_statistic = S[1:, :, ST['footSlip']]
    speed_scale = np.maximum(1., np.linalg.norm(o[..., 9:11], axis=-1))
    k = cost_scale / speed_scale  # costs count per commanded meter above 1 m/s
    exact = {
        'trackLinearVelocity': np.exp(-np.sum((o[..., 9:11] - o[..., 3:5]) ** 2, -1) /
                                      (0.25 * speed_scale ** 2)) * dt,
        'trackYawRate': np.exp(-(o[..., 11] - o[..., 8]) ** 2 / 0.25) * dt,
        'verticalVelocity': k * o[..., 5] ** 2 * dt,
        'rollPitchRate': k * np.sum(o[..., 6:8] ** 2, -1) * dt,
        'jointAcceleration': k * np.sum(((o[..., JOINT_VELOCITY] - p[..., JOINT_VELOCITY]) / dt) ** 2, -1) * dt,
        'actionRate': k * np.sum((A - previous_action) ** 2, -1) * dt,
        'orientation': k * np.sum(o[..., 0:2] ** 2, -1) * dt,
        'energy': k * power * dt,
        'hipDeviation': k * np.sum(o[..., HIPS] ** 2, -1) * dt,
        'posture': k * np.sum(o[..., HIP_FLEXION_AND_KNEES] ** 2, -1) * dt,
        'baseHeight': k * (height - env_cfg['gait']['base_height']) ** 2 * dt,
    }
    worst = {}
    for name, value in exact.items():
        expected = coeff[name] * value[alive]
        error = np.abs(term[name][alive] - expected)
        worst[name] = float((error / (np.abs(expected) + 1e-6)).max())
        ok = np.all(error <= 1e-4 * np.abs(expected) + 1e-8)
        if not ok:
            report(f'reward {name} ({label})', False, f'largest relative error {worst[name]:.1e}')
    report(f'reward formulas ({label})', all(w < 1e-3 for w in worst.values()),
           f'{len(exact)} terms recomputed from the observations and statistics, largest relative error '
           f'{max(worst.values()):.1e} ({max(worst, key=worst.get)})')

    structural = []
    torque_limit = env_cfg['torque_limit']
    torque = term['torque'][alive] / (coeff['torque'] * k[alive] * dt)  # squared joint torque norm
    speed = np.sum(o[..., JOINT_VELOCITY] ** 2, -1)[alive]
    moving = speed > 1e-4
    bound = power[alive][moving] ** 2 / speed[moving]  # Cauchy-Schwarz: |tau|^2 >= power^2 / |qd|^2
    structural.append(('torque', np.all(torque[moving] >= bound * (1. - 1e-4) - 1e-6) and
                       torque.max() <= ACTION_DIM * torque_limit ** 2 * (1. + 1e-5),
                       f'squared torque between power^2/|qd|^2 and 12 x {torque_limit}^2'))
    thigh = term['thighContact'][alive] / (coeff['thighContact'] * k[alive] * dt)
    structural.append(('thighContact', np.all(np.abs(thigh - np.round(thigh)) < 1e-3) and thigh.min() > -1e-3,
                       f'contact counts, up to {int(np.round(thigh.max()))}'))
    trot = term['trot'][alive] / (coeff['trot'] * dt)
    structural.append(('trot', np.all(np.isin(np.round(trot, 4), [0., 1.])),
                       f'0 or 1, 1 in {np.mean(trot > 0.5):.0%} of the steps'))
    slip = term['footSlip'][alive] / (coeff['footSlip'] * k[alive] * dt)  # summed squared foot speed
    statistic = slip_statistic[alive]
    sliding = statistic > 1e-3
    feet = slip[sliding] / statistic[sliding] ** 2  # the statistic is sqrt(slip / feet in contact)
    structural.append(('footSlip', np.all(np.abs(feet - np.round(feet)) < 1e-2) and
                       np.all((np.round(feet) >= 1) & (np.round(feet) <= 4)) and np.all(slip[~sliding] < 1e-5),
                       'the footSlip statistic squared times 1-4 feet in contact'))
    air = term['footAirTime'][alive] / (coeff['footAirTime'] * dt)
    target = env_cfg['gait']['air_time']
    longest = (since[:-1][alive] + 1) * dt
    structural.append(('footAirTime', np.all(air >= 4. * (dt - target) - 1e-5) and
                       np.all(air <= 4. * np.maximum(longest - target, 0.) + 1e-5),
                       f'swing times minus {target} s, within the episode time'))
    clearance = term['footClearance'][alive] / (coeff['footClearance'] * k[alive] * dt)
    all_feet = np.zeros_like(sliding)
    all_feet[sliding] = np.round(feet) == 4  # every foot in contact: no swing foot to count
    structural.append(('footClearance', clearance.min() >= 0. and np.count_nonzero(all_feet) > 0 and
                       np.all(clearance[all_feet] == 0.) and np.any(clearance > 0.),
                       f'non-negative, 0 in all {np.count_nonzero(all_feet)} steps with 4 sliding feet in contact'))
    impact = term['footImpact'][alive] / (coeff['footImpact'] * k[alive] * dt)  # summed squared touchdown speeds
    # footAirTime is non-zero exactly on the steps with a touchdown while the command moves the robot
    # (a landing could sum to exactly 0 only with an air time target of a whole number of steps / 4).
    moving = S[1:, :, ST['commandSpeed']][alive] >= 0.1
    touchdown = air != 0.
    # The statistic averages the 4 feet's latest touchdown speeds, so a rise of r / 4 needs touchdown
    # speeds summing to r at least, and squared speeds summing to r^2 / 4.
    rise = 4. * (S[1:, :, ST['touchdownSpeed']] - S[:-1, :, ST['touchdownSpeed']])[alive]
    rising = rise > 1e-4
    structural.append(('footImpact', impact.min() >= 0. and np.all(impact[moving & ~touchdown] == 0.) and
                       np.all(impact[rising] >= 0.25 * rise[rising] ** 2 * (1. - 1e-4)),
                       f'only on touchdown steps, at least (rise of the touchdownSpeed statistic x 4)^2 / 4 on '
                       f'the {np.count_nonzero(rising)} steps that raise it, non-zero in {np.mean(impact > 0.):.0%} '
                       f'of the steps'))
    report(f'reward terms ({label})', all(ok for _, ok, _ in structural),
           '; '.join(f'{name}: {detail}' + ('' if ok else ' FAILED') for name, ok, detail in structural))

    covered = set(exact) | {name for name, _, _ in structural}
    report(f'every reward term checked ({label})', covered == set(names),
           'unchecked: ' + (', '.join(sorted(set(names) - covered)) or 'none'))

    fell = (S[1:, :, ST['episodeFell']] > 0.5) & D
    total = I.astype(np.float64).sum(-1)
    expected = np.where(total > 0., total, NEGATIVE_REWARD_SCALE * total) + np.where(fell, TERMINAL_REWARD, 0.)
    error = np.abs(R - expected).max()
    report(f'total reward ({label})', error < 1e-5,
           f'sum of terms ({NEGATIVE_REWARD_SCALE} of it if negative) + {TERMINAL_REWARD} for a fall, '
           f'largest difference {error:.1e}')


def check_episodes(run):
    O, S, D, since = run['O'], run['S'], run['D'], run['since']
    terrain = env_cfg['terrain']
    max_steps = round(env_cfg['max_time'] / dt)
    edge_distance = 0.5 * TERRAIN_SIZE - EDGE_MARGIN - SPAWN_RANGE * np.sqrt(2.)
    t, i = np.nonzero(D)
    length = since[t, i] + 1
    fell = S[t + 1, i, ST['episodeFell']] > 0.5
    distance = S[t + 1, i, ST['episodeDistance']]
    timeout = length == max_steps
    edge = ~fell & ~timeout & (distance > edge_distance)
    explained = fell | timeout | edge
    report('episode ends', explained.all() and since.max() <= max_steps,
           f'{len(t)} episodes: {np.count_nonzero(fell)} falls, {np.count_nonzero(timeout & ~fell)} at '
           f"{env_cfg['max_time']} s, {np.count_nonzero(edge)} at the terrain edge (>{edge_distance:.1f} m walked), "
           f'{np.count_nonzero(~explained)} unexplained; longest {length.max() if len(length) else 0} steps')

    old = S[t, i, ST['terrainLevel']]
    level_ok = np.all(S[t + 1, i, ST['episodeLevel']] == old)
    # How far the commands alone would have taken each robot: a robot follows the command observed
    # before a step during that step, turning at its yaw rate.
    yaw, position = np.zeros(O.shape[1]), np.zeros((O.shape[1], 2))
    reach = np.zeros(D.shape)
    for step in range(len(D)):
        command = O[step, :, COMMAND].astype(np.float64)
        yaw += command[:, 2] * dt
        position += dt * rotate2(yaw, command[:, :2])
        reach[step] = np.linalg.norm(position, axis=-1)
        yaw[D[step]], position[D[step]] = 0., 0.
    commanded = reach[t, i]
    up = distance > LEVEL_UP_DISTANCE
    down = ~up & (distance < 0.5 * commanded) & (old > 0)
    expected = np.where(up, old + 1, np.where(down, old - 1, old))
    wraps = up & (old + 1 >= terrain['levels'])
    borderline = (np.abs(distance - LEVEL_UP_DISTANCE) < 1e-4) | (np.abs(distance - 0.5 * commanded) < 1e-4)
    judged = ~borderline
    # Each environment keeps a level per terrain type: its next episode on the same type starts there.
    kind = S[t + 1, i, ST['episodeTerrain']]
    previous, compared, wrong = {}, 0, 0
    for e in np.lexsort((t, i)):
        key = (i[e], kind[e])
        if key in previous and previous[key] is not None:
            compared += 1
            wrong += int(old[e] != previous[key])
        previous[key] = expected[e] if judged[e] and not wraps[e] else None
    unchanged = np.all(S[1:, :, ST['terrainLevel']][~D] == S[:-1, :, ST['terrainLevel']][~D])
    report('terrain curriculum', level_ok and unchanged and compared > 0 and wrong == 0 and terrain['curriculum'],
           f'{np.count_nonzero(up & judged)} up, {np.count_nonzero(down & judged)} down, '
           f'{np.count_nonzero(wraps & judged)} from the top level to a random one; {compared} later episodes on '
           f'the same terrain type, {wrong} at a wrong level; levels change only at resets')


def check_distance(run, envs):
    """Integrate the heading (yaw rate = w . g) and the horizontal base velocity of every episode,
    and compare the distance from the spawn point with the episodeDistance statistic. Integration
    errors grow with the path walked, so they are relative to its length (a robot told to turn may
    walk far and end near its spawn point)."""
    O, S, D = run['O'][:, envs], run['S'][:, envs], run['D'][:, envs]
    gravity = O[..., GRAVITY]
    velocity = np.einsum('tnij,tnj->tni', heading_frame(gravity), O[..., LINEAR])[..., :2]
    yaw_rate = np.sum(O[..., ANGULAR] * gravity, -1) / np.linalg.norm(gravity, axis=-1)
    speed = np.linalg.norm(velocity, axis=-1)
    n = len(envs)
    heading, position, path = np.zeros(n), np.zeros((n, 2)), np.zeros(n)
    estimates, reported, paths = [], [], []
    for t in range(len(D)):
        done = D[t]
        if done.any():
            final = position[done] + dt * rotate2(heading[done], velocity[t, done])
            estimates.extend(np.linalg.norm(final, axis=-1))
            reported.extend(S[t + 1, done, ST['episodeDistance']])
            paths.extend(path[done] + dt * speed[t, done])
        next_heading = heading + 0.5 * dt * (yaw_rate[t] + yaw_rate[t + 1])
        position += 0.5 * dt * (rotate2(heading, velocity[t]) + rotate2(next_heading, velocity[t + 1]))
        path += 0.5 * dt * (speed[t] + speed[t + 1])
        heading = np.where(done, 0., next_heading)
        position[done] = 0.
        path[done] = 0.
    estimates, reported, paths = np.array(estimates), np.array(reported), np.array(paths)
    walked = reported > 1.
    if not walked.any():
        report('integrated velocity (teacher)', False, 'no finished episode walked more than 1 m')
        return
    error = np.abs(estimates[walked] - reported[walked]) / np.maximum(paths[walked], reported[walked])
    report('integrated velocity (teacher)', np.median(error) < 0.01 and np.percentile(error, 90) < 0.05,
           f'{np.count_nonzero(walked)} episodes ending 1.0-{reported[walked].max():.1f} m from their spawn points '
           f'after paths of {paths[walked].min():.1f}-{paths[walked].max():.1f} m: the integrated distance '
           f'differs by {np.median(error):.1%} (median), {np.percentile(error, 90):.1%} (90th percentile), '
           f'{error.max():.1%} (largest) of the path')


def depth_sensor_pose():
    """Position and orientation of the depth sensor in the base frame, from the URDF."""
    def rpy_matrix(roll, pitch, yaw):
        cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
        return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @
                np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))

    root = ET.parse(HOME_PATH + '/rsc/anymal_c/urdf/anymal.urdf').getroot()
    joints = {joint.find('child').get('link'): joint for joint in root.findall('joint')}
    position, rotation = SENSOR_ORIGIN.copy(), rpy_matrix(0., depth_cfg['tilt'], 0.)  # robotUrdf() tilts it
    link = SENSOR_LINK
    while link in joints:
        origin = joints[link].find('origin')
        xyz = np.array([float(v) for v in origin.get('xyz', '0 0 0').split()])
        turn = rpy_matrix(*[float(v) for v in origin.get('rpy', '0 0 0').split()])
        position, rotation = xyz + turn @ position, turn @ rotation
        link = joints[link].find('parent').get('link')
    return position, rotation, link


def check_depth(run, teacher_envs):
    depth_all = run['depth']
    if not depth_all:
        skip('depth images', 'none rendered')
        return
    near, far = depth_cfg['near'], depth_cfg['far']
    values = np.concatenate([d.ravel() for d in depth_all.values()])
    hits = values[values != 0.]
    report('depth values', hits.min() >= near - 1e-4 and hits.max() <= far + 1e-4,
           f'{len(hits) / len(values):.0%} of the pixels hit something, at {hits.min():.3f}-{hits.max():.3f} m '
           f'(clip {near}-{far}); misses are 0')

    position, rotation, root = depth_sensor_pose()
    height, width = depth_cfg['height'], depth_cfg['width']
    h_ref = 2. * np.tan(0.5 * depth_cfg['horizontal_fov'])
    v_ref = h_ref * height / width
    rays = np.stack(np.broadcast_arrays(
        1., -h_ref * (np.arange(width) + 0.5)[None, :] / width + 0.5 * h_ref,
        -v_ref * (np.arange(height) + 0.5)[:, None] / height + 0.5 * v_ref), -1)

    def errors(depth, obs, unit_rays=False, mirror_scan=False):
        """Height of each depth point above the terrain the scan describes there (m)."""
        directions = rays / np.linalg.norm(rays, axis=-1, keepdims=True) if unit_rays else rays
        points = position + (depth[..., None] * directions) @ rotation.T
        points = np.einsum('nij,nhwj->nhwi', heading_frame(obs[:, GRAVITY]), points)
        fx = (points[..., 0] - SCAN_BACK) / SCAN_SPACING
        fy = points[..., 1] / SCAN_SPACING + SCAN_Y // 2
        inside = (depth > 0.) & (fx >= 0.) & (fx <= SCAN_X - 1) & (fy >= 0.) & (fy <= SCAN_Y - 1)
        scan = obs[:, SCAN].reshape(-1, SCAN_X, SCAN_Y)
        if mirror_scan:
            scan = scan[:, :, ::-1]
        ix = np.clip(np.floor(fx).astype(int), 0, SCAN_X - 2)
        iy = np.clip(np.floor(fy).astype(int), 0, SCAN_Y - 2)
        wx, wy = fx - ix, fy - iy
        env = np.arange(len(obs))[:, None, None]
        corners = [scan[env, ix + a, iy + b] for a in (0, 1) for b in (0, 1)]
        clamped = np.any([np.abs(c) > 0.999 for c in corners], axis=0)
        below = ((1 - wx) * (1 - wy) * corners[0] + (1 - wx) * wy * corners[1] +
                 wx * (1 - wy) * corners[2] + wx * wy * corners[3])
        terrain = -(below + SCAN_OFFSET)
        return (points[..., 2] - terrain)[inside & ~clamped]

    models = {'as specified': [], 'mirrored left-right': [], 'mirrored up-down': [], 'depth along the ray': [],
              'scan mirrored left-right': []}
    for t, depth in depth_all.items():
        obs = run['O'][t]
        envs = teacher_envs if teacher_envs is not None else np.arange(len(obs))
        envs = envs[obs[envs, GRAVITY.start + 2] > 0.9]
        if len(envs) == 0:
            continue
        d, o = depth[envs], obs[envs]
        models['as specified'].append(errors(d, o))
        models['mirrored left-right'].append(errors(d[:, :, ::-1], o))
        models['mirrored up-down'].append(errors(d[:, ::-1, :], o))
        models['depth along the ray'].append(errors(d, o, unit_rays=True))
        models['scan mirrored left-right'].append(errors(d, o, mirror_scan=True))
    # Capped, so that the robot's own legs in view do not dominate.
    distance = {name: float(np.minimum(np.abs(np.concatenate(e)), 0.1).mean()) for name, e in models.items()}
    points = sum(len(e) for e in models['as specified'])
    true_error = distance.pop('as specified')
    alternatives = ', '.join(f'{name} {value * 100:.2f} cm' for name, value in distance.items())
    # Robots taking random actions stay on the flat spawn area, where a mirror image looks the same.
    judged = [value for name, value in distance.items() if teacher_envs is not None or 'mirrored left' not in name]
    report('depth images match the scan', root == 'base' and true_error < 0.015 and
           all(value > 2. * true_error for value in judged),
           f'{points} depth points lie {true_error * 100:.2f} cm (mean, capped at 10 cm) from the scanned terrain; '
           f'if the image or the scan were {alternatives}' +
           ('' if teacher_envs is not None else ' (left-right mirrors not judged without --teacher)'))


def check_depth_repeatable(env):
    first = env.render_depth().copy()
    report('depth rendering is repeatable', np.array_equal(first, env.render_depth()),
           'rendering the same state twice gives identical images')


def check_noise(clean_env, noisy_env):
    clean = clean_env.observe(False).copy()
    noisy = noisy_env.observe(False).copy()
    difference = noisy - clean
    lines, ok = [], True
    for name, (part, amplitude) in NOISE.items():
        largest = np.abs(difference[:, part]).max()
        ok &= largest <= amplitude * (1. + 1e-4) + 1e-6 and largest >= 0.8 * amplitude
        ok &= abs(difference[:, part].mean()) < 0.2 * amplitude
        lines.append(f'{name} {largest:.3g}/{amplitude}')
    untouched = np.abs(difference[:, COMMAND]).max() + np.abs(difference[:, ACTION]).max()
    report('observation noise', ok and untouched == 0.,
           'largest noise/amplitude: ' + ', '.join(lines) + f'; command and previous action: {untouched:.3g} (none)')


def check_standing(env):
    """Zero actions on level 0 for 10.5 s: the robots keep standing, and each gets one new command,
    after 10 s."""
    commands = [env.observe(False)[:, COMMAND].copy()]
    fell, swing = False, []
    swing_terms = [list(env.get_reward_names()).index(name) for name in ('footClearance', 'footImpact')]
    for step in range(round(10.5 / dt)):
        _, dones = env.step(np.zeros((env.num_envs, env.num_acts), np.float32))
        fell |= bool(dones.any())
        commands.append(env.observe(False)[:, COMMAND].copy())
        if step * dt >= 2.:
            swing.append(np.abs(env.get_reward_info()[:, swing_terms]).max(1) > 0.)
    obs = env.observe(False)
    height = env.get_statistics()[:, ST['baseHeight']]
    joints = np.abs(obs[:, JOINT_POSITION]).max()
    speed = np.linalg.norm(obs[:, LINEAR], axis=-1).max()
    # A resting foot whose penetration has converged to zero can lose its contact for one physics
    # step and land again, which footClearance and footImpact count as a short swing.
    swing = float(np.mean(swing))
    report('standing with zero actions', not fell and joints < 0.4 and speed < 0.1 and
           height.min() > 0.42 and height.max() < 0.62 and swing < 0.01,
           f'10.5 s on level 0: no falls, joints within {joints:.3f} rad of the nominal stance, base '
           f'{height.min():.3f}-{height.max():.3f} m high, speed below {speed:.3f} m/s, footClearance or '
           f'footImpact in {swing:.2%} of the steps after 2 s')
    commands = np.array(commands)
    changed = np.any(commands[1:] != commands[:-1], axis=-1)  # [step, env], after step + 1 steps
    steps, envs = np.nonzero(changed)
    once = np.all(changed.sum(0) == 1) and np.all(steps + 1 == COMMAND_STEPS)
    report('new command after 10 s', not fell and once,
           f'every standing robot got exactly one new command, after {sorted(set((steps + 1).tolist()))} steps '
           f'of {dt} s')


def check_terrain_types(seed):
    """terrain/types chooses the terrains, written as a YAML block sequence at the key's indentation
    (as ruamel.yaml writes it) or deeper. On the top level, gap terrain stays within 1 cm of the
    spawn platform around the robots (scan heights near 0.06 m) except in its gaps 0.6 m deep, and
    stairs up only rise above it."""
    levels = env_cfg['terrain']['levels']
    scans = {}
    for kind, indent in (('gaps', 0), ('stairs_up', 2)):
        config = copy.deepcopy(env_cfg)
        config.update(num_envs=16, observation_noise=0., push_interval=0.)
        config['terrain'].update(types=[kind], curriculum=False, min_initial_level=levels - 1,
                                 max_initial_level=levels - 1)
        writer = YAML()
        writer.indent(mapping=2, sequence=2 + indent, offset=indent)
        stream = io.StringIO()
        writer.dump(config, stream)
        env = VecEnv(rsg_anymal_depth.RaisimGymEnv(HOME_PATH + '/rsc', stream.getvalue()))
        env.seed(seed)
        env.wrapper.setObStatistics(np.zeros(env.num_obs, np.float32), np.ones(env.num_obs, np.float32), 0.)
        scans[kind] = env.observe(False)[:, SCAN]
        del env
    clearance = SPAWN_HEIGHT - SCAN_OFFSET
    gaps, stairs = scans['gaps'], scans['stairs_up']
    report('terrain types', gaps.min() > clearance - 0.02 and gaps.max() > clearance + 0.55 and
           stairs.max() < clearance + 1e-4 and stairs.min() < clearance - env_cfg['terrain']['max_stair'] + 1e-4,
           f'types [gaps] (sequence at the key\'s indentation): scan {gaps.min():.3f}-{gaps.max():.3f} m; '
           f'types [stairs_up] (indented sequence): scan {stairs.min():.3f}-{stairs.max():.3f} m; '
           f'{clearance:.2f} m is the spawn platform')


def check_determinism(make, steps, seed):
    runs = []
    for threads in (2, 12):
        env = make()
        env.set_num_threads(threads)
        actions = RandomActions(env.num_envs, seed)
        runs.append(rollout(env, steps, lambda obs: actions(), depth_every=steps // 2))
        runs[-1]['env'] = env
    a, b = runs
    same = all(np.array_equal(a[key], b[key]) for key in ('O', 'S', 'R', 'D', 'I'))
    same &= all(np.array_equal(a['depth'][t], b['depth'][t]) for t in a['depth'])
    report('determinism', same, f'two environments with the same seed on 2 and 12 threads: identical observations, '
           f'rewards, terms, statistics and depth images over {steps} steps')
    return a['env']


def check_normalization(env):
    n, dim = env.num_envs, env.num_obs
    raw_all = []
    count = 0.
    mean, var = np.zeros(dim, np.float32), np.ones(dim, np.float32)
    env.wrapper.setObStatistics(mean, var, count)
    actions = RandomActions(n, 3)
    error = 0.
    for _ in range(20):
        env.step(actions())
        env.wrapper.setObStatistics(np.zeros(dim, np.float32), np.ones(dim, np.float32), count)
        raw = env.observe(False).copy()
        env.wrapper.setObStatistics(mean, var, count)
        normalized = env.observe(True).copy()
        env.wrapper.getObStatistics(mean, var, count)
        count += n
        raw_all.append(raw.astype(np.float64))
        expected = (raw - mean) / np.sqrt(var + 1e-8)
        error = max(error, float(np.abs(normalized - expected).max()))
    samples = np.concatenate(raw_all)
    mean_error = np.abs(mean - samples.mean(0)).max() / (np.abs(samples).mean() + 1e-6)
    var_error = np.abs(var - samples.var(0)).max() / (samples.var(0).max() + 1e-6)
    report('observation normalization', error < 1e-3 and mean_error < 1e-4 and var_error < 1e-4,
           f'running mean and variance match those of the raw observations (relative {mean_error:.1e}, '
           f'{var_error:.1e}); normalized = (raw - mean) / sqrt(var + 1e-8) within {error:.1e}')
    env.wrapper.setObStatistics(np.zeros(dim, np.float32), np.ones(dim, np.float32), 0.)


def check_cost_curriculum(env, iterations):
    for _ in range(iterations):
        env.curriculum_callback()
    scale = env_cfg['gait']['initial_cost_scale'] ** (COST_CURRICULUM_RATE ** iterations)
    actions = RandomActions(env.num_envs, 5)
    env.reset()  # rollout() counts episode steps from fresh episodes
    run = rollout(env, 60, lambda obs: actions())
    check_rewards(run, scale, f'after {iterations} iterations, cost scale {scale:.3f}')


teacher = Teacher(args.teacher) if args.teacher else None
n = args.num_envs
levels = env_cfg['terrain']['levels']
all_levels = {'terrain/min_initial_level': 0, 'terrain/max_initial_level': levels - 1}
main = make_env(n, args.seed, all_levels)
check_layout(main)

teacher_envs = np.arange(n // 2) if teacher else None
random_actions = RandomActions(n, args.seed)


def main_policy(obs):
    action = random_actions()
    if teacher:
        action[teacher_envs] = teacher(obs[teacher_envs])
    return action


print(f'[check] main rollout: {n} environments for {args.steps} steps '
      f"({'teacher on half of them, ' if teacher else ''}random actions on "
      f"{'the other half' if teacher else 'all'}), all terrain levels, no noise or pushes", flush=True)
run = rollout(main, args.steps, main_policy, depth_every=25)
check_finite(run, 'main rollout')
check_resets(run)
check_gravity_and_commands(run)
check_action_echo(run)
check_statistics(run)
check_rewards(run, env_cfg['gait']['initial_cost_scale'], 'main rollout')
check_episodes(run)
if teacher:
    check_distance(run, teacher_envs)
else:
    skip('integrated velocity (teacher)', 'needs --teacher')
check_depth(run, teacher_envs)
check_depth_repeatable(main)
del main

level_zero = {'terrain/curriculum': False, 'terrain/min_initial_level': 0, 'terrain/max_initial_level': 0}
fine = make_env(32, args.seed + 3, dict(level_zero, control_dt=env_cfg['simulation_dt']))
check_kinematics(fine, 400, args.seed + 3)
del fine

clean = make_env(32, args.seed + 1, level_zero)
noisy = make_env(32, args.seed + 1, dict(level_zero, observation_noise=1.))
check_noise(clean, noisy)
del noisy
check_standing(clean)
del clean

check_terrain_types(args.seed + 4)
repeat_env = check_determinism(lambda: make_env(32, args.seed + 2, all_levels), 300, args.seed + 2)
check_normalization(repeat_env)
check_cost_curriculum(repeat_env, 300)

print(f'\n{len(failures)} failed, {len(skipped)} skipped' + (': ' + ', '.join(failures) if failures else ''))
sys.exit(1 if failures else 0)
