"""Stage 2: train a student that walks from depth images and proprioception (DAgger).

    python raisimGymTorch/env/envs/rsg_anymal_depth/student.py --teacher <teacher dir>/full_N.pt
    python raisimGymTorch/env/envs/rsg_anymal_depth/student.py --mode test --weight <dir>/student_N.pt

The student drives the robots while the teacher (runner.py), which also sees the terrain heights
around the robot, labels every visited state with its action. The student sees only the
proprioceptive part of the observation and the front depth camera, rendered for all environments
at once on the GPU at 10 Hz. A convolutional encoder reads each depth image, and a GRU remembers
the terrain the camera saw earlier, which is under the robot when its feet reach it.

--mode test runs the student, without action noise and with the curriculum off, on every terrain
level and prints how far the robots walked and how often they fell; --teacher in test mode runs
the teacher instead, for comparison.
"""
import argparse
import json
import os
import sys
import time

from common import (DATA_PATH, PROPRIO_DIM, SAVED_FILES, TASK_PATH, TERRAIN_TYPES, activation, cfg, device,
                    load_teacher, make_env)  # first: sets OMP_*
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

import raisimGymTorch.algo.ppo.module as ppo_module
from raisimGymTorch.helper.raisim_gym_helper import ConfigurationSaver

parser = argparse.ArgumentParser()
parser.add_argument('-m', '--mode', choices=('train', 'test'), default='train')
parser.add_argument('--teacher', help='teacher checkpoint (full_N.pt from runner.py)', default='')
parser.add_argument('-w', '--weight', help='student checkpoint (student_N.pt)', default='')
parser.add_argument('--video', help='test mode: record environment 0 into this .mp4', default='')
parser.add_argument('--level', type=int, default=-1,
                    help='test mode: put every environment on this terrain level (default: all levels)')
parser.add_argument('--command', type=float, default=0.,
                    help='test mode: command every robot straight ahead at this speed (m/s)')
parser.add_argument('--blind', action='store_true',
                    help='test mode: show the student empty depth images, to measure what vision adds')
parser.add_argument('--depth-png', help='test mode: save 16 of environment 0\'s depth images, 1 s apart',
                    default='')
args = parser.parse_args()

student_cfg, env_cfg = cfg['student'], cfg['environment']
testing = args.mode == 'test'
# The teacher walks every level already: the student starts on all of them, and the curriculum
# moves each robot to the levels of each terrain type that the student masters.
changes = {'num_envs': student_cfg['num_envs'], 'terrain/max_initial_level': env_cfg['terrain']['levels'] - 1,
           'command/initial_scale': 1., 'terrain/size': student_cfg['terrain_size']}
if testing:
    # Every environment stays on its level (a random one by default), without noise or pushes.
    changes.update({'terrain/curriculum': False, 'terrain/min_initial_level': max(args.level, 0),
                    'terrain/max_initial_level': args.level if args.level >= 0 else env_cfg['terrain']['levels'] - 1,
                    'observation_noise': 0., 'push_interval': 0.})
    if args.command > 0.:
        changes.update({'command/forward': args.command, 'command/min_forward': args.command,
                        'command/lateral': 0., 'command/yaw_rate': 0., 'command/standing_probability': 0.})
env = make_env(changes, cfg['seed'] + 1000)
num_envs, ob_dim, act_dim = env.num_envs, env.num_obs, env.num_acts
_, depth_height, depth_width = env.depth_shape
depth_near, depth_far = env_cfg['depth']['near'], env_cfg['depth']['far']
depth_every_n, control_dt = student_cfg['depth_every_n'], env_cfg['control_dt']
statistic = {name: i for i, name in enumerate(env.get_statistic_names())}


def build_student():
    return ppo_module.DepthEncoderGRUNet(
        student_cfg['head_net'], activation, PROPRIO_DIM, depth_height, depth_width,
        student_cfg['depth_channels'], student_cfg['depth_kernels'], student_cfg['depth_strides'],
        student_cfg['depth_latent'], act_dim, student_cfg['hidden_size']).to(device)


def preprocess_depth(depth, augment):
    """Meters to [-0.5, 0.5]: misses and depths beyond the far plane read as far.

    Training adds the artifacts of a real depth camera: pixel noise, missing pixels (read as
    far), a few missing columns at the left edge, and a random scale error.
    """
    depth = torch.from_numpy(depth[:, 0]).to(device)
    depth = torch.where(depth > 0., depth, depth_far)
    if augment:
        n = depth.shape[0]
        depth = depth * (1. + 0.03 * torch.randn(n, 1, 1, device=device)) + 0.02 * torch.randn_like(depth)
        missing = torch.rand_like(depth) < 0.02
        columns = (torch.rand(n, 1, 1, device=device) * 4).long()
        missing |= torch.arange(depth_width, device=device).view(1, 1, -1) < columns
        depth = torch.where(missing, depth_far, depth)
    depth = depth.clamp(depth_near, depth_far)
    return ((depth - depth_near) / (depth_far - depth_near) - 0.5).reshape(depth.shape[0], -1)


def student_input(obs, depth_features):
    return torch.cat((obs[:, :PROPRIO_DIM], depth_features), dim=1)


def observe():
    return torch.from_numpy(env.observe(False)).to(device)


def keep_memory(hidden, dones):
    """The GRU memory, forgotten for the environments whose episode ended."""
    return hidden * torch.as_tensor(~dones, device=device).view(1, -1, 1).float()


teacher = load_teacher(args.teacher, env) if args.teacher else None
if teacher is None and not (testing and args.weight):
    sys.exit('train mode needs --teacher')


def save_depth_png(frames, path):
    import torchvision
    frames = torch.from_numpy(np.stack(frames))
    frames = torch.where(frames > 0., frames, depth_far) / depth_far
    frames = nn.functional.interpolate(frames.unsqueeze(1), scale_factor=4, mode='nearest')
    grid = torchvision.utils.make_grid(1. - frames, nrow=8, padding=4, pad_value=1.)
    torchvision.io.write_png((grid[:1] * 255).to(torch.uint8), path)
    print('[RAISIM_GYM] Saved ' + path + ' (near is bright)')


def test():
    if args.weight:
        checkpoint = torch.load(args.weight, map_location=device)
        student = build_student()
        student.load_state_dict(checkpoint['student'])
        student.eval()
        env.wrapper.setObStatistics(checkpoint['ob_mean'].cpu().numpy(), checkpoint['ob_var'].cpu().numpy(), 1e5)
    if args.video and not env.start_video_recording(os.path.abspath(args.video)):
        print('[RAISIM_GYM] Not recording: ' + env.get_video_status())
    episode_columns = [statistic[name] for name in ('episodeLevel', 'episodeDistance', 'episodeFell', 'episodeTerrain')]
    gait_names = ('terrainLevel', 'forwardSpeed', 'power', 'baseHeight', 'hipSplay', 'footSlip', 'swingHeight',
                  'touchdownSpeed')
    gait_columns = [statistic[name] for name in gait_names]
    hidden, depth_features, finished, gait, depth_frames = None, None, [], [], []
    with torch.inference_mode():
        for step in range(3 * int(env_cfg['max_time'] / control_dt)):
            obs = observe()
            if args.weight:
                if step % depth_every_n == 0:
                    depth = env.render_depth()
                    if args.blind:
                        depth = np.zeros_like(depth)
                    depth_features = preprocess_depth(depth, False)
                    if args.depth_png and step % int(1. / control_dt) == 0 and len(depth_frames) < 16:
                        depth_frames.append(depth[0, 0].copy())
                action, hidden = student(student_input(obs, depth_features), hidden)
                _, dones = env.step(action.cpu().numpy())
                hidden = keep_memory(hidden, dones)
            else:
                _, dones = env.step(teacher(obs).cpu().numpy())
            statistics = env.get_statistics()
            finished.extend(statistics[dones][:, episode_columns].tolist())
            walking = ~dones & (statistics[:, statistic['commandSpeed']] > 0.3)
            gait.extend(statistics[walking][:, gait_columns].tolist())
    if args.video and env.stop_video_recording():
        print('[RAISIM_GYM] Saved ' + args.video)
    if depth_frames:
        save_depth_png(depth_frames, args.depth_png)

    finished = np.array(finished).reshape(-1, len(episode_columns))
    gait = np.array(gait).reshape(-1, len(gait_columns))
    print(f"{'blind student' if args.blind else 'student' if args.weight else 'teacher'}: {len(finished)} episodes")
    # Gait while commanded faster than 0.3 m/s: cost of transport is power / (m g v) for the
    # robot's 52.1 kg; swing height is the foot's highest clearance in each swing, touchdown its
    # downward speed just before landing.
    print(' level  episodes  distance (m)   fell  speed (m/s)   CoT  height (m)  hip splay (rad)  foot slip (m/s)'
          '  swing height (m)  touchdown (m/s)')
    for level in range(env_cfg['terrain']['levels']):
        rows, steps = finished[finished[:, 0] == level], gait[gait[:, 0] == level]
        if len(rows) and len(steps):
            speed, power, height, splay, slip, swing, touchdown = steps[:, 1:].mean(axis=0)
            print(f'{level:6d}  {len(rows):8d}  {rows[:, 1].mean():12.2f}  {rows[:, 2].mean():5.1%}  '
                  f'{speed:11.2f}  {power / (52.1 * 9.81 * max(speed, 0.05)):4.2f}  {height:10.2f}  '
                  f'{splay:15.3f}  {slip:15.2f}  {swing:16.3f}  {touchdown:15.2f}')
    print('       terrain  episodes  distance (m)   fell')
    for kind, name in enumerate(TERRAIN_TYPES):
        rows = finished[finished[:, 3] == kind]
        if len(rows):
            print(f'{name:>14s}  {len(rows):8d}  {rows[:, 1].mean():12.2f}  {rows[:, 2].mean():5.1%}')


def record_video(student, path, hidden):
    """Record environment 0 for 10 s while the student alone drives every robot, without noise."""
    if not cfg['record_video']:
        return hidden
    if not env.start_video_recording(os.path.abspath(path)):
        print('[RAISIM_GYM] Not recording this evaluation: ' + env.get_video_status())
        return hidden
    with torch.no_grad():
        for step in range(int(10. / control_dt)):
            if step % depth_every_n == 0:
                depth_features = preprocess_depth(env.render_depth(), False)
            action, hidden = student(student_input(observe(), depth_features), hidden)
            _, dones = env.step(action.cpu().numpy())
            hidden = keep_memory(hidden, dones)
    if env.stop_video_recording():
        print('[RAISIM_GYM] Saved the evaluation video: ' + path)
    return hidden


def train():
    student = build_student()
    optimizer = torch.optim.Adam(student.parameters(), lr=student_cfg['learning_rate'])
    saver = ConfigurationSaver(log_dir=DATA_PATH + '/anymal_depth_student',
                               save_items=SAVED_FILES + [TASK_PATH + '/student.py'])
    writer = SummaryWriter(log_dir=saver.data_dir)
    print(f'[RAISIM_GYM] Saving to {saver.data_dir}')
    ob_mean, ob_var = np.zeros(ob_dim, dtype=np.float32), np.zeros(ob_dim, dtype=np.float32)
    env.wrapper.getObStatistics(ob_mean, ob_var, 0.)

    n_steps = student_cfg['steps_per_iteration']
    hidden = torch.zeros(1, num_envs, student_cfg['hidden_size'], device=device)
    depth_features, global_step, obs = None, 0, observe()
    for update in range(student_cfg['iterations'] + 1):
        start = time.time()
        # Early on, the teacher drives some of the robots, so the student first sees the states a
        # good policy visits; after 300 iterations only the student drives.
        teacher_share = max(0., 1. - update / 300.)
        hidden_start, rollout = hidden.detach(), []
        with env.training_solver(env_cfg), torch.no_grad():
            for _ in range(n_steps):
                if global_step % depth_every_n == 0:
                    depth_features = preprocess_depth(env.render_depth(), True)
                x = student_input(obs, depth_features)
                action, hidden = student(x, hidden)
                label = teacher(obs)
                executed = torch.where(torch.rand(num_envs, 1, device=device) < teacher_share, label, action)
                _, dones = env.step((executed + student_cfg['action_noise'] * torch.randn_like(executed)).cpu().numpy())
                hidden = keep_memory(hidden, dones)
                rollout.append((x, label, dones))
                obs = observe()
                global_step += 1

        # Backpropagation through the rollout, resetting the memory where an episode ended.
        h, loss = hidden_start, 0.
        for x, label, dones in rollout:
            action, h = student(x, h)
            loss = loss + (action - label).pow(2).mean()
            h = keep_memory(h, dones)
        loss = loss / n_steps
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()

        statistics = env.get_statistics().mean(axis=0)
        writer.add_scalar('Loss/action_mse', loss.item(), update)
        for name, value in zip(env.get_statistic_names(), statistics):
            writer.add_scalar('Env/' + name, value, update)
        if update % 10 == 0:
            level, command, forward = statistics[:3]
            print(f'{update:6d}  action mse {loss.item():7.4f}  teacher share {teacher_share:4.2f}  '
                  f'level {level:5.2f}  command {command:4.2f}  forward speed {forward:5.2f}  '
                  f'{n_steps * num_envs / (time.time() - start):6.0f} steps/s')
        if update % 100 == 0:
            torch.save({'student': student.state_dict(), 'ob_mean': torch.from_numpy(ob_mean),
                        'ob_var': torch.from_numpy(ob_var), 'config': json.loads(json.dumps(student_cfg))},
                       f'{saver.data_dir}/student_{update}.pt')
            hidden = record_video(student, f'{saver.data_dir}/student_{update}.mp4', hidden)
            obs, global_step = observe(), 0  # the robots moved: render their depth images again


test() if testing else train()
