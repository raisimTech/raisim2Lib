from ruamel.yaml import YAML
from raisimGymTorch.env.bin import rsg_anymal_terrain
from raisimGymTorch.env.RaisimGymVecEnv import RaisimGymVecEnv as VecEnv
import raisimGymTorch.algo.ppo.module as ppo_module
import os
import io
import numpy as np
import time
import torch
import argparse


def activation_fn():
    return torch.nn.LeakyReLU(inplace=True)


# RaiSim owns the parallel CPU workload; this small policy runs faster without
# competing with another full-sized CPU thread pool.
torch.set_num_threads(2)


# configuration
parser = argparse.ArgumentParser()
parser.add_argument('-w', '--weight', help='trained weight path', required=True)
parser.add_argument('--command', nargs=3, type=float, metavar=('VX', 'VY', 'YAW_RATE'),
                    help='hold a body-frame command in m/s, m/s and rad/s, including across resets')
parser.add_argument('--headless', action='store_true', help='evaluate without visualization or real-time delays')
args = parser.parse_args()
if args.command is not None and not np.isfinite(args.command).all():
    parser.error('--command requires three finite numbers')

# directories
task_path = os.path.dirname(os.path.realpath(__file__))
home_path = task_path + "/../../../../.."

# config
yaml = YAML()
cfg = yaml.load(open(task_path + "/cfg.yaml", 'r'))
weight_path = os.path.abspath(args.weight)
iteration_number = int(os.path.splitext(os.path.basename(weight_path))[0].split('_')[-1])
checkpoint = torch.load(weight_path, map_location='cpu')
cfg['environment']['height_scan'] = checkpoint.get('height_scan', 'grid')
cfg['environment']['curriculum_iteration'] = iteration_number
cfg['environment']['terrain_state'] = checkpoint.get('terrain_state', {})
cfg['environment']['num_envs'] = 1
cfg['environment']['num_threads'] = 1
if args.headless:
    cfg['environment']['render'] = False
command = cfg['environment']['command']
command['initial_scale'] = 1.
if args.command is not None:
    command['fixed'] = dict(zip(('forward', 'lateral', 'yaw_rate'), args.command))
cfg_stream = io.StringIO()
yaml.dump(cfg['environment'], cfg_stream)
cfg_env_str = cfg_stream.getvalue()

# create environment from the configuration file
env = VecEnv(rsg_anymal_terrain.RaisimGymEnv(home_path + "/rsc", cfg_env_str))

# shortcuts
ob_dim = env.num_obs
act_dim = env.num_acts

env.load_scaling(os.path.dirname(weight_path), iteration_number)
loaded_graph = ppo_module.MLP(cfg['architecture']['policy_net'], activation_fn, ob_dim, act_dim)
loaded_graph.load_state_dict(checkpoint['actor_architecture_state_dict'])
loaded_graph.eval()
print(f"Loaded {weight_path} (height scan: {cfg['environment']['height_scan']})")
env.reset()
env.turn_on_visualization()

dt = cfg['environment']['control_dt']
max_steps = round(10. / dt)
reward_sum = 0.
start_step = 0
target = env.get_statistics()[0, :3]
velocity_sum = np.zeros(3)
samples = 0
print('Body-frame velocities in m/s, m/s and rad/s (forward, lateral, yaw rate)')
with torch.inference_mode():
    for step in range(max_steps):
        if not args.headless:
            time.sleep(dt)
        obs = env.observe(False)
        action = loaded_graph.architecture(torch.from_numpy(obs))
        reward, dones = env.step(action.numpy())
        reward_sum += float(reward[0])
        state = env.get_statistics()[0]
        # Terminal steps already report the next episode's reset state.
        if not dones[0]:
            velocity_sum += state[3:6]
            samples += 1
        if dones[0] or not np.array_equal(state[:3], target) or step == max_steps - 1:
            length = step + 1 - start_step
            measured = np.round(velocity_sum / samples, 3) if samples else 'unavailable'
            print(f'{length * dt:.2f} s  target {target.round(3)}  mean {measured}  '
                  f'reward/step {reward_sum / length:.4f}  reset {dones[0]}')
            start_step = step + 1
            target = state[:3]
            velocity_sum.fill(0.)
            samples = 0
            reward_sum = 0.

env.turn_off_visualization()
env.close()
