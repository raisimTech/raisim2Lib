"""Stage 1: train the teacher with PPO from proprioception and privileged terrain heights.

    python raisimGymTorch/env/envs/rsg_anymal_depth/runner.py
    python raisimGymTorch/env/envs/rsg_anymal_depth/runner.py --mode retrain --weight <dir>/full_N.pt

Then train the depth student with student.py, starting from the saved teacher.
"""
import argparse
import os
import time

from common import DATA_PATH, SAVED_FILES, activation, cfg, device, iteration, make_env  # first: sets OMP_*
import numpy as np
import torch
import torch.nn as nn

import raisimGymTorch.algo.ppo.module as ppo_module
import raisimGymTorch.algo.ppo.ppo as PPO
from raisimGymTorch.env.RewardAnalyzer import RewardAnalyzer
from raisimGymTorch.env.bin import rsg_anymal_depth
from raisimGymTorch.helper.raisim_gym_helper import ConfigurationSaver

parser = argparse.ArgumentParser()
parser.add_argument('-m', '--mode', help='train or retrain', choices=('train', 'retrain'), default='train')
parser.add_argument('-w', '--weight', help='checkpoint (full_N.pt) to continue from', default='')
args = parser.parse_args()

print(f'[RAISIM_GYM] Using device: {device}')
teacher_cfg = cfg['teacher']
env = make_env()
ob_dim, act_dim, n_steps = env.num_obs, env.num_acts, teacher_cfg['steps_per_iteration']
total_steps = n_steps * env.num_envs

policy_network = ppo_module.MLP(teacher_cfg['policy_net'], activation, ob_dim, act_dim)
# Start near the nominal stance: large initial actions saturate the joints, and the penalties of
# the resulting jerky motion then outweigh the tracking reward everywhere.
nn.init.orthogonal_(policy_network.architecture[-1].weight, gain=0.01)
nn.init.zeros_(policy_network.architecture[-1].bias)
actor = ppo_module.Actor(policy_network, ppo_module.MultivariateGaussianDiagonalCovariance(
    act_dim, env.num_envs, teacher_cfg['initial_action_std'], rsg_anymal_depth.NormalSampler(act_dim), cfg['seed']),
    device)
critic = ppo_module.Critic(ppo_module.MLP(teacher_cfg['value_net'], activation, ob_dim, 1), device)
minimum_action_std = torch.full((act_dim,), 0.05, device=device)

saver = ConfigurationSaver(log_dir=DATA_PATH + '/anymal_depth_teacher', save_items=SAVED_FILES)
print(f'[RAISIM_GYM] Saving to {saver.data_dir} (tensorboard --logdir {saver.data_dir}/..)')
ppo = PPO.PPO(actor=actor, critic=critic, num_envs=env.num_envs, num_transitions_per_env=n_steps,
              num_learning_epochs=teacher_cfg['learning_epochs'], num_mini_batches=teacher_cfg['mini_batches'],
              gamma=teacher_cfg['gamma'], lam=teacher_cfg['lam'], entropy_coef=teacher_cfg['entropy_coef'],
              learning_rate=float(teacher_cfg['learning_rate']), value_loss_coef=1.0, max_grad_norm=1.0, device=device,
              log_dir=saver.data_dir, shuffle_batch=True, shared_observations=True,
              returns_calculator=getattr(rsg_anymal_depth, 'compute_returns', None))
reward_analyzer = RewardAnalyzer(env, ppo.writer)

first_update = 0
if args.mode == 'retrain':
    checkpoint = torch.load(args.weight, map_location=device)
    actor.architecture.load_state_dict(checkpoint['actor_architecture_state_dict'])
    actor.distribution.load_state_dict(checkpoint['actor_distribution_state_dict'])
    critic.architecture.load_state_dict(checkpoint['critic_architecture_state_dict'])
    ppo.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    env.load_scaling(os.path.dirname(args.weight), iteration(args.weight))
    first_update = iteration(args.weight) + 1
    for _ in range(first_update):
        env.curriculum_callback()  # the costs continue from the weight they had reached


def save_and_evaluate(update):
    """Save a checkpoint, then record environment 0 for 10 s with the deterministic policy."""
    torch.save({'actor_architecture_state_dict': actor.architecture.state_dict(),
                'actor_distribution_state_dict': actor.distribution.state_dict(),
                'critic_architecture_state_dict': critic.architecture.state_dict(),
                'optimizer_state_dict': ppo.optimizer.state_dict(),
                'policy_net': list(teacher_cfg['policy_net'])}, f'{saver.data_dir}/full_{update}.pt')
    env.save_scaling(saver.data_dir, str(update))
    video_path = os.path.abspath(f'{saver.data_dir}/policy_{update}.mp4')
    recording = cfg['record_video'] and env.start_video_recording(video_path)
    if cfg['record_video'] and not recording:
        print('[RAISIM_GYM] Not recording this evaluation: ' + env.get_video_status())
    with torch.inference_mode():
        for _ in range(int(10. / cfg['environment']['control_dt'])):
            obs = torch.from_numpy(env.observe(False)).to(device)
            env.step(actor.architecture.architecture(obs).cpu().numpy())
            reward_analyzer.add_reward_info(env.get_reward_info())
    if recording and env.stop_video_recording():
        print('[RAISIM_GYM] Saved the evaluation video: ' + video_path)
    reward_analyzer.analyze_and_plot(update)


obs = env.observe()
for update in range(first_update, first_update + teacher_cfg['iterations'] + 1):
    start = time.time()
    if update % cfg['environment']['eval_every_n'] == 0:
        save_and_evaluate(update)
        obs = env.observe()

    reward_sum, done_sum = 0., 0
    with env.training_solver(cfg['environment']), torch.inference_mode():
        for _ in range(n_steps):
            reward, dones, next_obs = env.step_and_observe(ppo.act_inference(obs))
            ppo.step(value_obs=obs, rews=reward, dones=dones)
            reward_sum += np.sum(reward)
            done_sum += np.count_nonzero(dones)
            obs = next_obs
    ppo.update(actor_obs=obs, value_obs=obs, log_this_iteration=update % 10 == 0, update=update)
    env.curriculum_callback()
    actor.update()
    actor.distribution.enforce_minimum_std(minimum_action_std)

    statistics = env.get_statistics().mean(axis=0)
    for name, value in zip(env.get_statistic_names(), statistics):
        ppo.writer.add_scalar('Env/' + name, value, update)
    if update % 10 == 0:
        level, command, forward = statistics[:3]
        print(f'{update:6d}  reward/step {reward_sum / total_steps:8.5f}  dones/step {done_sum / total_steps:7.5f}  '
              f'level {level:5.2f}  command {command:4.2f}  forward speed {forward:5.2f}  '
              f'action std {actor.distribution.std.mean().item():5.3f}  fps {total_steps / (time.time() - start):7.0f}')
