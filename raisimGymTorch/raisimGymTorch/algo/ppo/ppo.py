from datetime import datetime
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from .storage import RolloutStorage

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


class CudaGraphRollout:
    """Replay the whole per-step rollout policy as a single captured CUDA graph.

    A rollout step costs roughly 135 us of launch and synchronization latency
    against 850 us of simulation: seven eager dispatches for a two-layer MLP, a
    pageable host-to-device copy of the observation, and two hard
    synchronizations. Capturing the forward pass, the action sampling and the
    writes into the rollout buffers leaves a few graph launches and one
    synchronization per step, and the transition never leaves the device
    afterwards.

    The buffer index lives on the device and is incremented inside the graph, so
    a replay needs no argument. It is re-zeroed whenever a new rollout starts.

    The step is split into graphs so that the host only waits for the one that
    computes the action and copies it back. Writing the transition into the
    rollout buffers, and drawing the noise of the next step, run on the device
    while the host simulates. The noise draws keep their original order, one per
    step, so the random stream is consumed exactly as by a single graph.
    """

    def __init__(self, actor, storage, device):
        self.actor = actor
        self.storage = storage
        self.device = device

        network = actor.architecture.architecture
        num_envs = storage.num_envs
        obs_dim = storage.actor_obs_tc.shape[-1]
        action_dim = storage.actions_tc.shape[-1]
        self.log_normalizer = action_dim * _LOG_SQRT_2PI

        self.observation_host = torch.empty(num_envs, obs_dim, dtype=torch.float32, pin_memory=True)
        self.observation_np = self.observation_host.numpy()
        self.action_host = torch.empty(num_envs, action_dim, dtype=torch.float32, pin_memory=True)
        self.action_np = self.action_host.numpy()

        self.observation = torch.zeros(num_envs, obs_dim, dtype=torch.float32, device=device)
        self.action = torch.zeros(num_envs, action_dim, dtype=torch.float32, device=device)
        self.noise = torch.zeros(num_envs, action_dim, dtype=torch.float32, device=device)
        self.index = torch.zeros(1, dtype=torch.long, device=device)
        self.log_std_sum = torch.zeros((), dtype=torch.float32, device=device)
        self.done = torch.cuda.Event()

        # Capture under no_grad rather than inference mode: the captured
        # intermediates are replayed from inference-mode rollout loops, and
        # inference tensors may not be written to from outside inference mode.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(3):
                self.index.zero_()
                self._draw_noise()
                self._policy(network)
                self._record()
        torch.cuda.current_stream().wait_stream(stream)

        # The mean the policy graph leaves in its memory pool stays referenced,
        # so the record graph can read it at a stable address.
        self.noise_graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.noise_graph):
            self._draw_noise()
        self.policy_graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.policy_graph):
            self._policy(network)
        self.record_graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.record_graph):
            self._record()
        self.index.zero_()

    def _draw_noise(self):
        # randn_like() is normal_() on a fresh tensor; drawing in place
        # consumes the generator identically.
        self.noise.normal_()

    def _policy(self, network):
        # The host transfers are graph nodes too, so the policy is one launch.
        self.observation.copy_(self.observation_host, non_blocking=True)
        self.mean = network(self.observation)
        torch.addcmul(self.mean, self.noise, self.actor.distribution.std, out=self.action)
        self.action_host.copy_(self.action, non_blocking=True)

    def _record(self):
        log_prob = (self.noise.square().sum(1) * -0.5) - self.log_std_sum - self.log_normalizer

        # act() bounds the index to the rollout length.
        index = self.index
        self.storage.actor_obs_tc.index_copy_(0, index, self.observation.unsqueeze(0))
        self.storage.actions_tc.index_copy_(0, index, self.action.unsqueeze(0))
        self.storage.mu_tc.index_copy_(0, index, self.mean.unsqueeze(0))
        self.storage.actions_log_prob_tc.index_copy_(0, index, log_prob.view(1, -1, 1))
        self.index.add_(1)

    def act(self, actor_obs):
        if self.storage.step >= self.storage.num_transitions_per_env:
            raise AssertionError("Rollout buffer overflow")
        if self.storage.step == 0:
            self.index.zero_()
            # The action standard deviation is a policy parameter, so it is
            # constant for the whole rollout. Broadcasting it once beats writing
            # an identical row on every one of the captured steps, and the same
            # holds for the log-probability term it contributes.
            std = self.actor.distribution.std.detach()
            self.storage.sigma_tc.copy_(std.view(1, 1, -1))
            self.log_std_sum.copy_(std.log().sum())
            self.noise_graph.replay()

        np.copyto(self.observation_np, actor_obs)
        self.policy_graph.replay()
        self.done.record()
        self.record_graph.replay()
        # Draw the next step's noise now, but never past the end of the
        # rollout, so no draw moves across the update.
        if self.storage.step + 1 < self.storage.num_transitions_per_env:
            self.noise_graph.replay()
        self.done.synchronize()
        return self.action_np


class CudaGraphUpdate:
    """Replay the minibatch loop of a PPO update as a single captured CUDA graph.

    The update is launch bound: sixteen minibatches issue about 5,000 kernels
    that keep the GPU busy for 8 ms, while issuing them from Python takes 20 ms.
    The graph replays exactly the kernels the eager loop launches, so the update
    stays bit-for-bit identical.

    A graph bakes in the address of every tensor it touches. It is captured after
    one eager update has created the optimizer state and warmed up the capture
    stream, and captured again if any of those tensors is rebound, e.g. by
    optimizer.load_state_dict().
    """

    def __init__(self, ppo):
        self.ppo = ppo
        self.graph = None
        self.key = None
        self.warmed_up = False
        self.enabled = True
        self.stream = torch.cuda.Stream()
        num_updates = ppo.num_learning_epochs * ppo.num_mini_batches
        self.losses = torch.zeros(num_updates, 2, device=ppo.device)

    def _key(self):
        """Identify the storage and constants the captured update depends on."""
        ppo = self.ppo
        optimizer = ppo.optimizer
        tensors = list(ppo.trainable_parameters)
        for parameter in ppo.trainable_parameters:
            state = optimizer.state.get(parameter)
            if not state:
                return None
            tensors.extend(value for _, value in sorted(state.items()) if torch.is_tensor(value))
        storage = ppo.storage
        tensors += [storage.actor_obs_tc, storage.critic_obs_tc, storage.actions_tc,
                    storage.sigma_tc, storage.mu_tc, storage.values_tc, storage.advantages_tc,
                    storage.returns_tc, storage.actions_log_prob_tc]
        if ppo.permutations is not None:
            tensors.append(ppo.permutations)
        hyperparameters = [
            (group['lr'] if not torch.is_tensor(group['lr']) else group['lr'].data_ptr(),
             group['betas'], group['eps'], group['weight_decay'], group['amsgrad'])
            for group in optimizer.param_groups]
        if ppo.lr_tensor is not None:
            tensors.append(ppo.lr_tensor)
        return (tuple(tensor.data_ptr() for tensor in tensors), tuple(hyperparameters),
                ppo.clip_param, ppo.value_loss_coef, ppo.entropy_coef, ppo.max_grad_norm,
                ppo.use_clipped_value_loss, ppo.desired_kl, ppo.schedule,
                ppo.num_learning_epochs, ppo.num_mini_batches)

    def _run(self):
        for index, batch in enumerate(self.ppo._minibatches()):
            value_loss, surrogate_loss = self.ppo._minibatch_step(*batch)
            self.losses[index, 0].copy_(value_loss)
            self.losses[index, 1].copy_(surrogate_loss)

    def _capture(self):
        # Fused Adam ignores the capturable flag; it only has to pass the
        # optimizer's capture check, and is restored so checkpoints are unchanged.
        groups = self.ppo.optimizer.param_groups
        capturable = [group['capturable'] for group in groups]
        for group in groups:
            group['capturable'] = True
        try:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                self._run()
        finally:
            for group, flag in zip(groups, capturable):
                group['capturable'] = flag
        return graph

    def train(self):
        """Run every minibatch step; returns the per-minibatch losses on the device."""
        key = self._key() if self.warmed_up and self.enabled else None
        if key is not None:
            try:
                if key != self.key:
                    self.graph = None
                    self.graph = self._capture()
                    self.key = key
            except Exception as error:
                print(f'[RAISIM_GYM] CUDA graph capture of the update failed; updating eagerly: {error}')
                self.enabled = False
                self.graph = None
            else:
                self.graph.replay()
                return self.losses

        # The optimizer creates its state lazily in the first step, which must
        # run eagerly. Running it on the capture stream also performs the
        # side-stream warm-up that capture requires.
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self._run()
        torch.cuda.current_stream().wait_stream(self.stream)
        self.warmed_up = True
        return self.losses


class PPO:
    def __init__(self,
                 actor,
                 critic,
                 num_envs,
                 num_transitions_per_env,
                 num_learning_epochs,
                 num_mini_batches,
                 clip_param=0.2,
                 gamma=0.998,
                 lam=0.95,
                 value_loss_coef=0.5,
                 entropy_coef=0.0,
                 learning_rate=5e-4,
                 max_grad_norm=0.5,
                 learning_rate_schedule='adaptive',
                 desired_kl=0.01,
                 use_clipped_value_loss=True,
                 log_dir='run',
                 device='cpu',
                 shuffle_batch=True,
                 shared_observations=False,
                 returns_calculator=None,
                 compile_networks=False,
                 cuda_graph_rollout=True,
                 cuda_graph_update=True,
                 shuffle_seed=None):

        # PPO components
        self.actor = actor
        self.critic = critic
        self.shared_observations = shared_observations
        self.storage = RolloutStorage(
            num_envs, num_transitions_per_env, actor.obs_shape, critic.obs_shape,
            actor.action_shape, device, shared_observations, returns_calculator)

        if shuffle_batch:
            self.batch_sampler = self.storage.mini_batch_generator_shuffle
        else:
            self.batch_sampler = self.storage.mini_batch_generator_inorder

        self.trainable_parameters = [*self.actor.parameters(), *self.critic.parameters()]
        self.device = device
        self.device_type = torch.device(device).type

        # The adaptive schedule compares the sampled KL against a threshold once
        # per minibatch. Reading that comparison on the host stalls the pipeline
        # every minibatch, so on an accelerator the learning rate is kept as a
        # device tensor and handed to the fused optimizer, which reads it there.
        self.lr_tensor = None
        if self.device_type == 'cuda' and learning_rate_schedule == 'adaptive':
            try:
                self.lr_tensor = torch.tensor(float(learning_rate), device=self.device)
                self.optimizer = optim.Adam(self.trainable_parameters, lr=self.lr_tensor, fused=True)
                self.lr_decay = torch.tensor(1.0 / 1.2, device=self.device)
                self.lr_growth = torch.tensor(1.2, device=self.device)
                self.lr_hold = torch.tensor(1.0, device=self.device)
            except (RuntimeError, ValueError) as error:
                print(f'[RAISIM_GYM] Device-side learning rate unavailable, adapting on the host: {error}')
                self.lr_tensor = None
        if self.lr_tensor is None:
            self.optimizer = optim.Adam(self.trainable_parameters, lr=learning_rate)

        # env parameters
        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss

        # Log
        self.log_dir = os.path.join(log_dir, datetime.now().strftime('%b%d_%H-%M-%S'))
        self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        self.tot_timesteps = 0
        self.tot_time = 0

        # ADAM
        self.learning_rate = learning_rate
        self.desired_kl = desired_kl
        self.schedule = learning_rate_schedule

        # temps
        self.actions = None
        self.actions_log_prob = None
        self.actor_obs = None
        self.is_recurrent = getattr(self.actor.architecture, "is_recurrent", False)
        self.permutations = None
        if shuffle_batch and shuffle_seed is not None and not self.is_recurrent:
            # Use an independent random stream so shuffling never changes rollout noise.
            self.shuffle_rng = torch.Generator(device=device).manual_seed(shuffle_seed)
            self.permutations = torch.empty(num_learning_epochs, num_envs * num_transitions_per_env,
                                            dtype=torch.long, device=device)
        if self.is_recurrent:
            hidden_size = self.actor.architecture.hidden_size
            self.actor_hidden = torch.zeros(1, num_envs, hidden_size, device=self.device, dtype=torch.float32)
            self.critic_hidden = torch.zeros(1, num_envs, hidden_size, device=self.device, dtype=torch.float32)

        if compile_networks:
            self._compile_networks()

        # The captured rollout owns the actor observation buffer, so it needs the
        # critic to read the same one. A separate critic observation is only
        # available on the host, after the graph has already run.
        self.graph_rollout = None
        if (cuda_graph_rollout and self.device_type == 'cuda'
                and not self.is_recurrent and shared_observations):
            try:
                self.graph_rollout = CudaGraphRollout(actor, self.storage, self.device)
                self.storage.use_device_writes()
                print('[RAISIM_GYM] Rollout policy captured as a CUDA graph')
            except Exception as error:
                print(f'[RAISIM_GYM] CUDA graph capture failed; using the eager rollout: {error}')
                self.graph_rollout = None

        # Capture needs fixed minibatch slices or persistent index buffers, a schedule that
        # never reads the device from the host, and the fused optimizer: the
        # other Adam implementations take different arithmetic when capturable.
        self.graph_update = None
        if (cuda_graph_update and self.device_type == 'cuda' and not self.is_recurrent
                and (not shuffle_batch or self.permutations is not None) and not compile_networks
                and all(group['fused'] for group in self.optimizer.param_groups)
                and (self.desired_kl is None or self.schedule != 'adaptive'
                     or self.lr_tensor is not None)):
            self.graph_update = CudaGraphUpdate(self)

    def _compile_networks(self):
        """Compile the networks used by the PPO update.

        Only the update is compiled: it runs a fixed, large minibatch shape many
        times per iteration. The rollout keeps the eager modules, which is what
        the captured graph replays.
        """
        if self.is_recurrent:
            return
        try:
            self.actor.set_compiled_architecture(torch.compile(self.actor.architecture.architecture))
            self.critic.set_compiled_architecture(torch.compile(self.critic.architecture.architecture))
        except Exception as error:
            print(f'[RAISIM_GYM] torch.compile unavailable; using eager updates: {error}')
            self.actor.set_compiled_architecture(None)
            self.critic.set_compiled_architecture(None)

    def act(self, actor_obs):
        with torch.no_grad():
            return self.act_inference(actor_obs)

    def act_inference(self, actor_obs):
        """Act while the caller owns a surrounding no-grad context."""
        self.actor_obs = actor_obs
        if self.graph_rollout is not None:
            # The graph writes the observation, action, mean and log probability
            # of this transition straight into the rollout buffers.
            self.actions = self.graph_rollout.act(actor_obs)
            return self.actions
        obs_tc = torch.from_numpy(actor_obs)
        if obs_tc.dtype != torch.float32 or self.device_type != 'cpu':
            obs_tc = obs_tc.to(self.device, dtype=torch.float32)
        if self.is_recurrent:
            if self.actor_hidden.dtype != obs_tc.dtype:
                self.actor_hidden = self.actor_hidden.to(dtype=obs_tc.dtype)
            self.actions, self.actions_log_prob, self.actor_hidden = \
                self.actor.sample_recurrent(obs_tc, self.actor_hidden)
            self.actor_hidden = self.actor_hidden.detach()
        else:
            self.actions, self.actions_log_prob = self.actor.sample(obs_tc)
        return self.actions

    def step(self, value_obs, rews, dones):
        if self.graph_rollout is not None:
            self.storage.record_step_rewards(rews, dones)
            self.storage.advance()
            return

        hidden_a = None
        hidden_c = None
        if self.is_recurrent:
            value_obs_tc = torch.from_numpy(value_obs).to(self.device, dtype=torch.float32)
            if self.critic_hidden.dtype != value_obs_tc.dtype:
                self.critic_hidden = self.critic_hidden.to(dtype=value_obs_tc.dtype)
            values, self.critic_hidden = self.critic.evaluate_recurrent(value_obs_tc, self.critic_hidden)
            self.critic_hidden = self.critic_hidden.detach()
            hidden_a = self.actor_hidden.detach()
            hidden_c = self.critic_hidden.detach()
        self.storage.add_transitions(self.actor_obs, value_obs, self.actions, self.actor.action_mean,
                                     self.actor.distribution.std_np, rews, dones,
                                     self.actions_log_prob, hidden_a, hidden_c)
        if self.is_recurrent:
            done_mask = torch.from_numpy(dones.astype(float)).to(self.device).view(1, -1, 1)
            self.actor_hidden = self.actor_hidden * (1.0 - done_mask)
            self.critic_hidden = self.critic_hidden * (1.0 - done_mask)

    def update(self, actor_obs, value_obs, log_this_iteration, update):
        self._bind_learning_rate()
        if self.is_recurrent:
            last_values = self._predict_recurrent_last_values(value_obs)
        else:
            last_values = self.critic.predict(torch.from_numpy(value_obs).to(self.device, dtype=torch.float32))

        # Learning step
        self.storage.compute_returns(last_values.to(self.device), self.critic, self.gamma, self.lam)
        if self.is_recurrent:
            mean_value_loss, mean_surrogate_loss, infos = self._train_step_recurrent(log_this_iteration)
        else:
            mean_value_loss, mean_surrogate_loss, infos = self._train_step(log_this_iteration)
        self.storage.clear()

        if log_this_iteration:
            self.log({**locals(), **infos, 'it': update})

    def _bind_learning_rate(self):
        """Keep the optimizer pointing at the device-side learning rate.

        Restoring a checkpoint through optimizer.load_state_dict() replaces the
        entry with the plain value it was saved as, which would silently freeze
        the adaptive schedule.
        """
        if self.lr_tensor is None:
            return
        for param_group in self.optimizer.param_groups:
            if param_group['lr'] is not self.lr_tensor:
                self.lr_tensor.fill_(float(param_group['lr']))
                param_group['lr'] = self.lr_tensor

    def current_learning_rate(self):
        """Read the learning rate, synchronizing only when it lives on the device."""
        return self.lr_tensor.item() if self.lr_tensor is not None else self.learning_rate

    def log(self, variables):
        self.tot_timesteps += self.num_transitions_per_env * self.num_envs
        mean_std = self.actor.distribution.std.mean()
        self.writer.add_scalar('PPO/value_function', variables['mean_value_loss'], variables['it'])
        self.writer.add_scalar('PPO/surrogate', variables['mean_surrogate_loss'], variables['it'])
        self.writer.add_scalar('PPO/mean_noise_std', mean_std.item(), variables['it'])
        self.writer.add_scalar('PPO/learning_rate', self.current_learning_rate(), variables['it'])

    def _minibatches(self):
        for epoch in range(self.num_learning_epochs):
            if self.permutations is None:
                yield from self.batch_sampler(self.num_mini_batches)
            else:
                yield from self.batch_sampler(self.num_mini_batches, self.permutations[epoch])

    def _minibatch_step(self, actor_obs_batch, critic_obs_batch, actions_batch, old_sigma_batch, old_mu_batch,
                        current_values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch):
        """One gradient step; shared by the eager loop and the captured graph."""
        actions_log_prob_batch, entropy_batch = self.actor.evaluate(actor_obs_batch, actions_batch)
        value_batch = self.critic.evaluate(critic_obs_batch)

        # Adjusting the learning rate using KL divergence
        mu_batch = self.actor.action_mean
        sigma_batch = self.actor.distribution.std

        # KL
        if self.desired_kl != None and self.schedule == 'adaptive':
            with torch.no_grad():
                kl = torch.sum(
                    torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
                kl_mean = torch.mean(kl)

                if self.lr_tensor is not None:
                    # Same schedule, applied on the device. Branching on
                    # kl_mean here instead would synchronize the host
                    # with the accelerator once per minibatch.
                    scale = torch.where(
                        kl_mean > self.desired_kl * 2.0,
                        self.lr_decay,
                        torch.where((kl_mean < self.desired_kl / 2.0) & (kl_mean > 0.0),
                                    self.lr_growth, self.lr_hold))
                    self.lr_tensor.mul_(scale).clamp_(1e-5, 1e-2)
                else:
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.2)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.2)

                    for param_group in self.optimizer.param_groups:
                        param_group['lr'] = self.learning_rate

        # Surrogate loss
        ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
        surrogate = -torch.squeeze(advantages_batch) * ratio
        surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio, 1.0 - self.clip_param,
                                                                           1.0 + self.clip_param)
        surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

        # Value function loss
        if self.use_clipped_value_loss:
            value_clipped = current_values_batch + (value_batch - current_values_batch).clamp(-self.clip_param,
                                                                                            self.clip_param)
            value_losses = (value_batch - returns_batch).pow(2)
            value_losses_clipped = (value_clipped - returns_batch).pow(2)
            value_loss = torch.max(value_losses, value_losses_clipped).mean()
        else:
            value_loss = (returns_batch - value_batch).pow(2).mean()

        loss = surrogate_loss + self.value_loss_coef * value_loss
        if self.entropy_coef:
            loss = loss - self.entropy_coef * entropy_batch.mean()

        # Gradient step
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.trainable_parameters, self.max_grad_norm)
        self.optimizer.step()
        return value_loss, surrogate_loss

    def _train_step(self, log_this_iteration):
        # Refresh indices outside capture. Graph replay reads the same addresses each update.
        if self.permutations is not None:
            for order in self.permutations:
                torch.randperm(order.numel(), generator=self.shuffle_rng, device=self.device, out=order)
        mean_value_loss = 0
        mean_surrogate_loss = 0
        if self.graph_update is not None:
            losses = self.graph_update.train()
            if log_this_iteration:
                # Accumulated in the same order as the eager .item() calls.
                for value_loss, surrogate_loss in losses.tolist():
                    mean_value_loss += value_loss
                    mean_surrogate_loss += surrogate_loss
        else:
            for batch in self._minibatches():
                value_loss, surrogate_loss = self._minibatch_step(*batch)
                if log_this_iteration:
                    mean_value_loss += value_loss.item()
                    mean_surrogate_loss += surrogate_loss.item()

        if log_this_iteration:
            num_updates = self.num_learning_epochs * self.num_mini_batches
            mean_value_loss /= num_updates
            mean_surrogate_loss /= num_updates

        return mean_value_loss, mean_surrogate_loss, locals()

    def _predict_recurrent_last_values(self, value_obs):
        obs_tc = torch.from_numpy(value_obs).to(self.device)
        hidden = torch.zeros(1, self.num_envs, self.critic.architecture.hidden_size, device=self.device)
        values, _ = self.critic.predict_recurrent(obs_tc, hidden)
        return values

    def _train_step_recurrent(self, log_this_iteration):
        mean_value_loss = 0
        mean_surrogate_loss = 0

        generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for (actor_obs_batch,
             critic_obs_batch,
             actions_batch,
             values_batch,
             advantages_batch,
             returns_batch,
             old_actions_log_prob_batch,
             hidden_states_batch,
             masks_batch) in generator:

            hidden_a, hidden_c = hidden_states_batch
            logits_seq, _ = self.actor.architecture.architecture(actor_obs_batch, hidden_a)
            values_seq, _ = self.critic.architecture.architecture(critic_obs_batch, hidden_c)

            mask_flat = masks_batch.reshape(-1)
            if not torch.any(mask_flat):
                continue

            act_dim = actions_batch.shape[-1]
            logits_flat = logits_seq.reshape(-1, act_dim)[mask_flat]
            actions_flat = actions_batch.reshape(-1, act_dim)[mask_flat]
            old_logp_flat = old_actions_log_prob_batch.reshape(-1)[mask_flat]
            adv_flat = advantages_batch.reshape(-1)[mask_flat]
            returns_flat = returns_batch.reshape(-1)[mask_flat]
            current_values_flat = values_batch.reshape(-1)[mask_flat]
            values_flat = values_seq.reshape(-1)[mask_flat]

            logp_flat, entropy_flat = self.actor.distribution.evaluate(logits_flat, actions_flat)

            ratio = torch.exp(logp_flat - old_logp_flat)
            surrogate = -adv_flat * ratio
            surrogate_clipped = -adv_flat * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = current_values_flat + (values_flat - current_values_flat).clamp(-self.clip_param, self.clip_param)
                value_losses = (values_flat - returns_flat).pow(2)
                value_losses_clipped = (value_clipped - returns_flat).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_flat - values_flat).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss
            if self.entropy_coef:
                loss = loss - self.entropy_coef * entropy_flat.mean()

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.trainable_parameters, self.max_grad_norm)
            self.optimizer.step()

            if log_this_iteration:
                mean_value_loss += value_loss.item()
                mean_surrogate_loss += surrogate_loss.item()

        if log_this_iteration:
            mean_value_loss /= self.num_learning_epochs
            mean_surrogate_loss /= self.num_learning_epochs

        return mean_value_loss, mean_surrogate_loss, locals()
