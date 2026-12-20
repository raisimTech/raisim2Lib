# //----------------------------//
# // This file is part of RaiSim//
# // Copyright 2020, RaiSim Tech//
# //----------------------------//

from contextlib import contextmanager

import numpy as np
import platform
import os


class RaisimGymVecEnv:

    def __init__(self, impl, normalize_ob=True, seed=0, clip_obs=10.):
        if platform.system() == "Darwin":
            os.environ['KMP_DUPLICATE_LIB_OK']='True'
        self.normalize_ob = normalize_ob
        self.clip_obs = clip_obs
        self.wrapper = impl
        self.num_obs = self.wrapper.getObDim()
        self.num_critic_obs = self.wrapper.getCriticObDim()
        self.num_acts = self.wrapper.getActionDim()
        self._observation = np.zeros([self.num_envs, self.num_obs], dtype=np.float32)
        self._next_observation = np.zeros([self.num_envs, self.num_obs], dtype=np.float32)
        self._critic_observation = np.zeros([self.num_envs, self.num_critic_obs], dtype=np.float32)
        self.actions = np.zeros([self.num_envs, self.num_acts], dtype=np.float32)
        self.log_prob = np.zeros(self.num_envs, dtype=np.float32)
        self._reward = np.zeros(self.num_envs, dtype=np.float32)
        self._done = np.zeros(self.num_envs, dtype=bool)
        self.rewards = [[] for _ in range(self.num_envs)]
        self.wrapper.setSeed(seed)
        self.count = 0.0
        self.mean = np.zeros(self.num_obs, dtype=np.float32)
        self.var = np.zeros(self.num_obs, dtype=np.float32)

    def seed(self, seed=None):
        self.wrapper.setSeed(seed)

    def turn_on_visualization(self):
        self.wrapper.turnOnVisualization()

    def turn_off_visualization(self):
        self.wrapper.turnOffVisualization()

    def is_visualizer_connected(self):
        return self.wrapper.isVisualizerConnected()

    def start_video_recording(self, file_name):
        """Render the first environment into file_name (an .mp4) in this process.

        Returns False when no OpenGL context or ffmpeg is available; get_video_status() says why.
        """
        return self.wrapper.startRecordingVideo(file_name)

    def stop_video_recording(self):
        """Finish the video. Returns False, with the reason in get_video_status(), if it failed."""
        return self.wrapper.stopRecordingVideo()

    def get_video_status(self):
        return self.wrapper.getVideoStatus()

    def step(self, action, copy=False):
        self.wrapper.step(action, self._reward, self._done)
        if copy:
            return self._reward.copy(), self._done.copy()
        return self._reward, self._done

    def step_and_observe(self, action, update_statistics=True):
        self.wrapper.stepAndObserve(
            action, self._reward, self._done, self._next_observation, update_statistics)
        self._observation, self._next_observation = self._next_observation, self._observation
        return self._reward, self._done, self._observation

    def load_scaling(self, dir_name, iteration, count=1e5):
        mean_file_name = dir_name + "/mean" + str(iteration) + ".csv"
        var_file_name = dir_name + "/var" + str(iteration) + ".csv"
        mean = np.loadtxt(mean_file_name, dtype=np.float32, ndmin=1)
        var = np.loadtxt(var_file_name, dtype=np.float32, ndmin=1)
        if mean.shape != (self.num_obs,) or var.shape != (self.num_obs,):
            raise ValueError(f'Incompatible checkpoint scaling: expected {self.num_obs} observations, '
                             f'got mean {mean.shape} and variance {var.shape}. '
                             'Use a checkpoint trained with the current observation layout.')
        self.mean, self.var, self.count = mean, var, count
        self.wrapper.setObStatistics(self.mean, self.var, self.count)

    def save_scaling(self, dir_name, iteration):
        mean_file_name = dir_name + "/mean" + iteration + ".csv"
        var_file_name = dir_name + "/var" + iteration + ".csv"
        self.wrapper.getObStatistics(self.mean, self.var, self.count)
        np.savetxt(mean_file_name, self.mean)
        np.savetxt(var_file_name, self.var)

    def observe(self, update_statistics=True):
        self.wrapper.observe(self._observation, update_statistics)
        return self._observation

    def observe_critic(self):
        self.wrapper.observeCritic(self._critic_observation)
        return self._critic_observation

    def get_reward_info(self):
        return self.wrapper.getRewardInfo()

    def get_statistic_names(self):
        """Names of the per-environment values get_statistics() returns (empty if none)."""
        return self.wrapper.getStatisticNames()

    def get_statistics(self):
        """[num_envs, len(get_statistic_names())] values for logging, e.g. a curriculum level."""
        statistics = np.zeros([self.num_envs, len(self.get_statistic_names())], dtype=np.float32)
        self.wrapper.getStatistics(statistics)
        return statistics

    @property
    def depth_shape(self):
        """(cameras, height, width) of each environment's depth images; cameras is 0 if none."""
        return (self.wrapper.getDepthCameraCount(), self.wrapper.getDepthHeight(),
                self.wrapper.getDepthWidth())

    def render_depth(self):
        """Render every environment's depth cameras on the GPU in one batch.

        Returns a float32 array of shape [num_envs, cameras, height, width] of noise-free optical
        depths in meters (0 where nothing was hit, rows from the top), reused by the next call.
        """
        cameras, height, width = self.depth_shape
        if getattr(self, '_depth', None) is None:
            self._depth = np.zeros([self.num_envs, cameras * height * width], dtype=np.float32)
        self.wrapper.renderDepth(self._depth)
        return self._depth.reshape(self.num_envs, cameras, height, width)

    def get_reward_names(self):
        return self.wrapper.getRewardNames()

    def reset(self):
        self._reward = np.zeros(self.num_envs, dtype=np.float32)
        self.wrapper.reset()

    def close(self):
        self.wrapper.close()

    def curriculum_callback(self):
        self.wrapper.curriculumUpdate()

    def set_num_threads(self, thread_count):
        self.wrapper.setNumThreads(thread_count)

    @property
    def max_solver_iterations(self):
        """Contact solver iteration limit of the first world."""
        return self.wrapper.getMaxSolverIterations()

    @max_solver_iterations.setter
    def max_solver_iterations(self, iterations):
        self.wrapper.setMaxSolverIterations(iterations)

    @contextmanager
    def training_solver(self, env_cfg):
        """Apply the training limit just for rollout collection."""
        previous = self.max_solver_iterations
        limit = env_cfg.get('training_solver_iterations', previous)
        if limit == previous:
            yield previous
            return
        self.max_solver_iterations = limit
        try:
            yield limit
        finally:
            self.max_solver_iterations = previous

    @property
    def num_envs(self):
        return self.wrapper.getNumOfEnvs()
