import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
from ruamel.yaml import YAML

from raisimGymTorch.env.RaisimGymVecEnv import RaisimGymVecEnv
from raisimGymTorch.env.bin import rsg_anymal_terrain


class TerrainTest(unittest.TestCase):
    def make_env(self, balanced=True, *, iteration=0, terrain=None, state=None, max_time=4.,
                 height_scan=None, **command):
        root = Path(__file__).resolve().parents[1]
        yaml = YAML()
        cfg = yaml.load(root / 'raisimGymTorch/env/envs/rsg_anymal_terrain/cfg.yaml')['environment']
        cfg.update(render=False, num_envs=11, num_threads=3, balance_steps=balanced,
                   curriculum_iteration=iteration, max_time=max_time)
        if state is not None:
            cfg['terrain_state'] = state
        if height_scan is not None:
            cfg['height_scan'] = height_scan
        cfg['command'].update(command)
        cfg['terrain']['randomize_every_n'] = 1
        cfg['terrain'].update(terrain or {})
        stream = io.StringIO()
        yaml.dump(cfg, stream)
        impl = rsg_anymal_terrain.RaisimGymEnv(str(root.parent / 'rsc'), stream.getvalue())
        env = RaisimGymVecEnv(impl, seed=7)
        self.addCleanup(env.close)
        return env

    def test_foot_rings_and_forward_preview_on_a_slope(self):
        # A 2x2 heightmap consists of two planar triangles. The first seeded
        # robot and its entire scan are on one of them.
        env = self.make_env(terrain=dict(samples=2, step_size=dict(min=0., max=0.)))
        env.reset()
        scan = env.observe(False)[0, 33:-3]
        feet = scan[:52].reshape(4, 13)
        preview = scan[52:].reshape(5, 3)
        # Fit base-to-ground distance in heading coordinates from the preview.
        xy = np.array([(x, y) for x in np.linspace(.7, 1.5, 5) for y in (-.35, 0., .35)])
        plane = np.column_stack((xy, np.ones(len(xy))))
        coeff = np.linalg.lstsq(plane, preview.ravel(), rcond=None)[0]
        np.testing.assert_allclose(plane @ coeff, preview.ravel(), atol=1e-7)
        self.assertGreater(np.linalg.norm(coeff[:2]), 1e-5)
        # Projected sphere centers from the ANYmal URDF in the reset pose.
        centers = np.array([[.4513, .2599], [.4513, -.2599], [-.4513, .2599], [-.4513, -.2599]])
        np.testing.assert_allclose(feet[:, 0], centers @ coeff[:2] + coeff[2], atol=5e-7)
        offsets = []
        for radius, count in [(.12, 4), (.34, 8)]:
            a = np.arange(count) * (2 * np.pi / count)
            offsets.extend(radius * np.column_stack((np.cos(a), np.sin(a))))
        expected = feet[:, :1] + np.array(offsets) @ coeff[:2]
        np.testing.assert_allclose(feet[:, 1:], expected, atol=1e-7)

    def test_grid_and_feet_preserve_robot_state_and_commands(self):
        grid = self.make_env(height_scan='grid')
        feet = self.make_env()
        self.assertEqual(grid.num_obs, 71)
        self.assertEqual(feet.num_obs, 103)
        grid.reset()
        feet.reset()
        action = np.zeros((grid.num_envs, grid.num_acts), dtype=np.float32)
        for _ in range(10):
            grid.step(action)
            feet.step(action)
            old, new = grid.observe(False), feet.observe(False)
            np.testing.assert_allclose(old[:, :33], new[:, :33], atol=1e-6)
            np.testing.assert_allclose(old[:, -3:], new[:, -3:], atol=1e-6)

    def test_command_switch_scores_the_previous_target(self):
        env = self.make_env(resample_time=0.02, standing_probability=0.)
        self.assertEqual(env.num_obs, 103)
        env.reset()
        target = env.observe(False)[:, -3:].copy()
        np.testing.assert_allclose(target, env.get_statistics()[:, :3], atol=1e-6)
        self.assertTrue(np.all((target[:, 0] >= 1.) & (target[:, 0] <= 1.8)))
        self.assertTrue(np.all(np.abs(target[:, 1:]) <= [0.3, 0.5]))
        actions = np.zeros((env.num_envs, env.num_acts), dtype=np.float32)
        for step in range(2):
            reward, done, obs = env.step_and_observe(actions, False)
            self.assertFalse(done.any())
            if step == 0:
                np.testing.assert_allclose(obs[:, -3:], target, atol=1e-6)
            else:
                self.assertFalse(np.array_equal(obs[:, -3:], target))
            np.testing.assert_allclose(obs[:, -3:], env.get_statistics()[:, :3], atol=1e-6)
            terms = dict(zip(env.get_reward_names(), env.get_reward_info().T))
            error = np.square(obs[:, 15:17] - target[:, :2]).sum(axis=1)
            scale = np.maximum(1., np.square(target[:, :2]).sum(axis=1))
            np.testing.assert_allclose(terms['trackLinearVelocity'], np.exp(-4 * error / scale), atol=1e-6)
            np.testing.assert_allclose(terms['trackYawRate'],
                                       0.5 * np.exp(-4 * np.square(obs[:, 20] - target[:, 2])), atol=1e-6)
            np.testing.assert_allclose(reward, sum(terms.values()), atol=1e-6)

    def test_fixed_and_standing_commands(self):
        fixed = dict(forward=1.25, lateral=-0.3, yaw_rate=0.7)
        for config, target in [({'fixed': fixed}, [1.25, -0.3, 0.7]),
                               ({'standing_probability': 1.}, [0., 0., 0.])]:
            env = self.make_env(resample_time=0.01, **config)
            for _ in range(2):
                env.reset()
                env.step(np.zeros((env.num_envs, env.num_acts), dtype=np.float32))
                np.testing.assert_allclose(env.observe(False)[:, -3:], np.tile(target, (env.num_envs, 1)), atol=1e-6)

    def test_rejects_old_checkpoint_scaling(self):
        env = self.make_env()
        with tempfile.TemporaryDirectory() as directory:
            np.savetxt(Path(directory) / 'mean100.csv', np.zeros(68))
            np.savetxt(Path(directory) / 'var100.csv', np.ones(68))
            with self.assertRaisesRegex(ValueError, 'expected 103 observations'):
                env.load_scaling(directory, 100)

    def test_command_curriculum_and_resume(self):
        env = self.make_env()
        env.reset()
        initial = env.get_statistics()[:, 0]
        self.assertTrue(np.all((initial >= 1.) & (initial <= 1.8)))
        env.curriculum_callback()
        resumed = self.make_env(iteration=1)
        resumed.reset()
        # The same random samples stretch from a fixed floor to the new maximum.
        expected = 1. + (initial - 1.) * (3.6 * 0.5 ** 0.999 - 1.) / 0.8
        np.testing.assert_allclose(resumed.get_statistics()[:, 0], expected, atol=1e-6)
        env.seed(7)
        env.reset()
        np.testing.assert_array_equal(env.get_statistics()[:, :3], resumed.get_statistics()[:, :3])

    def test_shared_terrain_promotion_resume_and_cap(self):
        config = dict(terrain=dict(randomize_every_n=2, levels=2), max_time=0.01,
                      fixed=dict(forward=0., lateral=0., yaw_rate=0.))
        env = self.make_env(**config)
        actions = np.zeros((env.num_envs, env.num_acts), dtype=np.float32)

        def rollout(current, level, attempts):
            current.reset()
            current.step(actions)
            current.curriculum_callback()
            stats = dict(zip(current.get_statistic_names(), current.get_statistics().T))
            np.testing.assert_array_equal(stats['terrainLevel'], level)
            np.testing.assert_array_equal(stats['successRate'], 1.)
            np.testing.assert_array_equal(stats['terrainAttempts'], attempts)
            np.testing.assert_array_equal(stats['terrainSuccesses'], attempts)

        rollout(env, 0, env.num_envs)
        resumed = self.make_env(**config, iteration=1,
                                state=dict(level=0, attempts=env.num_envs, successes=env.num_envs))
        for current in (env, resumed):
            rollout(current, 1, 0)
            current.seed(12)
            current.reset()
        np.testing.assert_array_equal(env.observe(False), resumed.observe(False))
        rollout(env, 1, env.num_envs)
        rollout(env, 1, 0)

    def test_incomplete_or_poorly_tracked_rollouts_hold_level(self):
        for duration, forward, yaw in [(0.02, 0., 0.), (0.01, 2., 0.), (0.01, 0., 1.)]:
            env = self.make_env(max_time=duration, fixed=dict(forward=forward, lateral=0., yaw_rate=yaw))
            env.reset()
            env.step(np.zeros((env.num_envs, env.num_acts), dtype=np.float32))
            env.curriculum_callback()
            stats = dict(zip(env.get_statistic_names(), env.get_statistics().T))
            np.testing.assert_array_equal(stats['terrainLevel'], 0)
            np.testing.assert_array_equal(stats['successRate'], 0.)

    def test_terrain_threshold_includes_previous_rollouts(self):
        # Four batches of 11 are already recorded. The final 11 successes
        # put the whole map just below or exactly at the 80% cutoff.
        for previous, expected_level in [(32, 0), (33, 1)]:
            env = self.make_env(iteration=4, terrain=dict(randomize_every_n=5),
                                state=dict(level=0, successes=previous, attempts=44),
                                max_time=0.01, fixed=dict(forward=0., lateral=0., yaw_rate=0.))
            env.reset()
            env.step(np.zeros((env.num_envs, env.num_acts), dtype=np.float32))
            env.curriculum_callback()
            stats = dict(zip(env.get_statistic_names(), env.get_statistics().T))
            np.testing.assert_allclose(stats['successRate'], (previous + 11) / 55)
            np.testing.assert_array_equal(stats['terrainLevel'], expected_level)

    def test_training_solver_restores_evaluation_limit(self):
        env = self.make_env(True)
        self.assertEqual(env.max_solver_iterations, 150)
        tasks = Path(__file__).resolve().parents[1] / 'raisimGymTorch/env/envs'
        for task in ('rsg_anymal', 'rsg_anymal_terrain', 'rsg_anymal_depth'):
            with self.subTest(task=task):
                cfg = YAML().load(tasks / task / 'cfg.yaml')['environment']
                with env.training_solver(cfg):
                    env.reset()
                    env.curriculum_callback()
                    self.assertEqual(env.max_solver_iterations, 50)
                self.assertEqual(env.max_solver_iterations, 150)

    def test_training_solver_handles_missing_limit_and_interrupted_rollout(self):
        env = self.make_env(True)
        env.max_solver_iterations = 75
        with env.training_solver({}):
            self.assertEqual(env.max_solver_iterations, 75)
        with self.assertRaises(RuntimeError):
            with env.training_solver({'training_solver_iterations': 50}):
                raise RuntimeError('interrupted rollout')
        self.assertEqual(env.max_solver_iterations, 75)
        with self.assertRaises(ValueError):
            env.max_solver_iterations = 0
        self.assertEqual(env.max_solver_iterations, 75)

    def test_balancing_preserves_trajectories(self):
        reference = self.make_env(False)
        balanced = self.make_env(True)
        rng = np.random.default_rng(42)
        resets = 0
        for fused in (False, True):
            reference.max_solver_iterations = balanced.max_solver_iterations = 50 if fused else 150
            reference.reset()
            balanced.reset()
            np.testing.assert_array_equal(reference.observe(), balanced.observe())
            for _ in range(200):
                action = rng.standard_normal((reference.num_envs, reference.num_acts), dtype=np.float32)
                reward, done = reference.step(action)
                obs = reference.observe()
                if fused:
                    actual_reward, actual_done, actual_obs = balanced.step_and_observe(action)
                else:
                    actual_reward, actual_done = balanced.step(action)
                    actual_obs = balanced.observe()
                np.testing.assert_array_equal(actual_reward, reward)
                np.testing.assert_array_equal(actual_done, done)
                np.testing.assert_array_equal(actual_obs, obs)
                np.testing.assert_array_equal(balanced.get_reward_info(), reference.get_reward_info())
                resets += np.count_nonzero(done)
            if not fused:
                reference.curriculum_callback()
                balanced.curriculum_callback()
        self.assertGreater(resets, 0)
