import tempfile
import unittest
from unittest.mock import Mock

import torch
from torch import nn

from raisimGymTorch.algo.ppo import PPO, RolloutStorage, module


class PPOTrainingTest(unittest.TestCase):
    def test_policy_gain_preserves_hidden_weights_and_rng(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            original = module.MLP([16, 8], nn.ReLU, 5, 3)
            state = torch.get_rng_state()
            torch.manual_seed(17)
            policy = module.MLP([16, 8], nn.ReLU, 5, 3, policy_output_gain=0.01)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for a, b in zip(original.architecture[:-1].parameters(), policy.architecture[:-1].parameters()):
            self.assertTrue(torch.equal(a, b))
        head = policy.architecture[-1]
        torch.testing.assert_close(head.weight @ head.weight.T, torch.eye(3) * 1e-4, atol=1e-9, rtol=1e-5)
        self.assertEqual(torch.count_nonzero(head.bias), 0)
        policy.load_state_dict(original.state_dict())

    def test_permutation_keeps_all_fields_aligned(self):
        for shared in (True, False):
            s = RolloutStorage(3, 3, [2], [2] if shared else [4], [1], 'cpu', shared)
            fields = (s.actor_obs_tc, s.critic_obs_tc, s.actions_tc, s.sigma_tc, s.mu_tc,
                      s.values_tc, s.advantages_tc, s.returns_tc, s.actions_log_prob_tc)
            for i, tensor in enumerate(fields):
                tensor.flatten(0, 1).copy_(torch.arange(9)[:, None] + 10 * i)
            order = torch.tensor([7, 0, 6, 3, 2, 8, 1, 5, 4])
            batches = list(s.mini_batch_generator_shuffle(2, order))
            self.assertEqual(len(batches), 2)
            self.assertEqual(batches[0][0] is batches[0][1], shared)
            for original, parts in zip(fields, zip(*batches)):
                self.assertTrue(torch.equal(torch.cat(parts), original.flatten(0, 1)[order[:8]]))

    def test_shuffle_changes_each_epoch_without_consuming_rollout_rng(self):
        with tempfile.TemporaryDirectory() as log_dir:
            actor = module.Actor(module.MLP([8], nn.ReLU, 4, 2),
                                 module.MultivariateGaussianDiagonalCovariance(2, 4, 1., Mock()))
            critic = module.Critic(module.MLP([8], nn.ReLU, 4, 1))
            ppo = PPO(actor, critic, 4, 8, 3, 2, shuffle_batch=True, shuffle_seed=17,
                      shared_observations=True, log_dir=log_dir)
            try:
                ppo._minibatch_step = Mock(return_value=(None, None))
                rng = torch.get_rng_state()
                expected = torch.Generator().manual_seed(17)
                address = ppo.permutations.data_ptr()
                for _ in range(2):
                    ppo._train_step(False)
                    self.assertEqual(ppo.permutations.data_ptr(), address)
                    for row in ppo.permutations:
                        self.assertTrue(torch.equal(row, torch.randperm(32, generator=expected)))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            finally:
                ppo.writer.close()


if __name__ == '__main__':
    unittest.main()
