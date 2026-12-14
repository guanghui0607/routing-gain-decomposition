"""CPU-only synthetic tests: no downloaded encoder, no benchmark model training."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from proteus_aligned_core import (
    Config, PercentileEMA, Policy, dropout_free_training, evaluate, make_scoring_costs,
    reward, target_response, train_policy, update_dual,
)
from proteus_aligned import keyed_prompts, query_split


class Components(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_percentiles_and_ema_not_minmax(self):
        n = PercentileEMA(decay=0.5, low=25, high=75)
        n.update([0, 1, 2, 3, 100])
        self.assertEqual((n.lower, n.upper), (1, 3))
        n.update([2, 3, 4, 5, 200])
        self.assertEqual((n.lower, n.upper), (2, 4))
        np.testing.assert_allclose(n.normalize([0, 2, 3, 4, 10]), [0, 0, .5, 1, 1])
        state = n.state_dict().copy()
        n.normalize(torch.tensor([0., 3., 20.]))
        self.assertEqual(n.state_dict(), state)

    def test_constant_cost_and_invalid_cost(self):
        n = PercentileEMA()
        n.update([3, 3])
        self.assertTrue(np.isfinite(n.normalize([3, 3])).all())
        for bad in ([float("nan")], [-1], []):
            with self.assertRaises(ValueError):
                n.update(bad)

    def test_gamma_initialization_and_beta_exploration(self):
        p = Policy(3)
        self.assertAlmostEqual(p.gamma().item(), 3, places=6)
        self.assertTrue(p.b.requires_grad)
        with torch.no_grad():
            p.ab.weight.zero_()
            p.ab.bias.fill_(-2)
        a, b, _ = p(torch.zeros(4, 256), torch.ones(4)*.9, torch.ones(4))
        self.assertTrue(((a > 0) & (a < 1)).all())
        self.assertTrue(((b > 0) & (b < 1)).all())

    def test_equation_two_and_reward_are_separate(self):
        p = Policy(2)
        with torch.no_grad():
            p.b.copy_(torch.tensor([.2, .8]))
        pred = torch.tensor([[.4, .6]])
        mu = torch.tensor([.5])
        costs = torch.tensor([.01, .1])
        expected = pred+.5*p.b-(.5**3)*costs
        torch.testing.assert_close(p.scores(pred, mu, costs), expected)
        n = PercentileEMA()
        n.update([.01, .1])
        torch.testing.assert_close(make_scoring_costs(costs, "raw", n), costs)
        y, c = torch.tensor([1.]), torch.tensor([.2])
        actual = reward(y, c, .9, 2, (.85, .95))
        target = np.exp(1)*(1-.2)+2*(1-.9)
        self.assertAlmostEqual(actual.item(), target, places=5)
        self.assertGreater(update_dual(1, .9, .8), 1)
        self.assertLess(update_dual(1, .9, .95), 1)
        self.assertEqual(update_dual(0, .9, 1), 0)

    def test_validation_is_read_only_and_metrics_differ(self):
        p = Policy(2)
        with torch.no_grad():
            p.b.zero_()
        pred = torch.tensor([[1., 0.]]*4)
        y = torch.tensor([[1., 0.]]*3+[[0., 1.]])
        n = PercentileEMA()
        n.update([.01, .02])
        state = n.state_dict().copy()
        rows = evaluate(p, torch.zeros(4, 256), pred, y, torch.tensor([.01, .02]),
                        np.array(["large"]*3+["small"]), [.85, .91], n, "raw")
        self.assertEqual(rows[0]["micro"], 75)
        self.assertEqual(rows[0]["macro"], 50)
        self.assertEqual(n.state_dict(), state)
        rows[1]["mu_mean"] = rows[0]["mu_mean"]
        stats = target_response(rows)
        self.assertIsNone(stats["tau_mu_mean_correlation"])
        self.assertEqual(stats["mu_target_range"], 0)

    def test_ppo_gradients_boost_gamma_and_saved_validation(self):
        p = Policy(2)
        z = torch.randn(32, 256)
        pred = torch.tensor([[.5, .5]]*32)
        y = torch.tensor([[0., 1.]]*32)
        def validation(pol, norm, dual):
            return (0., float(norm.updates)), {"saw_validation": True}
        with contextlib.redirect_stdout(io.StringIO()):
            r = train_policy(p, z, pred, y, torch.tensor([.001, .1]),
                             (.85, .91), Config(steps=10, validation_every=5,
                                               ppo_epochs=2),
                             validation=validation)
        self.assertGreater(r["boost_max_change"], 0)
        self.assertNotEqual(r["gamma_change"], 0)
        self.assertIsNotNone(r["best_state"])
        self.assertEqual(len(r["validation_history"]), 2)
        self.assertTrue(all(torch.isfinite(x).all() for x in p.parameters()))

    def test_joint_gradients_flow(self):
        p = Policy(2)
        features = torch.nn.Linear(8, 256)
        perf = torch.nn.Linear(256, 2)
        x = torch.randn(16, 8)
        old = features.weight.detach().clone()
        def joint(idx):
            z = features(x[idx])
            lg = perf(z)
            return z, lg.sigmoid(), lg.square().mean()
        groups = [{"params": list(features.parameters())+list(perf.parameters()),
                   "lr": 1e-3}]
        with contextlib.redirect_stdout(io.StringIO()):
            train_policy(p, torch.zeros(16, 256), torch.ones(16, 2)*.5,
                         torch.tensor([[0., 1.]]*16), torch.tensor([.001, .1]),
                         (.85, .91), Config(steps=2, ppo_epochs=2),
                         joint_features=joint, extra_parameter_groups=groups)
        self.assertFalse(torch.equal(features.weight.detach(), old))

    def test_dropout_free_checkpointing_mode(self):
        net = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(.5))
        dropout_free_training(net)
        self.assertTrue(net.training)
        self.assertTrue(net[0].training)
        self.assertFalse(net[1].training)
        x = torch.ones(2, 3)
        torch.testing.assert_close(net(x), net(x))

    def test_keyed_inputs_not_positional_and_fail_on_missing(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"prompts.jsonl"
            # Test fixture writes are generated artifacts, not source edits.
            path.write_text(json.dumps({"key": "b", "prompt": "B"})+"\n"
                            +json.dumps({"key": "a", "prompt": "A"})+"\n")
            self.assertEqual(keyed_prompts(["a", "b"], path), ["A", "B"])
            with self.assertRaises(ValueError):
                keyed_prompts(["missing"], path)

    def test_paper_split_disjoint_reproducible(self):
        a, b, c = query_split(100, 42)
        self.assertEqual(tuple(map(len, (a, b, c))), (70, 15, 15))
        self.assertFalse(set(a) & set(b) or set(b) & set(c) or set(a) & set(c))
        self.assertEqual(len(set(a) | set(b) | set(c)), 100)
        for x, y in zip((a, b, c), query_split(100, 42)):
            np.testing.assert_array_equal(x, y)


if __name__ == "__main__":
    unittest.main()
