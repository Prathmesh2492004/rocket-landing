"""Check the hand-written gradients against numerical ones."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from rocket.nn import MLP, policy_loss_grad


class Gradients(unittest.TestCase):
    def test_backprop_matches_finite_differences(self):
        rng = np.random.default_rng(0)
        net = MLP([5, 7, 6, 2], rng, dtype=np.float64)
        log_std = np.array([-0.5, -0.9])
        x, act = rng.standard_normal((40, 5)), rng.standard_normal((40, 2))
        adv = rng.standard_normal(40)
        old = policy_loss_grad(net.forward(x), log_std, act, 0, adv, 0.2, 0.01)[3] + 0.3 * rng.standard_normal(40)
        loss = lambda: policy_loss_grad(net.forward(x), log_std, act, old, adv, 0.2, 0.01)[0]
        mean, acts = net.forward(x, keep=True)
        _, gm, gs, _, _ = policy_loss_grad(mean, log_std, act, old, adv, 0.2, 0.01)
        for p, g in zip(net.params + [log_std], net.backward(acts, gm) + [gs]):
            for i in np.ndindex(p.shape):
                keep, e = p[i], 1e-6
                p[i] = keep + e; up = loss()
                p[i] = keep - e; down = loss()
                p[i] = keep
                self.assertAlmostEqual((up - down) / (2 * e), g[i], places=6)


if __name__ == "__main__":
    unittest.main()
