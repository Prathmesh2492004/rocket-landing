"""A small neural network with hand-written backpropagation, in plain numpy."""
import numpy as np


class MLP:
    """Fully connected layers with tanh between them and a linear output."""

    def __init__(self, sizes, rng, out_scale=1.0, dtype=np.float32):
        self.params = []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            q, _ = np.linalg.qr(rng.standard_normal((max(a, b), min(a, b))))  # orthogonal start
            w = (q if a >= b else q.T) * (out_scale if i == len(sizes) - 2 else np.sqrt(2))
            self.params += [w.astype(dtype), np.zeros(b, dtype)]

    def forward(self, x, keep=False):
        acts = [x]
        last = len(self.params) // 2 - 1
        for i in range(last + 1):
            x = x @ self.params[2 * i] + self.params[2 * i + 1]
            if i < last:
                x = np.tanh(x)
            acts.append(x)
        return (x, acts) if keep else x

    def backward(self, acts, grad_out):
        """Gradient of the loss for every weight, given its gradient at the output."""
        grads = [None] * len(self.params)
        g = grad_out
        for i in reversed(range(len(self.params) // 2)):
            grads[2 * i], grads[2 * i + 1] = acts[i].T @ g, g.sum(0)
            if i:
                g = (g @ self.params[2 * i].T) * (1 - acts[i] ** 2)  # tanh' = 1 - tanh^2
        return grads


class Adam:
    def __init__(self, params):
        self.params, self.t = params, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads, lr, max_norm=0.5):
        norm = np.sqrt(sum(float((g * g).sum()) for g in grads))
        scale = min(1.0, max_norm / (norm + 1e-8))
        self.t += 1
        for p, m, v, g in zip(self.params, self.m, self.v, grads):
            g = g * scale
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-6)


def policy_loss_grad(mean, log_std, act, old_logp, adv, clip, ent_coef):
    """PPO clipped loss, with its gradients for the action means and log_std."""
    n = len(act)
    z = (act - mean) / np.exp(log_std)
    logp = (-0.5 * z * z - log_std - 0.5 * np.log(2 * np.pi)).sum(1)
    ratio = np.exp(np.clip(logp - old_logp, -20, 20))
    clipped = np.clip(ratio, 1 - clip, 1 + clip)
    loss = -np.minimum(ratio * adv, clipped * adv).mean() - ent_coef * log_std.sum()
    # Where the clip is active the gradient is zero: that is what keeps updates small.
    active = ratio * adv <= clipped * adv
    dlogp = (-(ratio * adv) * active / n)[:, None]
    g_mean = dlogp * z / np.exp(log_std)
    g_log_std = (dlogp * (z * z - 1)).sum(0) - ent_coef
    return loss, g_mean, g_log_std, logp, ratio
