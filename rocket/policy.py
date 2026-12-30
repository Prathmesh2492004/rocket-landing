"""Load a trained network and use it as a controller."""
import numpy as np

from .sim import observe


def load(path):
    d = np.load(path)
    return [d[f"p{i}"].astype(np.float64) for i in range(int(d["count"]))]


def forward(params, x):
    x = x[:, :params[0].shape[0]]  # older networks have fewer inputs
    last = len(params) // 2 - 1
    for i in range(last + 1):
        x = x @ params[2 * i] + params[2 * i + 1]
        if i < last:
            x = np.tanh(x)
    return x


def controller(params):
    return lambda s: np.clip(forward(params, observe(s)), -1, 1)
