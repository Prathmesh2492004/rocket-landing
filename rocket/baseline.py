"""Hand-written controller: the honest thing for the network to beat.

Three classic loops, no learning in the control law:
  1. fall along a speed profile that a constant deceleration would give;
  2. lean towards the pad in proportion to position and sideways speed,
     and against the push of the air it feels;
  3. steer the engine to hold that lean.
Its gains are tuned by search (tune_baseline.py) on the same kind of random starts
the network trains on, so it is not a strawman.
"""
import json
from pathlib import Path

import numpy as np

from .sim import AIR, FUEL, GIM, OM, P, TH, VX, VY, X, Y, foot_height

GAINS_FILE = Path(__file__).parent / "baseline_gains.json"
DEFAULT = dict(decel=5.0, touch_v=1.0, k_vy=1.5, k_x=0.08, k_vx=0.55,
               max_lean=0.25, k_th=2.5, k_om=2.5, k_air=1.0)


def load_gains(which="gains"):
    return json.loads(GAINS_FILE.read_text())[which] if GAINS_FILE.exists() else DEFAULT


def baseline_action(s, k=None):
    k = k or load_gains()
    h = np.maximum(foot_height(s[:, Y], s[:, TH]), 0.0)
    v_ref = -np.sqrt(k["touch_v"] ** 2 + 2 * k["decel"] * h)
    acc = P["gravity"] + k["k_vy"] * (v_ref - s[:, VY]) + k["decel"] * (s[:, VY] < 0.7 * v_ref)
    mass = P["dry_mass"] + s[:, FUEL]
    thr = np.clip(mass * acc / (P["max_thrust"] * np.maximum(np.cos(s[:, TH]), 0.5)),
                  P["min_throttle"], 1.0)
    acc_x = -k["k_x"] * s[:, X] - k["k_vx"] * s[:, VX] - k["k_air"] * s[:, AIR]
    lean = np.clip(acc_x * mass / (thr * P["max_thrust"]), -k["max_lean"], k["max_lean"])
    gim = np.clip(k["k_th"] * (s[:, TH] - lean) + k["k_om"] * s[:, OM], -1.0, 1.0)
    return np.stack([2 * (thr - P["min_throttle"]) / (1 - P["min_throttle"]) - 1, gim], axis=1)
