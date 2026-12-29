"""2D rocket-booster landing simulation, vectorised over many rockets at once.

Conventions
  x right, h = height of the lowest landing foot above the ground.
  tilt > 0 leans the nose to the right; omega is its rate of change.
  A positive gimbal angle pushes the engine end right, so the nose turns left.

viewer/sim.js is a line-by-line port. tests/test_parity.py checks they agree,
so change both together. All constants live in params.json.
"""
import json
from pathlib import Path

import numpy as np

P = json.loads((Path(__file__).parent / "params.json").read_text())
G0 = 9.80665  # used only to convert Isp to exhaust velocity

# State columns (y is the height of the centre of mass)
# AIR is an accelerometer-style reading: sideways push of the air on the body, in m/s^2.
X, Y, VX, VY, TH, OM, FUEL, THR, GIM, AIR = range(10)
STATE_DIM = 10

# Scenario columns: everything random about one flight, fixed before it starts.
SCENARIO = ["x", "h", "vx", "vy", "tilt", "omega", "fuel", "wind", "gust",
            "ph1", "ph2", "ph3", "push_t", "push_dv", "push_dw"]
S = {name: i for i, name in enumerate(SCENARIO)}

FLYING, LANDED, CRASHED, LOST = 0, 1, 2, 3  # LOST = out of bounds, flipped or timed out

OBS_NAMES = ["position (far)", "position (near)", "height (far)", "height (near)",
             "sideways speed", "vertical speed (far)", "vertical speed (near)",
             "tilt", "turn rate", "throttle", "engine angle", "fuel", "side push of air"]
OBS_DIM, CRITIC_DIM, ACT_DIM = len(OBS_NAMES), len(OBS_NAMES) + 2, 2

DEG = np.pi / 180
# (easy, full) for each quantity. Symmetric quantities are given as a half-range.
EASY = dict(x=8, h=(30, 80), vx=1, vy=(-12, -5), tilt=2 * DEG, omega=1 * DEG,
            fuel=(3500, 4500), wind=0, gust=0, push_dv=0, push_dw=0)
FULL = dict(x=120, h=(300, 600), vx=15, vy=(-60, -30), tilt=15 * DEG, omega=5 * DEG,
            fuel=(3000, 4500), wind=12, gust=5, push_dv=5, push_dw=6 * DEG)


WIND = 1.5  # both controllers are trained or tuned in up to 1.5x this wind (18 m/s steady)


def sample_scenarios(rng, n, difficulty=1.0, wind_scale=1.0, push_scale=1.0):
    """Random starts. difficulty 0..1 (scalar or per-row) blends EASY into FULL."""
    d = np.broadcast_to(np.asarray(difficulty, float), (n,))
    out = np.zeros((n, len(SCENARIO)))

    def mix(a, b):
        return a + (b - a) * d

    for k in ["x", "vx", "tilt", "omega", "wind", "push_dv", "push_dw"]:
        out[:, S[k]] = rng.uniform(-1, 1, n) * mix(EASY[k], FULL[k])
    for k in ["h", "vy", "fuel"]:
        lo, hi = mix(EASY[k][0], FULL[k][0]), mix(EASY[k][1], FULL[k][1])
        out[:, S[k]] = lo + (hi - lo) * rng.uniform(0, 1, n)
    out[:, S["gust"]] = rng.uniform(0, 1, n) * mix(EASY["gust"], FULL["gust"])
    for k in ["ph1", "ph2", "ph3"]:
        out[:, S[k]] = rng.uniform(0, 2 * np.pi, n)
    out[:, S["push_t"]] = rng.uniform(1, 15, n)
    out[:, [S["wind"], S["gust"]]] *= wind_scale
    out[:, [S["push_dv"], S["push_dw"]]] *= push_scale
    return out


def foot_height(y, th):
    return y - P["com_height"] * np.cos(th) - P["leg_half_span"] * np.abs(np.sin(th))


def initial_state(sc):
    s = np.zeros((len(sc), STATE_DIM))
    th = sc[:, S["tilt"]]
    s[:, X], s[:, VX], s[:, VY] = sc[:, S["x"]], sc[:, S["vx"]], sc[:, S["vy"]]
    s[:, Y] = sc[:, S["h"]] - foot_height(0.0, th)
    s[:, TH], s[:, OM], s[:, FUEL] = th, sc[:, S["omega"]], sc[:, S["fuel"]]
    s[:, THR] = P["min_throttle"]
    return s


def wind_at(sc, t, h):
    gust = (0.5 * np.sin(0.5 * t + sc[:, S["ph1"]]) + 0.3 * np.sin(1.3 * t + sc[:, S["ph2"]])
            + 0.2 * np.sin(2.9 * t + sc[:, S["ph3"]]))
    shear = 0.6 + 0.4 * np.clip(h / 200, 0, 1)  # weaker near the ground
    return (sc[:, S["wind"]] + sc[:, S["gust"]] * gust) * shear


def step(s, sc, n, action):
    """Advance one control step (0.05 s). n = steps already flown. Returns new state."""
    s = s.copy()
    dt = P["control_dt"] / P["substeps"]
    t0 = n * P["control_dt"]
    a = np.clip(action, -1, 1)
    thr_cmd = P["min_throttle"] + (1 - P["min_throttle"]) * 0.5 * (a[:, 0] + 1)
    gim_cmd = P["max_gimbal"] * a[:, 1]

    push = (t0 <= sc[:, S["push_t"]]) & (sc[:, S["push_t"]] < t0 + P["control_dt"])
    s[:, VX] += push * sc[:, S["push_dv"]]
    s[:, OM] += push * sc[:, S["push_dw"]]

    for i in range(P["substeps"]):
        th, vx, vy = s[:, TH], s[:, VX], s[:, VY]
        # Engine and gimbal lag behind their commands
        s[:, THR] += (thr_cmd - s[:, THR]) * dt / P["throttle_tau"]
        s[:, GIM] += (gim_cmd - s[:, GIM]) * dt / P["gimbal_tau"]
        thrust = np.where(s[:, FUEL] > 0, s[:, THR] * P["max_thrust"], 0.0)
        mass = P["dry_mass"] + s[:, FUEL]
        s[:, FUEL] = np.maximum(0.0, s[:, FUEL] - thrust / (P["isp"] * G0) * dt)

        # Air drag along and across the body, from the speed relative to the wind
        sin, cos = np.sin(th), np.cos(th)
        rvx = vx - wind_at(sc, t0 + i * dt, foot_height(s[:, Y], th))
        along, across = rvx * sin + vy * cos, rvx * cos - vy * sin
        q = 0.5 * P["air_density"]
        fa = -q * P["cda_axial"] * np.abs(along) * along
        fn = -q * P["cda_normal"] * np.abs(across) * across

        ax = (thrust * np.sin(th + s[:, GIM]) + fa * sin + fn * cos) / mass
        ay = (thrust * np.cos(th + s[:, GIM]) + fa * cos - fn * sin) / mass - P["gravity"]
        inertia = mass * P["length"] ** 2 / 12
        alpha = (P["cp_offset"] * fn - P["com_height"] * thrust * np.sin(s[:, GIM])) / inertia

        s[:, AIR] = fn / mass
        s[:, VX] += ax * dt
        s[:, VY] += ay * dt
        s[:, OM] += alpha * dt
        s[:, X] += s[:, VX] * dt
        s[:, Y] += s[:, VY] * dt
        s[:, TH] += s[:, OM] * dt
    return s


def status(s, n):
    """Outcome after a step. n = steps flown so far."""
    h = foot_height(s[:, Y], s[:, TH])
    ok = ((np.abs(s[:, VY]) <= P["land_max_vy"]) & (np.abs(s[:, VX]) <= P["land_max_vx"])
          & (np.abs(s[:, TH]) <= P["land_max_tilt"]) & (np.abs(s[:, OM]) <= P["land_max_omega"])
          & (np.abs(s[:, X]) <= P["land_max_x"]) & (s[:, FUEL] > 0))
    lost = ((np.abs(s[:, X]) > P["bound_x"]) | (h > P["bound_h"]) | (np.abs(s[:, TH]) > np.pi / 2)
            | (n * P["control_dt"] >= P["max_time"] - 1e-9))
    return np.where(h <= 0, np.where(ok, LANDED, CRASHED), np.where(lost, LOST, FLYING))


def observe(s):
    """What the network sees. It is not told the wind, only how hard the air pushes its side.
    New inputs go last, so networks trained with fewer inputs still load."""
    h = foot_height(s[:, Y], s[:, TH])
    return np.stack([
        s[:, X] / 100, np.tanh(s[:, X] / 10), h / 200, np.tanh(h / 20),
        s[:, VX] / 15, s[:, VY] / 30, np.tanh(s[:, VY] / 5),
        s[:, TH] * 4, s[:, OM] * 5,
        s[:, THR] * 2 - 1, s[:, GIM] / P["max_gimbal"], s[:, FUEL] / P["max_fuel"],
        np.sign(s[:, AIR]) * np.sqrt(np.abs(s[:, AIR]))], axis=1)


def fly(controller, sc):
    """Fly every scenario to its end. controller(state) -> action. Returns final state, status, steps."""
    s = initial_state(sc)
    final, stat, steps = s.copy(), np.zeros(len(sc), int), np.zeros(len(sc), int)
    idx = np.arange(len(sc))
    n = 0
    while len(idx):
        s = step(s, sc, n, controller(s))
        n += 1
        st = status(s, n)
        done = st != FLYING
        final[idx[done]], stat[idx[done]], steps[idx[done]] = s[done], st[done], n
        s, sc, idx = s[~done], sc[~done], idx[~done]
    return final, stat, steps
