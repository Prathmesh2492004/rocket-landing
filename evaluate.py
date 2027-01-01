"""Compare the network with the hand-written controller on fixed, unseen starts.
   py -3.14 evaluate.py [runs/wind/best.npz]

The earlier versions of both, which could not feel the air, fly the same starts too.

All fly exactly the same flights. These seeds are used nowhere else: training uses seed 0,
checkpoint choice uses 555 and baseline tuning uses 7 and 8.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rocket import baseline, policy, sim
from rocket.sim import FUEL, OM, P, TH, VX, VY, X

HERE = Path(__file__).parent
N = 2000
CONDITIONS = {
    "Standard wind": dict(seed=30001),
    "1.5x wind (hardest trained)": dict(seed=30002, wind_scale=1.5),
    "2x wind (beyond training)": dict(seed=30003, wind_scale=2.0),
    "2.5x wind (beyond training)": dict(seed=30004, wind_scale=2.5),
    "3x harder push (beyond training)": dict(seed=30005, push_scale=3.0),
}


def interval(k, n, z=1.96):
    """95% Wilson interval: the range the true success rate plausibly lies in."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(0, mid - half)), float(min(1, mid + half))]


def measure(control, sc):
    f, st, steps = sim.fly(control, sc)
    ok, down = st == sim.LANDED, (st == sim.LANDED) | (st == sim.CRASHED)
    a = np.abs(f)
    crash = st == sim.CRASHED
    stats = lambda v: dict(median=float(np.median(v)), p95=float(np.percentile(v, 95))) if len(v) else None
    return dict(
        flights=len(sc), landed=int(ok.sum()), success=float(ok.mean()), interval=interval(int(ok.sum()), len(sc)),
        # Speed and tilt cover every touchdown, crashes included, so failures are not hidden.
        touchdown_speed=stats(np.hypot(f[down, VX], f[down, VY])), tilt_deg=stats(np.degrees(a[down, TH])),
        off_centre=stats(a[down, X]),
        fuel_used_mean=float((sc[ok, sim.S["fuel"]] - f[ok, FUEL]).mean()) if ok.any() else None,
        flight_seconds_mean=float(steps[ok].mean() * P["control_dt"]) if ok.any() else None,
        # One crash can break several limits, so these can add up to more than the failures.
        failures=dict(too_fast_down=int((crash & (a[:, VY] > P["land_max_vy"])).sum()),
                      sliding=int((crash & (a[:, VX] > P["land_max_vx"])).sum()),
                      leaning=int((crash & (a[:, TH] > P["land_max_tilt"])).sum()),
                      still_turning=int((crash & (a[:, OM] > P["land_max_omega"])).sum()),
                      missed_pad=int((crash & (a[:, X] > P["land_max_x"])).sum()),
                      no_fuel=int((crash & (f[:, FUEL] <= 0)).sum()), lost=int((st == sim.LOST).sum()))), ok, f


def run_condition(job):
    path, kw = job
    kw = dict(kw)
    sc = sim.sample_scenarios(np.random.default_rng(kw.pop("seed")), N, **kw)
    old = baseline.load_gains("gains_no_air")
    pilots = {"Network": policy.controller(policy.load(path)), "Hand-written": baseline.baseline_action,
              "Network, before": policy.controller(policy.load(HERE / "runs" / "main" / "best.npz")),
              "Hand-written, before": lambda s: baseline.baseline_action(s, old)}
    return {who: measure(c, sc) for who, c in pilots.items()}


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs" / "wind" / "best.npz"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one core per process
    with ProcessPoolExecutor(3) as pool:
        measured = list(pool.map(run_condition, [(path, kw) for kw in CONDITIONS.values()]))
    res = {}
    lines = ["| Condition | Controller | Landed | 95% range | Touchdown speed, median / 95th | Tilt, median / 95th | Fuel used |",
             "|---|---|---|---|---|---|---|"]
    fails = ["| Condition | Controller | Failed | Too fast | Sliding | Leaning | Still turning | Missed pad | No fuel | Lost control |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for cond, by_pilot in zip(CONDITIONS, measured):
        row, oks, fs = {}, {}, {}
        for who, (m, ok, f) in by_pilot.items():
            oks[who], fs[who] = ok, f
            row[who] = m
            lo, hi = m["interval"]
            v, t = m["touchdown_speed"], m["tilt_deg"]
            lines.append(f"| {cond} | {who} | {m['landed']} of {N} ({m['success']:.1%}) | {lo:.1%} to {hi:.1%} "
                         f"| {v['median']:.2f} / {v['p95']:.2f} m/s | {t['median']:.1f}° / {t['p95']:.1f}° | {m['fuel_used_mean']:.0f} kg |")
            fails.append(f"| {cond} | {who} | {N - m['landed']} | " + " | ".join(str(x) for x in m["failures"].values()) + " |")
        both = oks["Network"] & oks["Hand-written"]
        # Fuel is only fair to compare on flights both landed.
        row["fuel_saved_by_network_when_both_land"] = float((fs["Network"][both, FUEL] - fs["Hand-written"][both, FUEL]).mean())
        res[cond] = row
    note = f"Fuel compares landed flights only. On flights both landed in standard wind, the network used " \
           f"{res['Standard wind']['fuel_saved_by_network_when_both_land']:.0f} kg less on average."
    text = "\n".join(lines) + "\n\n" + note + "\n\n" + "\n".join(fails) + "\n"
    (HERE / "results" / "evaluation.json").write_text(json.dumps(dict(network=str(path), results=res), indent=2))
    (HERE / "results" / "evaluation.md").write_text(text, encoding="utf8")
    sys.stdout.reconfigure(encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
