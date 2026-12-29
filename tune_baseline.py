"""Tune the hand-written controller's gains with the cross-entropy method."""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from rocket import baseline, sim
from rocket.sim import WIND


def score(job):
    gains, sc = job
    f, st, _ = sim.fly(lambda s: baseline.baseline_action(s, gains), sc)
    # Success first; near misses still rank above disasters so the search has a slope to climb.
    miss = (np.minimum(np.abs(f[:, sim.VY]) / 20, 1) + np.minimum(np.abs(f[:, sim.X]) / 100, 1)
            + np.minimum(np.abs(f[:, sim.TH]), 1) + np.minimum(np.abs(f[:, sim.VX]) / 10, 1))
    return (st == sim.LANDED).mean() - 0.1 * miss.mean()


def main():
    with ProcessPoolExecutor(4) as pool:
        tune(pool)


def tune(pool):
    rng = np.random.default_rng(7)
    names = list(baseline.DEFAULT)
    mean, std = np.log([baseline.DEFAULT[k] for k in names]), np.full(len(names), 0.5)
    for it in range(22):
        sc = sim.sample_scenarios(rng, 400, wind_scale=WIND)
        pop = mean + std * rng.standard_normal((40, len(names)))
        pop[0] = mean
        sc_ = list(pool.map(score, [(dict(zip(names, np.exp(p))), sc) for p in pop]))
        elite = pop[np.argsort(sc_)[-8:]]
        mean, std = elite.mean(0), elite.std(0) + 0.02
        print(f"round {it:2d}  best {max(sc_):.3f}  centre {sc_[0]:.3f}", flush=True)
    gains = {k: round(float(v), 5) for k, v in zip(names, np.exp(mean))}
    check = sim.sample_scenarios(np.random.default_rng(8), 2000, wind_scale=WIND)
    _, st, _ = sim.fly(lambda s: baseline.baseline_action(s, gains), check)
    rate = float((st == sim.LANDED).mean())
    print(gains, "landed on 2000 other starts:", rate)
    saved = json.loads(baseline.GAINS_FILE.read_text()) if baseline.GAINS_FILE.exists() else {}
    baseline.GAINS_FILE.write_text(json.dumps(saved | {"gains": gains, "tuning_check_success": rate}, indent=2))


if __name__ == "__main__":
    main()
