"""The browser code must fly exactly like the Python code.

Whole flights are compared step by step, so any difference in the physics, the network
or the hand-written controller would build up and show. Needs Node.js.
"""
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from rocket import baseline, policy, sim

TOL = 1e-7


def exported():
    text = (ROOT / "viewer" / "data.js").read_text(encoding="utf8")
    return json.loads(re.search(r"ROCKET_DATA = (.*);\n", text).group(1))


class Parity(unittest.TestCase):
    def test_full_flights_match(self):
        sc = np.concatenate([sim.sample_scenarios(np.random.default_rng(99), 40),
                             sim.sample_scenarios(np.random.default_rng(98), 20, wind_scale=3, push_scale=3)])
        data = exported()
        self.assertEqual(data["params"], sim.P)
        params = [np.array(L[k]) for L in data["layers"] for k in ("w", "b")]
        pilots = {"network": lambda s: policy.forward(params, sim.observe(s)),
                  "baseline": lambda s: baseline.baseline_action(s, data["gains"])}
        jobs = [dict(who=w, sc=dict(zip(sim.SCENARIO, row.tolist()))) for w in pilots for row in sc]
        res = subprocess.run(["node", str(ROOT / "tests" / "parity.js")], input=json.dumps(jobs),
                             capture_output=True, text=True, check=True)
        flights = json.loads(res.stdout)
        worst_s = worst_a = steps = 0
        for f, (who, row) in zip(flights, [(w, r) for w in pilots for r in sc], strict=True):
            row, s, n, st = row[None], sim.initial_state(row[None]), 0, 0
            while st == sim.FLYING:
                a = pilots[who](s)
                worst_a = max(worst_a, np.abs(a[0] - f["actions"][n]).max())
                s = sim.step(s, row, n, a)
                n += 1
                worst_s = max(worst_s, np.abs(s[0] - f["states"][n]).max())
                st = int(sim.status(s, n)[0])
            self.assertEqual((n, st), (len(f["actions"]), f["status"]))
            steps += n
        print(f"\n{len(flights)} flights, {steps} steps: largest state difference {worst_s:.1e}, "
              f"largest action difference {worst_a:.1e}")
        self.assertLess(worst_s, TOL)
        self.assertLess(worst_a, TOL)


if __name__ == "__main__":
    unittest.main()
