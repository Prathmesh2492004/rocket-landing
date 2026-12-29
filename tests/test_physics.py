"""Basic sanity checks on the simulation."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from rocket import baseline, sim


class Physics(unittest.TestCase):
    def setUp(self):
        self.sc = np.zeros((1, len(sim.SCENARIO)))
        self.sc[0, sim.S["h"]], self.sc[0, sim.S["push_t"]] = 500, 99

    def test_free_fall_without_fuel(self):
        s = sim.initial_state(self.sc)
        for n in range(20):
            s = sim.step(s, self.sc, n, np.zeros((1, 2)))
        self.assertTrue(-9.81 < s[0, sim.VY] < -9.7)  # one second: gravity less a little drag

    def test_engine_right_turns_nose_left_and_fuel_burns(self):
        self.sc[0, sim.S["fuel"]] = 4000
        s = sim.step(sim.initial_state(self.sc), self.sc, 0, np.array([[1.0, 1.0]]))
        self.assertLess(s[0, sim.OM], 0)
        self.assertLess(s[0, sim.FUEL], 4000)

    def test_wind_from_left_pushes_right(self):
        self.sc[0, sim.S["wind"]] = 10
        s = sim.step(sim.initial_state(self.sc), self.sc, 0, np.zeros((1, 2)))
        self.assertGreater(s[0, sim.VX], 0)

    def test_air_sensor_feels_the_wind(self):
        self.sc[0, sim.S["wind"]] = 10
        s = sim.step(sim.initial_state(self.sc), self.sc, 0, np.zeros((1, 2)))
        self.assertGreater(s[0, sim.AIR], 0)

    def test_hand_written_controller_lands(self):
        _, st, _ = sim.fly(baseline.baseline_action, sim.sample_scenarios(np.random.default_rng(1), 200))
        self.assertGreater((st == sim.LANDED).mean(), 0.95)


if __name__ == "__main__":
    unittest.main()
