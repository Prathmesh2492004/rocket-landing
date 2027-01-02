"""The viewer page must run without errors."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))


class Page(unittest.TestCase):
    def test_page_runs_and_finishes_a_flight(self):
        r = subprocess.run(["node", str(ROOT / "tests" / "page.js")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_exported_network_is_the_evaluated_one(self):
        from rocket import policy
        used = json.loads((ROOT / "results" / "evaluation.json").read_text())["network"]
        text = (ROOT / "viewer" / "data.js").read_text(encoding="utf8")
        layers = json.loads(text.split("ROCKET_DATA = ")[1].split(";\n")[0])["layers"]
        self.assertEqual(layers[0]["w"], policy.load(ROOT / used)[0].tolist())


if __name__ == "__main__":
    unittest.main()
