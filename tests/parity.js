// Reads scenarios as JSON on stdin, flies each one with sim.js, prints every trajectory.
const path = require("path");
const S = require(path.join(__dirname, "../viewer/sim.js"));
const D = require(path.join(__dirname, "../viewer/data.js"));
const sim = S.make(D.params);
const out = JSON.parse(require("fs").readFileSync(0, "utf8")).map(({ who, sc }) => {
  let s = sim.initialState(sc), n = 0, st = 0;
  const states = [s], actions = [];
  while (st === S.FLYING) {
    const a = who === "network" ? sim.forward(D.layers, sim.observe(s)).at(-1) : sim.baseline(s, D.gains);
    actions.push(a);
    s = sim.step(s, sc, n++, a);
    states.push(s);
    st = sim.status(s, n);
  }
  return { states, actions, status: st };
});
process.stdout.write(JSON.stringify(out));
