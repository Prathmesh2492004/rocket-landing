// Line-by-line port of rocket/sim.py, rocket/policy.py and rocket/baseline.py for one rocket.
// tests/test_parity.py checks that it matches Python. Change both together.
(function (root) {
  const G0 = 9.80665;
  const X = 0, Y = 1, VX = 2, VY = 3, TH = 4, OM = 5, FUEL = 6, THR = 7, GIM = 8, AIR = 9;
  const FLYING = 0, LANDED = 1, CRASHED = 2, LOST = 3;
  const clip = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

  function make(P) {
    const footHeight = (y, th) =>
      y - P.com_height * Math.cos(th) - P.leg_half_span * Math.abs(Math.sin(th));

    function initialState(sc) {
      return [sc.x, sc.h - footHeight(0, sc.tilt), sc.vx, sc.vy, sc.tilt, sc.omega, sc.fuel, P.min_throttle, 0, 0];
    }

    function windAt(sc, t, h) {
      const gust = 0.5 * Math.sin(0.5 * t + sc.ph1) + 0.3 * Math.sin(1.3 * t + sc.ph2) + 0.2 * Math.sin(2.9 * t + sc.ph3);
      return (sc.wind + sc.gust * gust) * (0.6 + 0.4 * clip(h / 200, 0, 1));
    }

    function step(state, sc, n, action) {
      const s = state.slice();
      const dt = P.control_dt / P.substeps, t0 = n * P.control_dt;
      const thrCmd = P.min_throttle + (1 - P.min_throttle) * 0.5 * (clip(action[0], -1, 1) + 1);
      const gimCmd = P.max_gimbal * clip(action[1], -1, 1);
      if (t0 <= sc.push_t && sc.push_t < t0 + P.control_dt) { s[VX] += sc.push_dv; s[OM] += sc.push_dw; }

      for (let i = 0; i < P.substeps; i++) {
        const th = s[TH], vx = s[VX], vy = s[VY];
        s[THR] += (thrCmd - s[THR]) * dt / P.throttle_tau;
        s[GIM] += (gimCmd - s[GIM]) * dt / P.gimbal_tau;
        const thrust = s[FUEL] > 0 ? s[THR] * P.max_thrust : 0;
        const mass = P.dry_mass + s[FUEL];
        s[FUEL] = Math.max(0, s[FUEL] - thrust / (P.isp * G0) * dt);

        const sin = Math.sin(th), cos = Math.cos(th);
        const rvx = vx - windAt(sc, t0 + i * dt, footHeight(s[Y], th));
        const along = rvx * sin + vy * cos, across = rvx * cos - vy * sin;
        const q = 0.5 * P.air_density;
        const fa = -q * P.cda_axial * Math.abs(along) * along;
        const fn = -q * P.cda_normal * Math.abs(across) * across;

        const ax = (thrust * Math.sin(th + s[GIM]) + fa * sin + fn * cos) / mass;
        const ay = (thrust * Math.cos(th + s[GIM]) + fa * cos - fn * sin) / mass - P.gravity;
        const inertia = mass * P.length * P.length / 12;
        const alpha = (P.cp_offset * fn - P.com_height * thrust * Math.sin(s[GIM])) / inertia;

        s[AIR] = fn / mass;
        s[VX] += ax * dt; s[VY] += ay * dt; s[OM] += alpha * dt;
        s[X] += s[VX] * dt; s[Y] += s[VY] * dt; s[TH] += s[OM] * dt;
      }
      return s;
    }

    // Each landing rule on its own, so the viewer can say which one failed.
    function landingFaults(s) {
      const f = [];
      if (Math.abs(s[VY]) > P.land_max_vy) f.push("vy");
      if (Math.abs(s[VX]) > P.land_max_vx) f.push("vx");
      if (Math.abs(s[TH]) > P.land_max_tilt) f.push("tilt");
      if (Math.abs(s[OM]) > P.land_max_omega) f.push("omega");
      if (Math.abs(s[X]) > P.land_max_x) f.push("x");
      if (!(s[FUEL] > 0)) f.push("fuel");
      return f;
    }

    function status(s, n) {
      const h = footHeight(s[Y], s[TH]);
      if (h <= 0) return landingFaults(s).length ? CRASHED : LANDED;
      const lost = Math.abs(s[X]) > P.bound_x || h > P.bound_h || Math.abs(s[TH]) > Math.PI / 2
        || n * P.control_dt >= P.max_time - 1e-9;
      return lost ? LOST : FLYING;
    }

    function observe(s) {
      const h = footHeight(s[Y], s[TH]);
      return [s[X] / 100, Math.tanh(s[X] / 10), h / 200, Math.tanh(h / 20),
        s[VX] / 15, s[VY] / 30, Math.tanh(s[VY] / 5),
        s[TH] * 4, s[OM] * 5, s[THR] * 2 - 1, s[GIM] / P.max_gimbal, s[FUEL] / P.max_fuel,
        Math.sign(s[AIR]) * Math.sqrt(Math.abs(s[AIR]))];
    }

    // layers: [{w: [inputs][outputs], b: [outputs]}]. Returns every layer's values, input first.
    function forward(layers, input) {
      let x = input.slice(0, layers[0].w.length);  // older networks have fewer inputs
      const acts = [x];
      layers.forEach((L, k) => {
        const out = L.b.slice();
        for (let i = 0; i < L.w.length; i++) for (let j = 0; j < out.length; j++) out[j] += x[i] * L.w[i][j];
        x = k < layers.length - 1 ? out.map(Math.tanh) : out;
        acts.push(x);
      });
      return acts;
    }

    function baseline(s, k) {
      const h = Math.max(footHeight(s[Y], s[TH]), 0);
      const vRef = -Math.sqrt(k.touch_v * k.touch_v + 2 * k.decel * h);
      const acc = P.gravity + k.k_vy * (vRef - s[VY]) + (s[VY] < 0.7 * vRef ? k.decel : 0);
      const mass = P.dry_mass + s[FUEL];
      const thr = clip(mass * acc / (P.max_thrust * Math.max(Math.cos(s[TH]), 0.5)), P.min_throttle, 1);
      const accX = -k.k_x * s[X] - k.k_vx * s[VX] - k.k_air * s[AIR];
      const lean = clip(accX * mass / (thr * P.max_thrust), -k.max_lean, k.max_lean);
      const gim = clip(k.k_th * (s[TH] - lean) + k.k_om * s[OM], -1, 1);
      return [2 * (thr - P.min_throttle) / (1 - P.min_throttle) - 1, gim];
    }

    return { footHeight, initialState, windAt, step, status, landingFaults, observe, forward, baseline };
  }

  const api = { make, X, Y, VX, VY, TH, OM, FUEL, THR, GIM, AIR, FLYING, LANDED, CRASHED, LOST };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.RocketSim = api;
})(typeof window === "undefined" ? globalThis : window);
