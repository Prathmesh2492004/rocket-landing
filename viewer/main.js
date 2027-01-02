// The viewer: runs sim.js and the exported network live, and draws both.
(() => {
  const S = RocketSim, D = ROCKET_DATA, P = D.params, sim = S.make(P);
  const $ = (id) => document.getElementById(id);
  const DEG = Math.PI / 180, DT = P.control_dt;
  const rand = (a, b) => a + (b - a) * Math.random();
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------- flights ----------
  let start, net, ghost, acts, paused = false, clock = 0, endedAt = 0, view = 700;
  const tally = { landed: 0, flown: 0 };

  // The ranges used in training (FULL in rocket/sim.py, with 1.5x wind), without the scheduled push: here you do the pushing.
  function randomStart() {
    return {
      x: rand(-120, 120), h: rand(300, 600), vx: rand(-15, 15), vy: rand(-60, -30),
      tilt: rand(-15, 15) * DEG, omega: rand(-5, 5) * DEG, fuel: rand(3000, 4500),
      wind: rand(-18, 18), gust: rand(0, 7.5), ph1: rand(0, 6.283), ph2: rand(0, 6.283), ph3: rand(0, 6.283),
      push_t: -1, push_dv: 0, push_dw: 0,
    };
  }
  const craft = (decide) => {
    const s = sim.initialState(start);
    return { s, prev: s, n: 0, status: S.FLYING, decide, trail: [], smoke: [] };
  };
  function launch(sc) {
    start = sc;
    net = craft((s) => (acts = sim.forward(D.layers, sim.observe(s))).at(-1));
    ghost = craft((s) => sim.baseline(s, D.gains));
    acts = sim.forward(D.layers, sim.observe(net.s));
    clock = 0; endedAt = 0;
    view = Math.max(130, start.h * 1.3);
    $("result").hidden = true;
    syncControls();
  }
  function tick(c) {
    if (c.status !== S.FLYING) { c.prev = c.s; return; }
    const a = c.decide(c.s);
    c.prev = c.s;
    c.s = sim.step(c.s, start, c.n++, a);
    c.status = sim.status(c.s, c.n);
    c.trail.push([c.s[S.X], c.s[S.Y]]);
  }
  function push(dv, dw) {
    for (const c of [net, ghost]) if (c.status === S.FLYING) {
      c.s = c.s.slice(); c.s[S.VX] += dv; c.s[S.OM] += dw;
    }
  }

  function finish() {
    const s = net.s, ok = net.status === S.LANDED;
    tally.flown++; if (ok) tally.landed++;
    const why = {
      vy: `it came down at ${Math.abs(s[S.VY]).toFixed(1)} m/s (limit ${P.land_max_vy})`,
      vx: `it was sliding sideways at ${Math.abs(s[S.VX]).toFixed(1)} m/s (limit ${P.land_max_vx})`,
      tilt: `it was leaning ${Math.abs(s[S.TH] / DEG).toFixed(0)}° (limit ${(P.land_max_tilt / DEG).toFixed(0)}°)`,
      omega: "it was still turning too fast",
      x: `it touched down ${Math.abs(s[S.X]).toFixed(0)} m from the centre (limit ${P.land_max_x} m)`,
      fuel: "it ran out of fuel",
    };
    $("result").hidden = false;
    $("result").className = ok ? "result" : "result bad";
    $("result-title").textContent = ok ? "Landed" : net.status === S.CRASHED ? "Crashed" : "Lost control";
    $("result-text").textContent = ok
      ? `${Math.abs(s[S.VY]).toFixed(1)} m/s at touchdown, ${Math.abs(s[S.X]).toFixed(1)} m from centre, ${s[S.FUEL].toFixed(0)} kg of fuel left.`
      : net.status === S.CRASHED ? "Because " + sim.landingFaults(s).map((k) => why[k]).join(", and ") + "."
      : "It left the area, tipped over or ran out of time.";
    $("tally").textContent = `This visit: ${tally.landed} of ${tally.flown} flights landed, including any you disturbed.`;
  }

  // ---------- controls ----------
  const sliders = {
    wind: ["wind", 1], gust: ["gust", 1], h: ["h", 1], x: ["x", 1], fall: ["vy", -1], tilt: ["tilt", DEG],
  };
  const showValue = (el) => { el.parentElement.querySelector("output").textContent = Math.round(el.value) + (el.dataset.unit === "°" ? "°" : " " + el.dataset.unit); };
  function noteRange() {
    const out = [];
    if (Math.abs(start.wind) > 18.5 || start.gust > 7.6) out.push("wind");
    if (start.h > 605 || Math.abs(start.x) > 121 || start.vy < -60.5 || Math.abs(start.tilt) > 15.6 * DEG) out.push("start");
    $("range-note").textContent = out.length
      ? `This ${out.join(" and ")} ${out.length > 1 ? "are" : "is"} beyond anything the network trained on, so expect some failures.` : "";
  }
  function syncControls() {
    for (const [id, [key, k]] of Object.entries(sliders)) { $(id).value = start[key] / k; showValue($(id)); }
    noteRange();
  }
  for (const [id, [key, k]] of Object.entries(sliders)) $(id).addEventListener("input", (e) => {
    const sc = { ...start, [key]: e.target.value * k };
    if (id === "wind" || id === "gust") { start = sc; showValue(e.target); noteRange(); } else launch(sc);
  });
  const setPaused = (v) => { paused = v; $("pause").textContent = v ? "Continue" : "Pause"; };
  $("new").onclick = () => { launch(randomStart()); setPaused(false); };
  $("replay").onclick = () => { launch(start); setPaused(false); };
  $("pause").onclick = () => setPaused(!paused);
  $("push-left").onclick = () => push(-6, 0);
  $("push-right").onclick = () => push(6, 0);
  $("spin").onclick = () => push(0, (Math.random() < 0.5 ? -1 : 1) * 10 * DEG);
  addEventListener("keydown", (e) => {
    if (/INPUT|SELECT/.test(e.target.tagName)) return;
    const b = { ArrowLeft: "push-left", ArrowRight: "push-right", ArrowUp: "spin" }[e.key];
    if (b) { $(b).click(); e.preventDefault(); }
  });

  // ---------- drawing: the landing site ----------
  function fit(cv) {
    const r = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
    if (cv.width !== Math.round(w * r) || cv.height !== Math.round(h * r)) { cv.width = Math.round(w * r); cv.height = Math.round(h * r); }
    const g = cv.getContext("2d");
    g.setTransform(r, 0, 0, r, 0, 0);
    return [g, w, h];
  }
  const puffs = [];

  function drawRocket(g, s, X, Y, k, alpha) {
    const cx = X(s[S.X]), cy = Y(s[S.Y]), base = P.com_height, top = P.length - base;
    g.save();
    g.globalAlpha = alpha;
    g.translate(cx, cy); g.rotate(s[S.TH]); g.scale(k, -k);  // now in metres, nose up
    if (s[S.FUEL] > 0 && s.lit) {
      const len = 10 + 26 * s[S.THR] * (still ? 1 : rand(0.92, 1.06));
      g.save(); g.translate(0, -base); g.rotate(-s[S.GIM]);  // flame leaves opposite the thrust
      for (const [w, l, c] of [[2.3, len, "#f08a3cbb"], [1.5, len * 0.72, "#ffc94d"], [0.8, len * 0.42, "#fff8e0"]]) {
        g.fillStyle = c; g.beginPath(); g.moveTo(-w * 0.6, 0);
        g.quadraticCurveTo(-w, -l * 0.35, 0, -l); g.quadraticCurveTo(w, -l * 0.35, w * 0.6, 0); g.fill();
      }
      g.restore();
    }
    const out = Math.min(1, Math.max(0, (160 - sim.footHeight(s[S.Y], s[S.TH])) / 60));  // legs unfold near the ground
    g.strokeStyle = "#23333f"; g.lineWidth = 0.7; g.lineCap = "round";
    for (const d of [-1, 1]) {
      g.beginPath(); g.moveTo(d * 1.8, -base + 8);
      g.lineTo(d * (1.8 + 6.2 * out), -base + 14 * (1 - out)); g.lineTo(d * 1.8, -base + 3); g.stroke();
    }
    g.fillStyle = "#23333f"; g.fillRect(-1.2, -base, 2.4, 1.6);
    g.fillStyle = "#f7fafb"; g.fillRect(-1.85, -base + 1.5, 3.7, P.length - 5);
    g.fillStyle = "#c9d6dc"; g.fillRect(0.7, -base + 1.5, 1.15, P.length - 5);
    g.fillStyle = "#23333f"; g.fillRect(-1.85, top - 4, 3.7, 4);
    for (const d of [-1, 1]) g.fillRect(d > 0 ? 1.85 : -4.05, top - 6, 2.2, 1);
    g.restore();
  }

  function drawScene(f, dt) {
    const [g, W, H] = fit($("scene"));
    const mix = (c) => { const s = c.s.map((v, i) => c.prev[i] + (v - c.prev[i]) * f); s.lit = c.status === S.FLYING; return s; };
    const s = mix(net), showGhost = $("ghost").checked, gs = mix(ghost);
    const h = Math.max(0, sim.footHeight(s[S.Y], s[S.TH]));
    // Camera: keep the ground in view and close in as the rocket comes down.
    let want = Math.max(130, h * 1.25 + 70, (Math.abs(s[S.X]) + 40) * 2 * H / W);
    view += (want - view) * (1 - Math.exp(-dt * 2));
    const k = H / view, ground = H - Math.max(36, H * 0.07);
    const X = (x) => W / 2 + x * k, Y = (y) => ground - y * k;

    const sky = g.createLinearGradient(0, 0, 0, ground);
    sky.addColorStop(0, "#2f6b96"); sky.addColorStop(0.7, "#7fb0cb"); sky.addColorStop(1, "#cfe2e6");
    g.fillStyle = sky; g.fillRect(0, 0, W, H);
    g.fillStyle = "#8fb0b5"; g.fillRect(0, ground - 10, W, 10);  // water on the horizon
    g.fillStyle = "#56745f"; g.fillRect(0, ground, W, H - ground);
    g.fillStyle = "#64836b"; g.fillRect(0, ground, W, 5);

    // Height ruler
    g.font = "13px Bahnschrift, 'Segoe UI', sans-serif"; g.fillStyle = "#ffffffd0"; g.textAlign = "right";
    const gap = [10, 20, 50, 100, 200].find((v) => v * k > 60) || 200;
    for (let m = gap; Y(m) > 20; m += gap) { g.fillRect(W - 14, Y(m), 14, 1); g.fillText(m + " m", W - 20, Y(m) + 4); }

    // Pad: the pale strip is exactly where the rocket's centre may touch down.
    const pw = 26 * k, zone = P.land_max_x * k;
    g.fillStyle = "#7d8a8c"; g.fillRect(X(0) - pw, ground, pw * 2, 9);
    g.fillStyle = "#f3f7f8"; g.fillRect(X(0) - zone, ground, zone * 2, 5);

    // Windsock
    const wind = sim.windAt(start, net.n * DT, 10), sx = X(0) - Math.min(W * 0.32, 60 * k), droop = Math.min(1, Math.abs(wind) / 12);
    g.strokeStyle = "#23333f"; g.lineWidth = 2; g.beginPath(); g.moveTo(sx, ground); g.lineTo(sx, ground - 54); g.stroke();
    g.save(); g.translate(sx, ground - 52); g.scale(wind < 0 ? -1 : 1, 1); g.rotate((1 - droop) * 1.35);
    g.fillStyle = "#e0662b"; g.beginPath(); g.moveTo(0, -6); g.lineTo(42, -3); g.lineTo(42, 3); g.lineTo(0, 6); g.fill();
    g.fillStyle = "#fff"; g.fillRect(12, -5, 9, 10); g.fillRect(30, -4, 7, 8); g.restore();

    // Flight path
    const path = (c, col) => { g.strokeStyle = col; g.lineWidth = 1.5; g.beginPath(); c.trail.forEach(([x, y], i) => i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y))); g.stroke(); };
    if (showGhost) path(ghost, "#12293d66");
    path(net, "#ffffff99");

    // Dust when the exhaust reaches the ground
    if (!still && !paused && net.status === S.FLYING && h < 45 && s[S.FUEL] > 0) for (const d of [-1, 1])
      puffs.push({ x: s[S.X], y: 1, vx: d * rand(15, 40) * s[S.THR] * (1.4 - h / 45), vy: rand(1, 6), r: rand(1.5, 3), a: 0.5 });
    if (!paused) for (const p of puffs) { p.x += (p.vx + wind) * dt; p.y += p.vy * dt; p.vx *= 1 - 1.5 * dt; p.r += 6 * dt; p.a -= 0.4 * dt; }
    for (let i = puffs.length; i--;) if (puffs[i].a <= 0) puffs.splice(i, 1);
    for (const p of puffs) { g.fillStyle = `rgba(235,240,238,${p.a})`; g.beginPath(); g.arc(X(p.x), Y(p.y), p.r * k, 0, 7); g.fill(); }

    if (showGhost) drawRocket(g, gs, X, Y, k, 0.4);
    drawRocket(g, s, X, Y, k, 1);

    const set = (id, t) => { $(id).textContent = t; };
    set("t-h", h.toFixed(h < 20 ? 1 : 0) + " m");
    set("t-vy", (-s[S.VY]).toFixed(1) + " m/s");
    set("t-vx", s[S.VX].toFixed(1) + " m/s");
    set("t-tilt", (s[S.TH] / DEG).toFixed(1) + "°");
    set("t-x", s[S.X].toFixed(1) + " m");
    set("t-fuel", s[S.FUEL].toFixed(0) + " kg");
    set("t-wind", sim.windAt(start, net.n * DT, h).toFixed(1) + " m/s");
  }

  // ---------- drawing: the network ----------
  const colour = (v, a) => (v >= 0 ? `rgba(200,80,30,${a})` : `rgba(31,111,174,${a})`);
  function drawNet() {
    const [g, W, H] = fit($("net"));
    g.clearRect(0, 0, W, H);
    g.font = "13px Bahnschrift, 'Segoe UI', sans-serif"; g.textBaseline = "middle";
    const last = acts.length - 1, top = 8, tall = H - 16;
    // Hidden layers are 4 columns of neurons; inputs and outputs are single columns.
    const from = 140, room = W - 72 - from, colX = [from, from + room * 0.2, from + room * 0.6, W - 72];
    const pos = acts.map((a, L) => a.map((_, i) => {
      if (L === 0) return [colX[0], top + (i + 0.5) * tall / a.length];
      if (L === last) return [colX[3], top + tall * (0.3 + 0.4 * i)];
      const rows = Math.ceil(a.length / 4);
      return [colX[L] + (i % 4) * 9, top + (Math.floor(i / 4) + 0.5) * tall / rows];
    }));
    D.layers.forEach((layer, L) => {
      const flows = [];
      acts[L].forEach((v, i) => layer.w[i].forEach((w, j) => flows.push([v * w, i, j])));
      flows.sort((a, b) => Math.abs(b[0]) - Math.abs(a[0]));
      const max = Math.abs(flows[0][0]) || 1;
      for (const [v, i, j] of flows.slice(0, 45)) {
        g.strokeStyle = colour(v, 0.08 + 0.5 * Math.abs(v) / max); g.lineWidth = 0.5 + 1.5 * Math.abs(v) / max;
        g.beginPath(); g.moveTo(...pos[L][i]); g.lineTo(...pos[L + 1][j]); g.stroke();
      }
    });
    acts.forEach((a, L) => a.forEach((v, i) => {
      const [x, y] = pos[L][i], r = L === 0 || L === last ? 6 : 3.8;
      g.fillStyle = "#fff"; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill();
      g.fillStyle = colour(v, Math.min(1, Math.abs(v))); g.fill();
      g.strokeStyle = "#8ba0ab"; g.lineWidth = 0.7; g.stroke();
    }));
    g.fillStyle = "#12293d"; g.textAlign = "left";
    D.obsNames.slice(0, acts[0].length).forEach((name, i) => g.fillText(name, 0, pos[0][i][1]));
    const lim = (v) => Math.min(1, Math.max(-1, v)), out = acts[last];
    const thr = P.min_throttle + (1 - P.min_throttle) * 0.5 * (lim(out[0]) + 1), gim = lim(out[1]) * P.max_gimbal / DEG;
    [["Throttle", (thr * 100).toFixed(0) + "%"], ["Engine", gim.toFixed(1) + "°"]].forEach(([n, v], i) => {
      const [x, y] = pos[last][i];
      g.font = "13px Bahnschrift, 'Segoe UI', sans-serif"; g.fillText(n, x + 13, y - 9);
      g.font = "19px Bahnschrift, 'Segoe UI', sans-serif"; g.fillText(v, x + 13, y + 9);
    });
  }

  // ---------- main loop: physics at a fixed 20 Hz, drawing at screen rate ----------
  let then = performance.now();
  function frame(now) {
    const dt = Math.min(0.1, (now - then) / 1000); then = now;
    if (!paused) {
      clock += dt * $("speed").value;
      while (clock >= DT) {
        clock -= DT;
        const flying = net.status === S.FLYING;
        tick(net); tick(ghost);
        if (flying && net.status !== S.FLYING) { finish(); endedAt = now; }
      }
      if (endedAt && $("auto").checked && now - endedAt > 4500) launch(randomStart());
    }
    drawScene(paused ? 1 : clock / DT, dt);
    drawNet();
    requestAnimationFrame(frame);
  }
  launch(randomStart());
  requestAnimationFrame(frame);
  window.viewer = { get state() { return { s: net.s, n: net.n, status: net.status, tally, start }; }, launch, push, randomStart };
})();
