// Runs the real viewer/main.js against a stand-in page, so a crash while drawing is caught.
const fs = require("fs"), path = require("path"), vm = require("vm");
const dir = path.join(__dirname, "../viewer/");
const canvas2d = new Proxy({}, { get: (t, k) => (k in t ? t[k] : () => ({ addColorStop() {} })), set: (t, k, v) => ((t[k] = v), true) });
const els = {};
const element = (id) => (els[id] ??= {
  id, value: id === "speed" ? "3" : "0", checked: true, dataset: { unit: "m" }, clientWidth: 380, clientHeight: 330, width: 0, height: 0,
  listeners: {}, addEventListener(k, f) { this.listeners[k] = f; }, click() { this.onclick(); },
  parentElement: { querySelector: () => ({}) }, getContext: () => canvas2d,
});
let next;
const page = {
  document: { getElementById: element }, matchMedia: () => ({ matches: false }), devicePixelRatio: 1,
  performance: { now: () => 0 }, requestAnimationFrame: (f) => { next = f; }, addEventListener() {}, Math, console,
};
page.window = page;
vm.createContext(page);
for (const f of ["data.js", "sim.js", "main.js"]) vm.runInContext(fs.readFileSync(dir + f, "utf8"), page, { filename: f });
let now = 0;
const frames = (n) => { while (n--) next((now += 50)); };
frames(20);
for (const id of ["push-left", "push-right", "spin", "replay", "new", "pause", "pause"]) { element(id).click(); frames(3); }
for (const [id, v] of [["wind", 25], ["gust", 9], ["h", 500], ["x", 80]]) { element(id).value = v; element(id).listeners.input({ target: element(id) }); frames(3); }
for (let i = 0; i < 2000 && !page.viewer.state.tally.flown; i++) frames(1);
if (!page.viewer.state.tally.flown || !element("result-title").textContent) throw new Error("no flight finished");
console.log("page ok:", element("result-title").textContent);
