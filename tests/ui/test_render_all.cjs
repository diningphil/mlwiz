/* Run with: node --test tests/ui/test_render_all.cjs */
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

class Element {
  constructor(tag = "div") {
    this.tagName = tag;
    this.children = [];
    this.hidden = false;
    this.disabled = false;
    this.value = 0;
    this._text = "";
  }
  set textContent(value) { this._text = value; this.children = []; }
  get textContent() { return this._text + this.children.map((c) => c.textContent || "").join(""); }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this._text = ""; this.children = nodes; }
  addEventListener() {}
  removeAttribute(name) { delete this[name]; }
}

const assets = path.resolve(__dirname, "../../mlwiz/ui/web_assets");
function harness(fetch) {
  const ids = ["cp-render-all", "cp-cancel-render-all", "cp-bulk-status",
    "cp-bulk-progress", "cp-bulk-progress-wrap", "cp-bulk-errors", "cp-saved-list", "cp-saved-count"];
  const html = fs.readFileSync(path.join(assets, "index.html"), "utf8");
  for (const id of ids) assert.ok(html.includes('id="' + id + '"'), "Missing control " + id);
  const elements = Object.fromEntries(ids.map((id) => [id, new Element()]));
  const context = {
    window: {}, fetch, Date, JSON, Set, Map,
    document: { getElementById: (id) => elements[id], createElement: (tag) => new Element(tag) },
  };
  vm.createContext(context);
  const source = fs.readFileSync(path.join(assets, "custom_plots.js"), "utf8");
  vm.runInContext(source.replace("activate: initialize,",
    "activate: initialize, renderAllSaved, cancelRenderAll,"), context);
  return { app: context.window.MLWizCustomPlots, elements };
}
const response = (body, ok = true) => ({ ok, status: ok ? 200 : 400, text: async () => JSON.stringify(body) });
const records = (count) => Array.from({ length: count }, (_, i) => ({
  id: "plot-" + i, updated: 1,
  spec: { kind: "plot", routine: "trajectory", name: "Plot " + i, sources: [] },
  preview: null,
}));
const plot = { kind: "plot", rows: 4, format: "png", image: "data:image/png;base64,abc", warnings: [] };
const deferred = () => { let resolve; const promise = new Promise((r) => { resolve = r; }); return { promise, resolve }; };

test("renders sequentially, advances progress, refreshes previews, and continues after errors", async () => {
  const items = records(4);
  items[2].spec.kind = "table";
  const names = [];
  let active = 0;
  let maxActive = 0;
  let lists = 0;
  const { app, elements: e } = harness(async (url, options) => {
    if (options?.method !== "POST") { lists++; return response({ specs: items }); }
    const spec = JSON.parse(options.body).spec;
    names.push(spec.name);
    active++; maxActive = Math.max(maxActive, active);
    await new Promise((r) => setImmediate(r));
    active--;
    if (spec.name === "Plot 0") return response({ error: "Invalid configuration" }, false);
    if (spec.name === "Plot 1") return response({ ...plot, rows: 0, warnings: ["No matching runs"] });
    if (spec.kind === "table") return response({ kind: "table", rows: 3, warnings: [] });
    items[3].preview = { image: plot.image, rendered: 1 };
    return response(plot);
  });
  await app.renderAllSaved();
  assert.deepEqual(names, ["Plot 0", "Plot 1", "Plot 2", "Plot 3"]);
  assert.equal(maxActive, 1);
  assert.equal(lists, 2, "fetch saved list only before and after the batch");
  assert.equal(e["cp-bulk-progress"].value, 4);
  assert.equal(e["cp-bulk-progress"].max, 4);
  assert.match(e["cp-bulk-status"].textContent, /Finished: 4 of 4 processed · 2 rendered · 2 failed/);
  assert.match(e["cp-bulk-errors"].textContent, /Invalid configuration/);
  assert.match(e["cp-bulk-errors"].textContent, /No matching runs/);
  assert.equal(e["cp-cancel-render-all"].hidden, true);
  assert.equal(e["cp-render-all"].disabled, false);
  assert.equal(app.state.bulkRender, null);
  const row = e["cp-saved-list"].children[3];
  assert.equal(row.children[0].children[0].src, plot.image);
});

test("cancel during a render finishes that item but does not start another; double clicks cannot start a second batch", async () => {
  const items = records(3);
  const entered = deferred();
  const finish = deferred();
  let requests = 0;
  const { app, elements: e } = harness(async (url, options) => {
    if (options?.method !== "POST") return response({ specs: items });
    requests++;
    entered.resolve();
    await finish.promise;
    return response(plot);
  });
  const running = app.renderAllSaved();
  await entered.promise;
  await app.renderAllSaved();
  assert.equal(requests, 1);
  app.cancelRenderAll();
  assert.match(e["cp-bulk-status"].textContent, /Cancelling/);
  assert.equal(e["cp-cancel-render-all"].disabled, true);
  finish.resolve();
  await running;
  assert.equal(requests, 1);
  assert.equal(e["cp-bulk-progress"].value, 1);
  assert.match(e["cp-bulk-status"].textContent, /Cancelled: 1 of 3/);
  assert.equal(e["cp-render-all"].disabled, false);
});

test("cancel while loading the saved list renders nothing", async () => {
  const ready = deferred();
  let renders = 0;
  let lists = 0;
  const { app, elements: e } = harness(async (url, options) => {
    if (options?.method === "POST") { renders++; return response(plot); }
    if (++lists === 1) await ready.promise;
    return response({ specs: records(2) });
  });
  const running = app.renderAllSaved();
  app.cancelRenderAll();
  ready.resolve();
  await running;
  assert.equal(renders, 0);
  assert.match(e["cp-bulk-status"].textContent, /Cancelled: 0 of 2/);
});

test("empty lists and list failures restore controls without getting stuck", async () => {
  const empty = harness(async () => response({ specs: [] }));
  await empty.app.renderAllSaved();
  assert.equal(empty.elements["cp-render-all"].disabled, true);
  assert.match(empty.elements["cp-bulk-status"].textContent, /Finished: 0 of 0/);
  const failed = harness(async () => { throw new Error("Offline"); });
  failed.app.state.saved = records(1);
  await failed.app.renderAllSaved();
  assert.match(failed.elements["cp-bulk-status"].textContent, /Render all failed: Offline/);
  assert.equal(failed.app.state.bulkRender, null);
  assert.equal(failed.elements["cp-render-all"].disabled, false);
  assert.equal(failed.elements["cp-cancel-render-all"].hidden, true);
});
