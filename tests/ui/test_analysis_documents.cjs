const { test } = require("node:test");
const assert = require("node:assert/strict"), fs = require("node:fs"), vm = require("node:vm"), path = require("node:path");

function load() {
  const context = { window: {} };
  vm.createContext(context);
  vm.runInContext(fs.readFileSync(path.resolve(__dirname, "../../mlwiz/ui/web_assets/analysis_documents.js"), "utf8"), context);
  return context.window.MLWizAnalysisDocuments;
}
const model = load();
const registry = {
  routines: [{ name: "curves", kind: "plot", params: [{ name: "smoothing", default: 1 }] }, { name: "scatter", kind: "plot", params: [] },
    { name: "comparison", kind: "table", params: [{ name: "rows", default: [] }, { name: "columns", default: [] }] }],
  style_defaults: { palette: "okabe_ito", grid: true },
};

test("each plot keeps its own data and the figure owns the style", () => {
  const original = { style: { palette: "paultol_muted" }, panels: [
    { plot: "curves", data: { experiments: ["run"] } }, { plot: "scatter", data: { experiments: [{ path: "other", label: "B" }] } }] };
  const editable = model.hydrate(original, registry);
  assert.equal(editable.style.palette, "paultol_muted");
  assert.equal(editable.style.grid, true);
  assert.deepEqual(JSON.parse(JSON.stringify(editable.panels[0].data.experiments)), [{ path: "run", label: "" }]);
  editable.panels.push(model.copy(editable.panels[1]));
  editable.panels[2].data.experiments[0].path = "changed";
  assert.equal(editable.panels[1].data.experiments[0].path, "other");
  const saved = model.compact(editable, registry);
  assert.deepEqual(JSON.parse(JSON.stringify(saved.style)), { palette: "paultol_muted" });
  assert.equal(saved.data, undefined);
  assert.equal(saved.panels[0].options, undefined);
  assert.equal(saved.panels[2].data.experiments[0].path, "changed");
  assert.equal(original.panels.length, 2);
});

test("an option equal to its default is not saved", () => {
  const figure = model.hydrate(model.figure({ plot: "curves", options: { smoothing: 1 } }), registry);
  assert.equal(model.compact(figure, registry).panels[0].options, undefined);
  figure.panels[0].options.smoothing = 3;
  assert.equal(model.compact(figure, registry).panels[0].options.smoothing, 3);
});

test("empty show, objects and visible=true are dropped", () => {
  const figure = model.hydrate({ panels: [{ plot: "curves", show: {}, objects: {}, visible: true }] }, registry);
  const saved = model.compact(figure, registry).panels[0];
  assert.deepEqual(Object.keys(saved).sort(), ["data", "plot"]);
});

test("figures without plots and unknown plots are rejected", () => {
  assert.throws(() => model.hydrate({ panels: [] }, registry), /at least one plot/);
  assert.throws(() => model.hydrate({ panels: [{ plot: "missing" }] }, registry), /No plot or table named 'missing'/);
});

test("comparison rows own independent data", () => {
  const source = { table: "comparison", data: { experiments: ["fixed_mlp"] }, options: { rows: [{ id: "a" }, { id: "b" }], columns: [] } };
  const doc = model.hydrate(source, registry);
  assert.equal(doc.data.experiments.length, 0);
  doc.options.rows[0].data.experiments.push({ path: "adaptive_mlp", label: "Other" });
  assert.equal(doc.options.rows[1].data.experiments.length, 1);
  assert.equal(model.compact(doc, registry).options.rows[1].data.experiments[0].path, "fixed_mlp");
});

test("sources lists every experiment a document reads", () => {
  const document = { panels: [{ plot: "curves", data: { experiments: [{ path: "a/b", label: "B" }] } }, { plot: "scatter", data: { experiments: ["c"] } }] };
  assert.deepEqual([...model.sources(document)], ["B", "c"]);
  assert.equal(model.kind(document), "plot");
  assert.equal(model.kind({ table: "summary" }), "table");
});
