const { test } = require("node:test");
const assert = require("node:assert/strict");
const { setup, response, deferred, tick, context, job, image, REGISTRY } = require("./harness.cjs");

const imported = [
  { data: { artifact: "topology" }, schema: { kind: "summary", coordinates: { dataset: { label: "Dataset" } }, quantities: { "result:depth": {}, "result:width": {}, "result:readout": {} } }, provenance: { title: "Matched topology" } },
  { data: { artifact: "scaling" }, schema: { kind: "summary", coordinates: { share: { label: "Training data" } }, quantities: { "result:accuracy": {}, "result:loss": {} } }, provenance: { title: "Scaling" } },
];
function withInputs(intercept) {
  return (url, body) => {
    if (url.startsWith("/api/analysis/inputs")) return response({ inputs: imported });
    if (url === "/api/analysis/input-context") {
      const pending = intercept?.(body);
      if (pending) return pending;
      const entry = imported.find((item) => item.data.artifact === body.data.artifact);
      return response(context(Object.keys(entry.schema.quantities), { input_schema: entry.schema }));
    }
    return undefined;
  };
}
const threePlots = () => ({ panels: [
  { plot: "curves", data: { artifact: "topology" }, options: { quantities: ["result:depth"] } },
  { plot: "curves", data: { artifact: "topology" }, options: { quantities: ["result:width"], ylabel: "Old label", xticks: { 0: "Old tick" } }, objects: { "axes/0/title": { fontsize: 15 } } },
  { plot: "curves", data: { artifact: "topology" }, options: { quantities: ["result:readout"] } }] });
const outlineItem = (h, text) => [...h.d.querySelectorAll(".cp-outline-main")].find((node) => node.textContent.includes(text));

test("each plot's data, options and appearance are independent and round trip", async () => {
  const h = setup(withInputs());
  try {
    h.app.hooks.openDocument(threePlots(), { savedId: "saved" });
    await tick();
    assert.equal(h.app.state.selection, "figure");
    outlineItem(h, "Plot 2").click();
    await tick();
    assert.equal(h.app.state.selection, 1);
    assert.equal(h.q("#cp-inspector-kind").textContent, "Plot 2 of 3");
    h.change('[aria-label="Data source"]', "1");
    await tick();
    const view = h.app.state.view;
    assert.equal(view.data.artifact, "scaling");
    assert.equal(view.options.ylabel, "");
    assert.deepEqual(Object.keys(view.options.xticks), []);
    assert.equal(view.objects, undefined);
    assert.deepEqual([...view.options.quantities], ["result:accuracy"]);
    h.change('[aria-label="Coordinate"]', "share");
    outlineItem(h, "Plot 1").click();
    await tick();
    assert.deepEqual([...h.app.state.view.options.quantities], ["result:depth"]);
    const saved = JSON.parse(JSON.stringify(h.app.hooks.currentDocument()));
    assert.equal(saved.data, undefined);
    assert.equal(saved.panels[1].data.artifact, "scaling");
    assert.equal(saved.panels[1].data.coordinate, "share");
    assert.deepEqual(saved.panels[2].options.quantities, ["result:readout"]);
    h.app.hooks.openDocument(saved, { savedId: "saved", selection: 1 });
    await tick();
    assert.equal(h.app.state.view.data.artifact, "scaling");
  } finally { h.close(); }
});

test("a plot keeps its own description, which is not drawn", async () => {
  const h = setup(withInputs());
  try {
    h.app.hooks.openDocument(threePlots(), { selection: 1 });
    await tick();
    h.change('[aria-label="Plot description"]', "Independent unit: trained run.");
    const saved = JSON.parse(JSON.stringify(h.app.hooks.currentDocument()));
    assert.equal(saved.panels[1].description, "Independent unit: trained run.");
    assert.equal(saved.panels[0].description, undefined);
    h.change('[aria-label="Plot description"]', "");
    assert.equal(JSON.parse(JSON.stringify(h.app.hooks.currentDocument())).panels[1].description, undefined);
  } finally { h.close(); }
});

for (const failure of [false, true]) test(`a late ${failure ? "failed" : "successful"} context read cannot change another plot`, async () => {
  const slow = deferred();
  let count = 0;
  const h = setup(withInputs((body) => body.data.artifact === "topology" && ++count === 1 ? slow.promise : null));
  try {
    h.app.hooks.openDocument(threePlots(), { selection: 0 });
    await tick();
    h.app.hooks.select(2);
    await tick();
    h.change('[aria-label="Data source"]', "1");
    await tick();
    if (failure) slow.reject(new Error("late")); else slow.resolve(response(context(["result:other"])));
    await tick();
    assert.deepEqual([...h.app.state.document.panels[0].options.quantities], ["result:depth"]);
    assert.deepEqual([...h.app.state.view.options.quantities], ["result:accuracy"]);
    assert.ok(!h.q("#cp-notice").textContent.includes("late"));
  } finally { h.close(); }
});

test("the outline adds, duplicates, moves, hides and removes plots", async () => {
  const h = setup();
  try {
    h.app.hooks.openDocument({ panels: [{ plot: "curves", data: { experiments: ["fixed_mlp"] } }] });
    await tick();
    assert.equal(h.app.state.selection, 0);
    h.button("Add plot").click();
    await tick();
    assert.ok(h.q("#cp-picker").open, "adding a plot asks for its type");
    let document = h.app.hooks.currentDocument();
    assert.equal(document.panels.length, 2);
    assert.equal(document.columns ?? 2, 2);
    assert.equal(document.panels[1].data.experiments[0].path, "fixed_mlp");
    h.app.hooks.applyTemplate({ document: { columns: 1, panels: [{ plot: "scatter" }] }, bare: true });
    await tick();
    assert.equal(h.app.hooks.currentDocument().panels[1].plot, "scatter");
    h.button("Duplicate").click();
    await tick();
    assert.equal(h.app.hooks.currentDocument().panels.length, 3);
    assert.equal(h.app.state.selection, 2);
    h.q('[aria-label="Move up"]').click();
    await tick();
    assert.equal(h.app.state.selection, 1);
    h.button("Hide").click();
    await tick();
    assert.equal(h.app.hooks.currentDocument().panels[1].visible, false);
    assert.match(outlineItem(h, "Plot 2").textContent, /hidden/);
    h.button("Remove").click();
    await tick();
    document = h.app.hooks.currentDocument();
    assert.deepEqual([...document.panels].map((panel) => panel.plot).join(), "curves,scatter");
    assert.equal(h.app.state.selection, "figure");
  } finally { h.close(); }
});

test("the figure has layout and paper style; plots have Data, Plot and Appearance", async () => {
  const h = setup();
  try {
    h.app.hooks.openDocument({ panels: [{ plot: "curves", data: { experiments: ["fixed_mlp"] } }] });
    await tick();
    const tabs = () => [...h.d.querySelectorAll("#cp-tabs button")].map((node) => node.textContent);
    assert.deepEqual(tabs(), ["Data", "Plot", "Appearance"]);
    outlineItem(h, "Untitled figure").click();
    await tick();
    assert.equal(h.q("#cp-tabs").hidden, true);
    assert.equal(h.q("#cp-tab-figure").hidden, false);
    h.change('[aria-label="Name"]', "Figure 2");
    h.change('[aria-label="Colours"]', "paultol_muted");
    h.change('[aria-label="Same y range on every plot"]', true);
    const document = h.app.hooks.currentDocument();
    assert.equal(document.name, "Figure 2");
    assert.deepEqual(JSON.parse(JSON.stringify(document.style)), { palette: "paultol_muted" });
    assert.equal(document.sharey, true);
    assert.equal(document.panels[0].style, undefined);
    assert.match(h.q("#cp-overrides").textContent, /Paper style palette: paultol_muted/);
    h.button("Reset", h.q("#cp-overrides")).click();
    assert.equal(h.app.hooks.currentDocument().style, undefined);
  } finally { h.close(); }
});

test("Split into panels sends the selected plot to the server and opens the result", async () => {
  let request;
  const split = { columns: 2, legend: "shared", panels: [
    { plot: "curves", data: { experiments: ["fixed_mlp"] }, options: { quantities: ["result:depth"], title: "Depth" } },
    { plot: "curves", data: { experiments: ["fixed_mlp"] }, options: { quantities: ["result:width"], title: "Width" } }] };
  const h = setup((url, body) => url === "/api/analysis/split" ? (request = body, response({ document: split, values: [] })) : undefined);
  try {
    h.app.hooks.openDocument({ panels: [{ plot: "curves", data: { experiments: ["fixed_mlp"] }, options: { quantities: ["result:*"] } }] });
    await tick();
    h.button("Split into panels…").click();
    assert.ok(h.q("#cp-split-dialog").open);
    const choices = [...h.q("#cp-split-by").options].map((option) => option.value);
    assert.deepEqual(choices, ["quantity", "source", "hp:optimizer.lr"]);
    h.change("#cp-split-by", "quantity");
    h.button("Split").click();
    await tick();
    assert.equal(request.panel, 0);
    assert.equal(request.by, "quantity");
    assert.deepEqual(request.document.panels[0].options.quantities, ["result:*"]);
    assert.equal(h.app.hooks.currentDocument().panels.length, 2);
    assert.equal(h.app.state.selection, "figure");
  } finally { h.close(); }
});

test("only plots whose results changed are reported and reloaded", async () => {
  const starts = [];
  const result = (panels) => ({ job: job({ result: image({ panels, data_info: { stored: 1, computed: false } }) }) });
  const h = setup((url, body) => {
    if (!url.endsWith("/start")) return undefined;
    starts.push(body);
    return response(result(starts.length === 1 ? [{ outdated: false }, { outdated: true }] : [{ outdated: false }, { outdated: false }]));
  });
  try {
    h.app.hooks.openDocument({ panels: [{ plot: "curves", data: { experiments: ["a"] } }, { plot: "curves", data: { experiments: ["b"] } }] });
    await h.app.hooks.renderPreview(true);
    assert.equal(h.q("#cp-stale").hidden, false);
    assert.equal(h.q("#cp-stale-text").textContent, "Results changed since the data of plot 2 was read.");
    assert.match(outlineItem(h, "Plot 2").textContent, /out of date/);
    h.q("#cp-reload").click();
    await tick(10);
    assert.deepEqual(starts.at(-1).refresh, [1]);
    assert.equal(h.q("#cp-stale").hidden, true);
  } finally { h.close(); }
});

test("a changed table is reloaded as a whole", async () => {
  const starts = [];
  const h = setup((url, body) => {
    if (!url.endsWith("/start")) return undefined;
    starts.push(body);
    return response({ job: job({ result: { kind: "table", html: "<table></table>", rows: 1, warnings: [], data_info: { stored: 1, outdated: true } } }) });
  });
  try {
    h.app.hooks.openDocument({ table: "summary", data: { experiments: ["a"] } });
    await h.app.hooks.renderPreview(true);
    assert.equal(h.q("#cp-stale-text").textContent, "Results changed since this data was read.");
    h.q("#cp-reload").click();
    await tick(10);
    assert.equal(starts.at(-1).refresh, true);
  } finally { h.close(); }
});

const svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><g id="mlwiz-line"><path d="M 0 0 L 50 50" fill="none" stroke="#0072b2"/></g><g id="mlwiz-title"><text x="5" y="20">Title</text></g></svg>';
const objects = [
  { key: "axes/0/line/Model/0", element_id: "mlwiz-line", panel: 1, kind: "line", label: "Line Model", series: "Model",
    properties: [{ name: "color", label: "Colour", type: "color", value: "#0072b2" }, { name: "linewidth", label: "Line width", type: "number", value: 1.5, minimum: 0, maximum: 50 }] },
  { key: "axes/0/title", element_id: "mlwiz-title", panel: 1, kind: "text", label: "Plot title", series: "",
    properties: [{ name: "fontsize", label: "Font size", type: "number", value: 9, minimum: 1, maximum: 200 }] },
];
const twoPlots = () => ({ panels: [{ plot: "curves", data: { experiments: ["a"] } }, { plot: "curves", data: { experiments: ["b"] } }] });
function showPreview(h) {
  h.app.hooks.showResult({ kind: "plot", format: "svg", image: svg, objects }, h.q("#cp-preview"), { snapshot: h.app.hooks.currentDocument() });
  h.app.state.objects = objects;
}
const apply = (h, label, value) => {
  const input = h.q(`dialog[open] [aria-label="${label}"]`);
  input.value = value;
  input.dispatchEvent(new h.w.Event("input"));
  h.button("Apply", h.q("dialog[open]")).click();
};

test("clicking a series styles it by legend name, and the change can be reset", async () => {
  const h = setup();
  try {
    h.app.hooks.openDocument(twoPlots(), { savedId: "kept" });
    showPreview(h);
    h.q('[data-plot-object="mlwiz-line"] path').dispatchEvent(new h.w.MouseEvent("click", { bubbles: true }));
    assert.match(h.q("dialog[open] h2").textContent, /Series “Model”/);
    apply(h, "Line width", "3");
    await tick();
    const document = h.app.hooks.currentDocument();
    assert.deepEqual(JSON.parse(JSON.stringify(document.panels[1].options.series_styles)), { Model: { line_width: 3 } });
    assert.equal(document.panels[0].options, undefined);
    assert.equal(h.app.state.selection, 1);
    assert.equal(h.app.state.savedId, "kept");
    h.button("Appearance").click();
    assert.match(h.q("#cp-overrides").textContent, /Series “Model”: line width 3/);
    h.button("Reset", h.q("#cp-overrides")).click();
    assert.equal(h.app.hooks.currentDocument().panels[1].options, undefined);
  } finally { h.close(); }
});

test("clicking other objects stores an object style on that plot only", async () => {
  const h = setup();
  try {
    h.app.hooks.openDocument(twoPlots());
    showPreview(h);
    h.q('[data-plot-object="mlwiz-title"] text').dispatchEvent(new h.w.MouseEvent("click", { bubbles: true }));
    apply(h, "Font size", "12");
    await tick();
    assert.deepEqual(JSON.parse(JSON.stringify(h.app.hooks.currentDocument().panels[1].objects)), { "axes/0/title": { fontsize: 12 } });
    h.button("Appearance").click();
    assert.match(h.q("#cp-overrides").textContent, /fontsize=12/);
    h.button("Reset", h.q("#cp-overrides")).click();
    assert.equal(h.app.hooks.currentDocument().panels[1].objects, undefined);
  } finally { h.close(); }
});

test("a new table is chosen in the picker and keeps the selected experiment", async () => {
  const h = setup();
  try {
    h.app.hooks.openDocument({ panels: [{ plot: "curves", data: { experiments: ["fixed_mlp"] } }] });
    h.button("New table").click();
    assert.equal(h.q("#cp-picker-title").textContent, "Choose a table");
    const cards = [...h.d.querySelectorAll("#cp-picker-body .cp-card")];
    assert.equal(cards.length, 1);
    cards[0].click();
    await tick();
    const document = h.app.hooks.currentDocument();
    assert.equal(document.table, "summary");
    assert.equal(document.data.experiments[0].path, "fixed_mlp");
    assert.deepEqual([...h.d.querySelectorAll("#cp-tabs button")].map((node) => node.textContent), ["Data", "Table"]);
  } finally { h.close(); }
});

const widths = { data: { evaluation: "project.widths" }, schema: { kind: "observations" }, provenance: { title: "Layer widths" } };

test("choosing what a function measures runs it first, keeps the experiments and shows progress", async () => {
  const order = [], entered = deferred(), resume = deferred();
  const h = setup(async (url, body) => {
    if (url.startsWith("/api/analysis/inputs")) return response({ inputs: [widths] });
    if (url.endsWith("/start") && body.mode === "measure") {
      order.push(body.data);
      return response({ job: job({ mode: "measure", status: "running", progress: { text: "Evaluating · Layer widths · a, run 2 of 4", completed: 1, total: 4 } }) });
    }
    if (url.includes("/jobs?id=")) { entered.resolve(); await resume.promise; return response({ job: job({ mode: "measure" }) }); }
    if (url === "/api/analysis/input-context") {
      order.push("context");
      return response(context(["width"], { input_schema: { coordinates: { layer: {} } }, data_filters: [{ name: "run", label: "Run", values: [1, 2] }] }));
    }
    return undefined;
  });
  try {
    h.app.hooks.openDocument({ panels: [{ plot: "curves", data: { experiments: ["a"] } }] });
    await tick();
    assert.match(h.q('[aria-label="Data source"]').textContent, /Measured · Layer widths/);
    h.change('[aria-label="Data source"]', "0");
    await entered.promise;
    assert.equal(h.q("#cp-progress").hidden, false);
    assert.match(h.q("#cp-progress").textContent, /run 2 of 4/);
    resume.resolve();
    await tick();
    assert.equal(h.q("#cp-progress").hidden, true);
    assert.equal(order[0].evaluation, "project.widths");
    assert.deepEqual(order[0].experiments.map((item) => item.path), ["a"]);
    assert.equal(order[1], "context");
    assert.equal(h.q('[aria-label="Coordinate"]').value, "layer");
    assert.match(h.q('[aria-label="Add a row filter"]').textContent, /Run/);
  } finally { h.close(); }
});

test("a plot written for one function always shows what it measures", async () => {
  const bars = { name: "project.bars", kind: "plot", title: "Width bars", category: "Project", description: "", params: [], layout: [], help: {}, split_by: [], evaluation: "project.widths" };
  const h = setup((url) => url.startsWith("/api/analysis/inputs") ? response({ inputs: [widths] })
    : url === "/api/analysis/input-context" ? response(context(["width"], { input_schema: { coordinates: { layer: {} } } })) : undefined,
    { registry: { ...REGISTRY, routines: [...REGISTRY.routines, bars] } });
  try {
    h.app.hooks.openDocument({ panels: [{ plot: "curves", data: { experiments: ["a"] } }] });
    h.app.hooks.switchRoutine("project.bars");
    await tick(50);
    const { data } = h.app.hooks.currentDocument().panels[0];
    assert.equal(data.evaluation, "project.widths");
    assert.equal(data.experiments[0].path, "a");
    assert.equal(h.q('[aria-label="Data source"]').options.length, 1);
    assert.equal(h.d.querySelector('[aria-label="Coordinate"]'), null);
  } finally { h.close(); }
});
