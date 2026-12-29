/* Loads the real dashboard page and the Plots and tables modules into JSDOM. */
const fs = require("node:fs"), path = require("node:path"), assert = require("node:assert/strict");
const { JSDOM } = require("jsdom");

const assets = path.resolve(__dirname, "../../mlwiz/ui/web_assets");
const html = fs.readFileSync(path.join(assets, "index.html"), "utf8");
const MODULES = [...html.matchAll(/src="\/assets\/((?:analysis_[a-z_]+|custom_plots)\.js)"/g)].map((match) => match[1]);
const HOOKS = "openDocument, currentDocument, renderPreview, refreshContext, renderSaved, select, showResult, bind, jobs, switchRoutine, showSection, openPicker, applyTemplate";

const response = (body, ok = true) => ({ ok, status: ok ? 200 : 400, text: async () => JSON.stringify(body) });
const deferred = () => { let resolve, reject; const promise = new Promise((a, b) => { resolve = a; reject = b; }); return { promise, resolve, reject }; };
const tick = async (count = 5) => { for (let i = 0; i < count; i++) await new Promise((resolve) => setTimeout(resolve, 5)); };

const runs = { name: "scope", label: "Runs", type: "str", default: "final_runs", choices: ["final_runs", "model_selection"], section: "runs" };
const draw = (name, extra = {}) => ({ name, label: name.replace("_", " "), type: "str", default: "", stage: "draw", section: "axes", ...extra });
const PARAMS = [
  runs,
  { name: "where", label: "Keep only runs where", type: "dict", default: {}, widget: "where", section: "runs" },
  { name: "quantities", label: "Metrics", type: "list", default: ["result:depth"], widget: "quantities", derive: "histories", default_from: "history_quantities", section: "data" },
  draw("xlabel"), draw("ylabel"),
  ...["xticks", "yticks", "reference_lines", "point_labels"].map((name) => draw(name, { type: "dict", default: {} })),
  draw("line_width", { type: "float", default: 1.2, section: "appearance" }),
  draw("series_styles", { type: "dict", default: {}, section: "appearance", widget: "series_styles" }),
];
const LAYOUT = [{ section: "data", title: "What to plot" }, { section: "runs", title: "Which runs" }, { section: "axes", title: "Axes" }, { section: "appearance", title: "Marks and colours" }];
const REGISTRY = {
  routines: [
    { name: "curves", kind: "plot", title: "Curves", category: "Training curves", description: "Metrics over epochs.", params: PARAMS, layout: LAYOUT, help: {}, split_by: ["quantity", "source"] },
    { name: "scatter", kind: "plot", title: "Scatter", category: "Trade-offs", description: "One metric against another.", params: [runs], layout: LAYOUT, help: {}, split_by: ["source"] },
    { name: "summary", kind: "table", title: "Summary", category: "Tables", description: "Mean and spread.", params: [runs], layout: LAYOUT, help: {} },
  ],
  categories: ["Training curves", "Trade-offs", "Tables"],
  style_defaults: { bundle: "neurips2024", palette: "okabe_ito", width: "half", height: 1, latex: false, grid: true },
  bundles: ["neurips2024", "icml2024"],
  palettes: ["okabe_ito", "paultol_muted"],
  workspace: "/results/.mlwiz",
  plotting_available: true,
};

function context(quantities = ["result:depth", "result:width"], extra = {}) {
  return {
    available_scopes: ["final_runs"], scope: "final_runs", sources: ["Model"], outer_folds: [1], configs: [], runs: 1, has_model_selection: false,
    quantities, histories: quantities, quantity_info: quantities.map((id) => ({ id, namespace: "result" })),
    hyperparameters: [], numeric_hyperparameters: [], varying_hyperparameters: ["optimizer.lr"], defaults: { history_quantities: [quantities[0]] },
    groupings: ["source", "quantity"], requirements: {}, data_splits: {}, ...extra,
  };
}

/** State of a background job, as the server sends it. */
const job = (extra = {}) => ({ id: "job", mode: "editor", status: "finished", elapsed: 0, progress: { text: "Starting", completed: 0, total: 0 },
  current: null, completed: 0, succeeded: 0, total: 1, errors: [], result: null, ...extra });
const image = (extra = {}) => ({ kind: "plot", format: "png", image: "data:image/png;base64,abc", rows: 1, warnings: [], ...extra });

/** A dashboard page with the editor bound; ``fetch(url, body, options)`` may return a response or undefined. */
function setup(fetch = () => undefined, { registry = REGISTRY, experiments = [{ path: "fixed_mlp", label: "fixed_mlp" }] } = {}) {
  const dom = new JSDOM(html, { runScripts: "outside-only", url: "http://localhost" });
  const w = dom.window, d = w.document, calls = [];
  w.HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  w.HTMLDialogElement.prototype.close = function () { this.open = false; this.dispatchEvent(new w.Event("close")); };
  w.fetch = async (url, options = {}) => {
    const body = options.body ? JSON.parse(options.body) : undefined;
    calls.push({ url, body });
    const answer = await fetch(url, body, options);
    if (answer) return answer;
    if (url.startsWith("/api/analysis/context")) return response(context());
    if (url.startsWith("/api/analysis/inputs")) return response({ inputs: [] });
    if (url.endsWith("/start")) return response({ job: job({ result: image() }) });
    return response({ items: [] });
  };
  for (const name of MODULES) {
    let source = fs.readFileSync(path.join(assets, name), "utf8");
    if (name === "custom_plots.js") {
      const exported = "window.MLWizCustomPlots = { activate: initialize, state };";
      assert.ok(source.includes(exported));
      source = source.replace(exported, `window.MLWizCustomPlots = { activate: initialize, state, hooks: { ${HOOKS} } };`);
    }
    w.eval(source);
  }
  const app = w.MLWizCustomPlots;
  app.state.registry = registry;
  app.state.experiments = experiments;
  app.state.initialized = true;
  app.hooks.bind();
  d.getElementById("cp-auto").checked = false;
  d.getElementById("cp-editor").hidden = false;
  const q = (selector) => { const node = d.querySelector(selector); assert.ok(node, selector); return node; };
  const button = (text, root = d) => {
    const node = [...root.querySelectorAll("button")].find((item) => item.textContent.trim() === text);
    assert.ok(node, `button ${text}`);
    return node;
  };
  const change = (selector, value) => {
    const control = q(selector);
    if (control.type === "checkbox") control.checked = value; else control.value = value;
    control.dispatchEvent(new w.Event("change"));
    control.dispatchEvent(new w.Event("input"));
  };
  return { dom, w, d, app, calls, q, button, change, close: () => dom.window.close() };
}

module.exports = { setup, response, deferred, tick, context, job, image, REGISTRY, assets, MODULES };
