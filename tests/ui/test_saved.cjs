const { test } = require("node:test");
const assert = require("node:assert/strict");
const { setup, response, deferred, tick, image, job: anyJob } = require("./harness.cjs");

const figure = (name, extra = {}) => ({ name, panels: [{ plot: "curves", data: { experiments: [{ path: "fixed_mlp", label: "" }] } }], ...extra });
const records = (count) => Array.from({ length: count }, (_, i) => ({ id: `plot-${i}`, updated: 1, document: figure(`Plot ${i}`), preview: null }));
const job = (status = "running", extra = {}) => anyJob({ id: "server-job", mode: "bulk", status, total: 3, current: { id: "plot-0", name: "Plot 0" }, ...extra });

test("Update previews asks the server for changed or missing previews only, and reports progress", async () => {
  let request;
  const done = job("finished", { completed: 3, succeeded: 2, errors: [{ name: "Plot 1", message: "Bad configuration" }] });
  const h = setup((url, body) => {
    if (url.endsWith("/start")) { request = body; return response({ job: job() }); }
    if (url.includes("/jobs?id=")) return response({ job: done });
    if (url === "/api/analysis/items") return response({ items: records(3) });
    return undefined;
  });
  try {
    await h.app.hooks.jobs.updatePreviews();
    assert.deepEqual(request, { mode: "bulk", update_only: true });
    assert.ok(!h.calls.some((call) => call.url === "/api/analysis/render"), "the browser does not own the queue");
    assert.equal(h.q("#cp-bulk-status").textContent, "Done: 2 of 3 updated, 1 failed.");
    assert.match(h.q("#cp-bulk-errors").textContent, /Bad configuration/);
    assert.equal(h.q("#cp-update-previews").disabled, false);
  } finally { h.close(); }
});

test("nothing to update is reported as up to date", async () => {
  const h = setup((url) => url.endsWith("/start") ? response({ job: job("finished", { total: 0 }) }) : undefined);
  try {
    await h.app.hooks.jobs.updatePreviews();
    assert.equal(h.q("#cp-bulk-status").textContent, "Every preview is up to date.");
  } finally { h.close(); }
});

test("cancelling targets the server job and a second press does not start another", async () => {
  const entered = deferred(), finish = deferred();
  let starts = 0, cancels = 0;
  const h = setup(async (url) => {
    if (url.endsWith("/start")) { starts++; return response({ job: job() }); }
    if (url.endsWith("/cancel")) { cancels++; return response({ job: job("cancelling") }); }
    if (url.includes("id=")) { entered.resolve(); await finish.promise; return response({ job: job("cancelled", { completed: 1, succeeded: 1 }) }); }
    return undefined;
  });
  try {
    const active = h.app.hooks.jobs.updatePreviews();
    await entered.promise;
    await h.app.hooks.jobs.updatePreviews();
    await h.app.hooks.jobs.cancel();
    assert.equal(h.button("Cancel", h.q("#cp-bulk-progress")).disabled, true);
    finish.resolve();
    await active;
    assert.equal(starts, 1);
    assert.equal(cancels, 1);
    assert.equal(h.q("#cp-bulk-status").textContent, "Stopped: 1 of 3 updated.");
  } finally { h.close(); }
});

test("reopening Saved reconnects to a running update without restarting it", async () => {
  const h = setup((url) => {
    if (url.includes("mode=bulk")) return response({ job: job() });
    if (url.includes("id=")) return response({ job: job("finished", { completed: 3, succeeded: 3 }) });
    return undefined;
  });
  try {
    await h.app.hooks.jobs.reconnect();
    assert.ok(!h.calls.some((call) => call.url.endsWith("/start")));
    assert.equal(h.q("#cp-bulk-status").textContent, "Done: 3 of 3 updated.");
  } finally { h.close(); }
});

test("a lost progress request restores the button", async () => {
  const h = setup((url) => { if (url.endsWith("/start")) return response({ job: job() }); if (url.includes("id=")) throw new Error("Offline"); return url === "/api/analysis/items" ? response({ items: records(1) }) : undefined; });
  try {
    h.app.state.saved = records(1);
    await h.app.hooks.jobs.updatePreviews();
    assert.equal(h.app.state.bulkRender, null);
    assert.equal(h.q("#cp-update-previews").disabled, false);
    assert.match(h.q("#cp-bulk-status").textContent, /Lost track/);
  } finally { h.close(); }
});

test("Saved shows what is being updated and each preview as soon as it is ready", async () => {
  const steps = [
    job("running", { elapsed: 65, progress: { text: "Evaluating · Widths · POL, run 2 of 4", completed: 1, total: 4 } }),
    job("running", { completed: 1, current: { id: "plot-1", name: "Plot 1" }, last_preview: { id: "plot-0", rendered: 5 } }),
  ];
  const entered = [deferred(), deferred()], resume = [deferred(), deferred()];
  let step = 0;
  const h = setup(async (url) => {
    if (url.endsWith("/start")) return response({ job: steps[0] });
    if (url.includes("/jobs?id=")) {
      const index = step++;
      entered[index]?.resolve();
      await resume[index]?.promise;
      return response({ job: steps[index + 1] || job("finished", { completed: 3, succeeded: 3, current: null }) });
    }
    if (url === "/api/analysis/items?id=plot-0") return response({ items: [{ ...records(1)[0], preview: { image: "data:image/png;base64,new", rendered: 5 } }] });
    if (url === "/api/analysis/items") return response({ items: records(3) });
    return undefined;
  });
  const updating = () => [...h.d.querySelectorAll(".cp-saved-preview")].map((node) => node.classList.contains("cp-updating"));
  try {
    const active = h.app.hooks.jobs.updatePreviews();
    await entered[0].promise;
    const box = h.q("#cp-bulk-progress");
    assert.equal(box.hidden, false);
    assert.match(box.textContent, /Updating 1 of 3: Plot 0 · Evaluating · Widths · POL, run 2 of 4/);
    assert.match(box.textContent, /1 min 5 s/);
    assert.ok(Math.abs(box.querySelector("progress").value - 0.25 / 3) < 1e-9);
    assert.deepEqual(updating(), [true, false, false]);
    resume[0].resolve();
    await entered[1].promise;
    await tick();
    assert.deepEqual(updating(), [false, true, false]);
    assert.equal(h.q(".cp-saved-preview img").src, "data:image/png;base64,new");
    resume[1].resolve();
    await active;
    assert.equal(box.hidden, true);
  } finally { h.close(); }
});

test("a render that a newer one replaces is cancelled on the server", async () => {
  const cancelled = [], first = deferred();
  const h = setup(async (url, body) => {
    if (url.endsWith("/start")) return response({ job: body.document.name === "A" ? anyJob({ id: "a", status: "running" }) : anyJob({ id: "b", result: image() }) });
    if (url.endsWith("/cancel")) { cancelled.push(body.id); first.resolve(); return response({ job: anyJob({ id: "a", status: "cancelling" }) }); }
    if (url.includes("/jobs?id=a")) { await first.promise; return response({ job: anyJob({ id: "a", status: "cancelled" }) }); }
    return undefined;
  });
  try {
    h.app.hooks.openDocument(figure("A"));
    const late = h.app.hooks.renderPreview();
    await tick();
    h.app.hooks.openDocument(figure("B"));
    await h.app.hooks.renderPreview();
    await late;
    assert.deepEqual(cancelled, ["a"]);
    assert.ok(h.q("#cp-preview img"));
  } finally { h.close(); }
});

test("saved figures and tables are grouped and searchable across their plots", async () => {
  const h = setup();
  try {
    h.app.state.saved = [
      { id: "table", updated: 1, document: { table: "summary", name: "Results", description: "Frozen validation means", data: { experiments: [] } } },
      { id: "figure", updated: 1, document: { name: "Paper Figure 3", panels: [{ plot: "scatter", data: { experiments: [{ path: "covertype_run", label: "Covertype" }] } }, { plot: "curves", data: { experiments: [] } }] } },
      { id: "plot", updated: 1, document: figure("Learning curve") },
    ];
    h.app.hooks.renderSaved();
    const groups = () => [...h.q("#cp-saved-list").children];
    assert.deepEqual(groups().map((group) => group.querySelector("summary").textContent), ["Figures (2)", "Tables (1)"]);
    assert.match(groups()[0].textContent, /Figure · 2 plots · Covertype/);
    assert.match(groups()[0].textContent, /Plot · Curves/);
    h.change("#cp-saved-search", "COVERTYPE scatter");
    h.app.hooks.renderSaved();
    assert.equal(groups()[0].querySelectorAll(".cp-saved-row").length, 1);
    assert.equal(h.q("#cp-saved-results").textContent, "1 of 3 match");
    h.change("#cp-saved-search", "frozen means");
    h.app.hooks.renderSaved();
    assert.equal(groups()[1].open, true);
    assert.equal(h.app.state.saved.length, 3);
  } finally { h.close(); }
});

test("a late render cannot replace the preview of a newer document", async () => {
  const first = deferred(), entered = deferred();
  let calls = 0;
  const requests = [];
  const h = setup(async (url, body) => {
    if (!url.endsWith("/start")) return undefined;
    requests.push(body);
    if (body.document.name === "A" && ++calls === 1) { entered.resolve(); await first.promise; }
    return response({ job: job("finished", { result: { kind: "plot", rows: 4, format: "png", image: `data:image/png;base64,${body.document.name}`, warnings: [] } }) });
  });
  try {
    h.app.hooks.openDocument(figure("A"));
    const late = h.app.hooks.renderPreview();
    await entered.promise;
    h.app.hooks.openDocument(figure("B"));
    await h.app.hooks.renderPreview();
    first.resolve();
    await late;
    assert.equal(h.q("#cp-preview img").src, "data:image/png;base64,B");
    await h.app.hooks.renderPreview(true);
    assert.equal(requests.at(-1).reuse, false);
    assert.equal(requests.at(-1).refresh, false);
  } finally { h.close(); }
});

test("the status says whether data was read now or reused", async () => {
  const stored = Date.UTC(2026, 11, 3, 15, 0) / 1000;
  for (const [info, pattern] of [[{ stored, computed: false }, /using data read on/], [{ stored, computed: true }, /read from the experiments/]]) {
    const h = setup((url) => url.endsWith("/start")
      ? response({ job: job("finished", { result: { kind: "plot", rows: 4, format: "png", image: "data:image/png;base64,a", warnings: [], data_info: info } }) })
      : undefined);
    try {
      h.app.hooks.openDocument(figure("A"));
      await h.app.hooks.renderPreview(true);
      assert.match(h.q("#cp-status").textContent, pattern);
    } finally { h.close(); }
  }
});

test("imported data renders without experiments", async () => {
  let submitted;
  const h = setup((url, body) => {
    if (url.endsWith("/start")) { submitted = body; return response({ job: job("finished", { result: { kind: "plot", rows: 1, format: "png", image: "data:image/png;base64,a", warnings: [] } }) }); }
    if (url === "/api/analysis/input-context") return response({ sources: [], quantities: ["accuracy"] });
    return undefined;
  });
  try {
    h.app.hooks.openDocument({ panels: [{ plot: "scatter", data: { artifact: "pruning", coordinate: "fraction", where: { method: ["soft"] } } }] });
    await tick();
    await h.app.hooks.renderPreview();
    assert.equal(submitted.document.panels[0].data.coordinate, "fraction");
    assert.deepEqual(submitted.document.panels[0].data.where.method, ["soft"]);
    assert.equal(h.app.state.context.quantities[0], "accuracy");
  } finally { h.close(); }
});
