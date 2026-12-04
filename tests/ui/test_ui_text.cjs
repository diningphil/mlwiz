/* The Plots and tables UI speaks of data, plots, tables, figures and saved
   items. Internal names (routine, spec, artifact, evaluator, view) stay out of it. */
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { setup, tick } = require("./harness.cjs");

const BANNED = /\b(routines?|specs?|artifacts?|evaluators?|views?)\b/i;

function visibleText(root) {
  const parts = [root.textContent];
  for (const node of root.querySelectorAll("*")) {
    for (const name of ["placeholder", "title", "aria-label"]) if (node.getAttribute(name)) parts.push(node.getAttribute(name));
  }
  return parts.join("\n");
}

function check(h, where) {
  const roots = [h.q("#custom-plots-view"), ...h.d.querySelectorAll("dialog.cp-dialog")];
  for (const root of roots) {
    const text = visibleText(root);
    const match = BANNED.exec(text);
    assert.equal(match, null, `${where}: '${match?.[0]}' in …${text.slice(Math.max(0, (match?.index || 0) - 60), (match?.index || 0) + 40)}…`);
  }
}

test("no internal jargon in any state of the editor", async () => {
  const h = setup();
  try {
    check(h, "page");
    h.app.hooks.openDocument({ panels: [{ plot: "curves", data: { experiments: ["fixed_mlp"] } }, { plot: "scatter", data: { experiments: ["fixed_mlp"] } }] });
    await tick();
    check(h, "figure");
    h.app.hooks.select(0);
    await tick();
    for (const tab of ["Data", "Plot", "Appearance"]) {
      h.button(tab).click();
      check(h, `plot ${tab}`);
    }
    h.app.hooks.openPicker("plot");
    check(h, "picker");
    h.q("#cp-picker").close();
    h.button("Split into panels…").click();
    check(h, "split");
    h.q("#cp-split-dialog").close();
    h.app.hooks.openDocument({ table: "summary", data: { experiments: ["fixed_mlp"] } });
    await tick();
    for (const tab of ["Data", "Table"]) {
      h.button(tab).click();
      check(h, `table ${tab}`);
    }
    h.app.state.saved = [{ id: "a", updated: 1, document: { name: "A", panels: [{ plot: "curves", data: { experiments: ["x"] } }] } }];
    h.app.hooks.renderSaved();
    check(h, "saved");
  } finally { h.close(); }
});
