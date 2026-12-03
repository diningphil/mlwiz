/* The outline of the open document (the figure and its plots, or one table)
   and the figure settings: layout and paper style. */
(() => {
  function create(editor) {
    const { state, el, make, clone } = editor;
    const model = window.MLWizAnalysisDocuments;

    function button(text, action, { label = text, disabled = false, className = "cp-small" } = {}) {
      const node = make("button", className, text);
      node.type = "button";
      node.disabled = disabled;
      node.title = label;
      node.setAttribute("aria-label", label);
      node.addEventListener("click", (event) => { event.stopPropagation(); action(); });
      return node;
    }

    function summary(panel) {
      const data = panel.data || {};
      const entry = (state.inputCatalog || []).find((item) => item.data.artifact === data.artifact && item.data.evaluation === data.evaluation);
      const source = entry?.provenance?.title || data.artifact || data.evaluation ||
        (data.experiments || []).map((item) => item.label || item.path).filter(Boolean).join(", ") || "No experiment chosen";
      const options = panel.options || {};
      const what = options.quantities?.join(", ") || options.y_quantity || options.quantity || "";
      return what ? `${source} · ${what}` : source;
    }

    /** Edit the compacted document and reopen it with ``selection`` selected. */
    function edit(change, selection) {
      const document = editor.currentDocument();
      const next = change(document) ?? selection;
      editor.openDocument(document, { examples: state.examplesMode, savedId: state.savedId, selection: next });
    }

    function addPanel() {
      edit((document) => {
        const from = document.panels[typeof state.selection === "number" ? state.selection : document.panels.length - 1];
        const definition = editor.routine(from.plot);
        const keep = Object.fromEntries(["scope", "outer_folds", "configs", "where"]
          .filter((key) => definition?.params.some((field) => field.name === key) && from.options?.[key] !== undefined)
          .map((key) => [key, clone(from.options[key])]));
        document.panels.push({ plot: from.plot, data: clone(from.data), options: keep });
        if (document.columns === 1 && document.panels.length === 2) document.columns = 2;
        return document.panels.length - 1;
      });
      editor.openPicker();
    }

    const move = (index, offset) => edit((document) => {
      const panels = document.panels;
      [panels[index], panels[index + offset]] = [panels[index + offset], panels[index]];
      return index + offset;
    });
    const duplicate = (index) => edit((document) => { document.panels.splice(index + 1, 0, clone(document.panels[index])); return index + 1; });
    const remove = (index) => edit((document) => {
      document.panels.splice(index, 1);
      if (!document.panels.some((panel) => panel.visible !== false)) delete document.panels[0].visible;
      return document.panels.length === 1 ? 0 : "figure";
    });
    const toggle = (index) => edit((document) => {
      const panel = document.panels[index];
      if (panel.visible === false) delete panel.visible; else panel.visible = false;
      return index;
    });

    function item(text, detail, selected, onSelect, tools = []) {
      const node = make("li", `cp-outline-item${selected ? " active" : ""}`);
      const main = make("button", "cp-outline-main");
      main.type = "button";
      main.setAttribute("aria-current", selected ? "true" : "false");
      main.append(make("strong", "", text), make("small", "", detail));
      main.addEventListener("click", onSelect);
      node.append(main);
      if (tools.length) {
        const bar = make("div", "cp-outline-tools");
        bar.append(...tools);
        node.append(bar);
      }
      return node;
    }

    function render() {
      const target = el("cp-outline");
      target.replaceChildren();
      const document = state.document;
      if (!document) return;
      const list = make("ul", "cp-outline-list");
      if (document.table) {
        const definition = editor.routine(document.table);
        list.append(item(document.name || definition.title, `Table · ${definition.title}`, true, () => {}));
        target.append(list);
        return;
      }
      const count = document.panels.length;
      list.append(item(document.name || "Untitled figure",
        `${count} plot${count === 1 ? "" : "s"} · ${document.columns || 2} column${(document.columns || 2) === 1 ? "" : "s"}`,
        state.selection === "figure", () => editor.select("figure")));
      document.panels.forEach((panel, index) => {
        const definition = editor.routine(panel.plot);
        const flags = [panel.visible === false ? "hidden" : "", state.outdated.includes(index) ? "out of date" : ""].filter(Boolean);
        const selected = state.selection === index;
        const tools = selected ? [
          button("↑", () => move(index, -1), { label: "Move up", disabled: index === 0 }),
          button("↓", () => move(index, 1), { label: "Move down", disabled: index === count - 1 }),
          button("Duplicate", () => duplicate(index)),
          button(panel.visible === false ? "Show" : "Hide", () => toggle(index), {
            disabled: panel.visible !== false && document.panels.filter((other) => other.visible !== false).length === 1,
          }),
          button("Remove", () => remove(index), { disabled: count === 1, className: "cp-small cp-danger" }),
        ] : [];
        const node = item(`Plot ${index + 1} · ${definition?.title || panel.plot}${flags.length ? ` (${flags.join(", ")})` : ""}`,
          summary(panel), selected, () => editor.select(index), tools);
        node.classList.add("cp-outline-panel");
        if (state.outdated.includes(index)) node.classList.add("cp-outdated");
        list.append(node);
      });
      target.append(list);
      const actions = make("div", "cp-outline-actions");
      const splittable = typeof state.selection === "number" && (editor.routine(document.panels[state.selection].plot)?.split_by || []).length;
      actions.append(button("Add plot", addPanel),
        button("Split into panels…", openSplit, {
          disabled: !splittable,
          label: splittable ? "One panel per experiment, metric or hyperparameter value" : "Select a plot to split it",
        }));
      target.append(actions);
    }

    // ---------------------------------------------------------------- //
    // Split into panels
    // ---------------------------------------------------------------- //

    const SPLIT_LABELS = { quantity: "Metric", source: "Experiment", outer_fold: "Outer fold", config: "Configuration" };

    function openSplit() {
      const index = state.selection;
      const definition = editor.routine(state.document.panels[index].plot);
      const select = el("cp-split-by");
      select.replaceChildren();
      for (const by of definition.split_by || []) select.append(new Option(SPLIT_LABELS[by] || by, by));
      const hyperparameters = (state.context.varying_hyperparameters || []);
      if (hyperparameters.length) {
        const group = document.createElement("optgroup");
        group.label = "Hyperparameter";
        for (const name of hyperparameters) group.append(new Option(name, `hp:${name}`));
        select.append(group);
      }
      el("cp-split-dialog").showModal();
    }

    async function applySplit() {
      const index = state.selection;
      try {
        const { document } = await editor.post("/api/analysis/split", {
          document: editor.currentDocument(), panel: index, by: el("cp-split-by").value, examples: state.examplesMode,
        });
        el("cp-split-dialog").close();
        editor.openDocument(document, { examples: state.examplesMode, savedId: state.savedId, selection: "figure" });
      } catch (error) {
        el("cp-split-dialog").close();
        editor.notice(error);
      }
    }

    // ---------------------------------------------------------------- //
    // Figure settings
    // ---------------------------------------------------------------- //

    function input(label, value, update, { type = "text", choices = null, wide = false, attrs = {} } = {}) {
      const wrapper = make("label", wide ? "cp-field cp-wide" : "cp-field");
      wrapper.append(make("span", "", label));
      const control = document.createElement(choices ? "select" : type === "textarea" ? "textarea" : "input");
      if (choices) for (const [key, text] of choices) control.append(new Option(text, key));
      else if (type !== "textarea") control.type = type;
      Object.assign(control, attrs);
      control.setAttribute("aria-label", label);
      if (type === "checkbox") control.checked = Boolean(value); else control.value = value ?? "";
      control.addEventListener("change", () => {
        if (!control.checkValidity()) return;
        update(type === "checkbox" ? control.checked : type === "number" ? (control.value === "" ? null : Number(control.value)) : control.value);
        editor.changed("draw");
        render();
      });
      if (type === "checkbox") { wrapper.classList.add("cp-check"); wrapper.prepend(control); } else wrapper.append(control);
      return wrapper;
    }

    function renderFigure() {
      const figure = state.document;
      const fields = el("cp-fields-figure");
      fields.replaceChildren(
        input("Name", figure.name, (value) => { figure.name = value; }, { wide: true }),
        input("Description", figure.description, (value) => { figure.description = value; }, { type: "textarea", wide: true }),
        input("Columns", figure.columns || 2, (value) => { figure.columns = value || 1; }, { type: "number", attrs: { min: 1, step: 1 } }),
        input("Legend", figure.legend || "each", (value) => { figure.legend = value; }, {
          choices: [["each", "On every plot"], ["shared", "One for the figure"], ["none", "None"]],
        }),
        input("Shared x label", figure.xlabel, (value) => { figure.xlabel = value; }),
        input("Shared y label", figure.ylabel, (value) => { figure.ylabel = value; }),
      );
      const size = figure.size || [null, null];
      for (const [index, label] of [[0, "Width (inches)"], [1, "Height (inches)"]]) {
        fields.append(input(label, size[index], (value) => {
          if (value === null) { delete figure.size; return; }
          figure.size ||= [7, 3 * Math.ceil(figure.panels.length / (figure.columns || 2))];
          figure.size[index] = value;
        }, { type: "number", attrs: { min: 0.1, max: 100, step: 0.1, placeholder: "From the paper style" } }));
      }
      fields.append(
        input("Same x range on every plot", figure.sharex, (value) => { figure.sharex = value; }, { type: "checkbox" }),
        input("Same y range on every plot", figure.sharey, (value) => { figure.sharey = value; }, { type: "checkbox" }),
        input("Tick labels only on the outer plots", figure.outer_labels, (value) => { figure.outer_labels = value; }, { type: "checkbox" }),
      );
      renderStyle(figure.style);
    }

    function renderStyle(style) {
      const container = el("cp-fields-style");
      const registry = state.registry;
      container.replaceChildren(
        input("Venue", style.bundle, (value) => { style.bundle = value; }, { choices: registry.bundles.map((item) => [item, item]) }),
        input("Colours", style.palette, (value) => { style.palette = value; }, {
          choices: registry.palettes.map((item) => [item, item === "okabe_ito" ? "Okabe–Ito (colour-blind safe)" : item]),
        }),
        input("Width", style.width, (value) => { style.width = value; }, { choices: [["half", "One column"], ["full", "Full page"]] }),
        input("Height scale", style.height, (value) => { style.height = value || 1; }, { type: "number", attrs: { min: 0.2, max: 5, step: 0.1 } }),
        input("LaTeX text", style.latex, (value) => { style.latex = value; }, { type: "checkbox" }),
        input("Grid lines", style.grid, (value) => { style.grid = value; }, { type: "checkbox" }),
      );
    }

    function bind() {
      el("cp-split-apply").addEventListener("click", applySplit);
      el("cp-split-cancel").addEventListener("click", () => el("cp-split-dialog").close());
    }

    return { render, renderFigure, bind, summary };
  }

  window.MLWizAnalysisOutline = { create };
})();
