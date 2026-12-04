/* How a plot looks, in the order it is applied: the figure's paper style, the
   plot's options, per-series styles, then objects styled by clicking the
   preview. "Your changes" lists every layer that differs from its default,
   each with its own reset. */
(() => {
  const SHOW = [["title", "Title"], ["xlabel", "X label"], ["ylabel", "Y label"],
    ["xticklabels", "X tick labels"], ["yticklabels", "Y tick labels"], ["legend", "Legend"]];
  const SERIES_LABELS = { color: "colour", line_width: "line width", linestyle: "line style", marker: "marker",
    marker_size: "marker size", opacity: "opacity", visible: "visible", label: "legend name", mark: "marks" };

  function display(value) {
    if (Array.isArray(value)) return value.length ? value.join(", ") : "none";
    if (value && typeof value === "object") return Object.entries(value).map(([key, item]) => `${key}=${display(item)}`).join(", ");
    if (value === "" || value === null || value === undefined) return "automatic";
    if (value === true) return "on";
    if (value === false) return "off";
    return String(value);
  }

  function create(editor) {
    const { state, el, make, clone, same } = editor;

    function showDefault(key) {
      const figure = state.document;
      if (key === "xlabel") return !figure.xlabel;
      if (key === "ylabel") return !figure.ylabel;
      if (key === "legend") return figure.legend !== "none";
      return true;
    }

    function renderShow(container) {
      const view = state.view;
      const group = make("fieldset", "cp-group");
      group.append(make("legend", "", "Show on this plot"));
      const grid = make("div", "cp-fields cp-show-grid");
      for (const [key, label] of SHOW) {
        const wrapper = make("label", "cp-check");
        const box = document.createElement("input");
        box.type = "checkbox";
        box.checked = view.show?.[key] ?? showDefault(key);
        box.setAttribute("aria-label", `Show ${label.toLowerCase()}`);
        box.addEventListener("change", () => {
          view.show ||= {};
          if (box.checked === showDefault(key)) delete view.show[key]; else view.show[key] = box.checked;
          editor.changed("draw");
          renderOverrides();
        });
        wrapper.append(box, make("span", "", label));
        grid.append(wrapper);
      }
      group.append(grid);
      container.append(group);
    }

    function objectLabel(panel, key) {
      return (state.objects || []).find((object) => object.panel === panel && object.key === key)?.label || key;
    }

    function entry(text, reset) {
      const row = make("li", "cp-override");
      row.append(make("span", "", text));
      const button = make("button", "cp-small", "Reset");
      button.type = "button";
      button.setAttribute("aria-label", `Reset ${text}`);
      button.addEventListener("click", () => { reset(); editor.changed("draw"); editor.renderForm(); });
      row.append(button);
      return row;
    }

    /** Every appearance setting of the selected plot that differs from its default. */
    function panelOverrides() {
      const view = state.view, index = state.selection;
      const definition = editor.routine(view.plot);
      const rows = [];
      for (const field of definition.params) {
        if (field.stage !== "draw" || field.name === "series_styles" || same(view.options[field.name], field.default)) continue;
        rows.push(entry(`${field.label}: ${display(view.options[field.name])}`, () => {
          view.options[field.name] = clone(field.default);
          state.touched.delete(field.name);
        }));
      }
      for (const [label, style] of Object.entries(view.options.series_styles || {})) {
        const parts = Object.entries(style).map(([key, value]) => `${SERIES_LABELS[key] || key} ${display(value)}`);
        rows.push(entry(`Series “${label}”: ${parts.join(", ") || "no change"}`, () => {
          delete view.options.series_styles[label];
        }));
      }
      for (const [key, value] of Object.entries(view.show || {})) {
        const label = SHOW.find(([name]) => name === key)?.[1] || key;
        rows.push(entry(`${label}: ${value ? "shown" : "hidden"}`, () => { delete view.show[key]; }));
      }
      for (const [key, style] of Object.entries(view.objects || {})) {
        rows.push(entry(`${objectLabel(index, key)}: ${display(style)}`, () => {
          delete view.objects[key];
          if (!Object.keys(view.objects).length) delete view.objects;
        }));
      }
      return rows;
    }

    function figureOverrides() {
      const figure = state.document;
      const rows = [];
      for (const [key, value] of Object.entries(figure.style || {})) {
        const fallback = state.registry.style_defaults?.[key];
        if (same(value, fallback)) continue;
        rows.push(entry(`Paper style ${key}: ${display(value)}`, () => { figure.style[key] = clone(fallback); }));
      }
      for (const [key, style] of Object.entries(figure.objects || {})) {
        rows.push(entry(`${objectLabel(null, key)}: ${display(style)}`, () => {
          delete figure.objects[key];
          if (!Object.keys(figure.objects).length) delete figure.objects;
        }));
      }
      return rows;
    }

    function renderOverrides() {
      const target = el("cp-overrides");
      if (!target) return;
      const rows = state.selection === "figure" ? figureOverrides() : panelOverrides();
      target.replaceChildren(...(rows.length ? rows : [make("li", "cp-empty", "Nothing changed yet.")]));
    }

    function render() {
      const container = el("cp-fields-appearance");
      const definition = editor.routine(state.view.plot);
      editor.fields.sections(container, definition, ["axes", "appearance"]);
      renderShow(container);
      renderOverrides();
    }

    /** The figure tab reuses the overrides list for style and figure-level objects. */
    function renderFigure() {
      const group = el("cp-overrides-group");
      el("cp-tab-figure").append(group);
      renderOverrides();
    }

    function restoreHome() {
      el("cp-tab-appearance").append(el("cp-overrides-group"));
    }

    return { render, renderFigure, renderOverrides, restoreHome, display };
  }

  window.MLWizAnalysisAppearance = { create, display };
})();
