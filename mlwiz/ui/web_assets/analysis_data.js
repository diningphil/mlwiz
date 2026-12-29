/* The Data tab of one plot or table: where its values come from (the results of
   experiments, imported data or what your functions measure), which rows to keep, and what the experiments contain. */
(() => {
  function create(editor) {
    const { state, el, make, clone, same } = editor;
    const name = window.MLWizAnalysisDocuments.name;
    const stored = window.MLWizAnalysisDocuments.stored;
    const title = (item) => item.provenance?.title || item.provenance?.label || item.data.artifact || item.data.evaluation;

    /** Options whose meaning depends on the data; they restart from their defaults when the data source changes. */
    const DATA_BOUND = ["where", "configs", "outer_folds", "xmin", "xmax", "ymin", "ymax", "xlabel", "ylabel",
      "xticks", "yticks", "reference_lines", "point_labels", "series_styles"];

    function resetOptions(names) {
      const definition = editor.routine(name(state.view));
      for (const key of names) {
        const field = definition.params.find((item) => item.name === key);
        if (!field) continue;
        state.view.options[key] = clone(field.default);
        state.touched.delete(key);
        state.preferred.delete(key);
      }
    }

    function useSource(active, entry) {
      const chosen = active.data.experiments;
      const experiments = chosen?.length ? chosen : editor.currentExperimentSources();
      active.data = entry ? { experiments: entry.data.artifact ? [] : experiments, ...clone(entry.data) } : { experiments };
      if (active.table && active.presentation) {
        for (const key of ["columns", "labels", "formats", "where", "pivot", "sort", "group_by", "search"]) delete active.presentation[key];
      }
      resetOptions(DATA_BOUND);
      const definition = editor.routine(name(active));
      const has = (key) => definition.params.some((field) => field.name === key);
      const summary = entry?.schema.kind === "summary";
      if (has("spread")) active.options.spread = summary ? "stored" : clone(definition.params.find((field) => field.name === "spread").default);
      if (has("level")) active.options.level = summary ? "config" : "run";
      if (summary && has("show_runs")) active.options.show_runs = false;
      delete active.objects;
      state.contextKey = "";
    }

    /** The data source chooser; shown only when there is something else than experiment results. */
    async function renderInputs() {
      const target = el("cp-input-controls");
      const active = state.view, examples = state.examplesMode;
      try {
        const result = await editor.api("/api/analysis/inputs" + (examples ? "?examples=1" : ""));
        if (state.view !== active || examples !== state.examplesMode) return;
        target.replaceChildren();
        state.inputCatalog = result.inputs || [];
        const records = name(active) === "records";
        const only = editor.routine(name(active)).evaluation;
        const entries = state.inputCatalog
          .filter((item) => (item.schema.kind === "records") === records)
          .filter((item) => !only || item.data.evaluation === only)
          .filter((item) => !item.superseded_by || item.data.artifact === active.data.artifact)
          .filter((item, index, all) => all.findIndex((other) => same(other.data, item.data)) === index);
        if (!entries.length && !stored(active.data)) return;
        const selected = entries.findIndex((item) =>
          item.data.artifact === active.data.artifact && item.data.evaluation === active.data.evaluation);
        const select = document.createElement("select");
        select.setAttribute("aria-label", "Data source");
        if (!only) select.append(new Option("Experiment results", ""));
        entries.forEach((item, index) => select.append(new Option(`${item.data.artifact ? "Imported" : "Measured"} · ${title(item)}`, String(index))));
        if (stored(active.data) && selected < 0) select.append(new Option("Data not found", "missing"));
        select.value = stored(active.data) ? (selected < 0 ? "missing" : String(selected)) : "";
        select.addEventListener("change", () => {
          if (state.view !== active || select.value === "missing") return;
          useSource(active, select.value === "" ? null : entries[Number(select.value)]);
          render();
          editor.changed("data", { context: true });
        });
        const label = make("label", "cp-field cp-wide");
        label.append(make("span", "", "Data source"), select);
        target.append(label);
        if (selected < 0) return;
        const filters = make("div", "cp-data-filters cp-wide");
        filters.id = "cp-data-filters";
        target.append(filters);
        renderFilters();
      } catch (error) {
        if (state.view === active) editor.notice(error);
      }
    }

    /** The x coordinate and the row filters of imported or measured data (for example one benchmark dataset). */
    function renderFilters() {
      const target = el("cp-data-filters"), active = state.view;
      if (!target || !active || state.contextView !== active) return;
      target.replaceChildren();
      renderCoordinate(target, active);
      const columns = state.context.data_filters || [];
      if (!columns.length) return;
      target.append(make("strong", "", "Keep only rows where"));
      const mapping = clone(active.data.where || {});
      const write = (next) => {
        if (state.view !== active) return;
        active.data.where = clone(next);
        if (!Object.keys(active.data.where).length) delete active.data.where;
        editor.changed("data", { context: true });
        renderFilters();
      };
      for (const [key, wanted] of Object.entries(mapping)) {
        const column = columns.find((item) => item.name === key);
        const row = make("label", "cp-data-filter");
        row.append(make("span", "", column?.label || key));
        const select = document.createElement("select");
        select.setAttribute("aria-label", `Filter ${key}`);
        select.multiple = Array.isArray(wanted);
        if (select.multiple) select.size = 4;
        const chosen = Array.isArray(wanted) ? wanted : [wanted];
        const values = [...(column?.values || [])];
        for (const value of chosen) if (!values.some((item) => same(item, value))) values.push(value);
        for (const value of values) {
          const option = new Option(String(value), JSON.stringify(value));
          option.selected = chosen.some((item) => same(item, value));
          select.append(option);
        }
        select.addEventListener("change", () => {
          const next = { ...mapping };
          if (select.multiple) {
            const picked = Array.from(select.selectedOptions).map((option) => JSON.parse(option.value));
            if (picked.length) next[key] = picked; else delete next[key];
          } else {
            next[key] = JSON.parse(select.value);
          }
          write(next);
        });
        const several = make("button", "cp-small", select.multiple ? "One value" : "Several values");
        several.type = "button";
        several.addEventListener("click", () => write({ ...mapping, [key]: select.multiple ? chosen[0] : chosen }));
        const remove = make("button", "cp-icon", "×");
        remove.type = "button";
        remove.setAttribute("aria-label", `Remove filter on ${key}`);
        remove.addEventListener("click", () => { const next = { ...mapping }; delete next[key]; write(next); });
        row.append(select, several, remove);
        target.append(row);
      }
      const add = document.createElement("select");
      add.setAttribute("aria-label", "Add a row filter");
      add.append(new Option("Add a filter…", ""));
      for (const column of columns) if (!(column.name in mapping)) add.append(new Option(column.label, column.name));
      add.addEventListener("change", () => {
        const column = columns.find((item) => item.name === add.value);
        if (column) write({ ...mapping, [column.name]: column.values[0] });
      });
      target.append(add);
    }

    function renderCoordinate(target, active) {
      const coordinates = Object.entries(state.context.input_schema?.coordinates || {});
      if (!coordinates.length || editor.routine(name(active)).evaluation) return;
      const control = document.createElement("select");
      control.setAttribute("aria-label", "Coordinate");
      for (const [key, meta] of coordinates) control.append(new Option(meta.label || key, key));
      control.value = active.data.coordinate || coordinates[0][0];
      control.addEventListener("change", () => {
        if (state.view !== active) return;
        active.data.coordinate = control.value;
        editor.changed("data", { context: true });
      });
      const wrapper = make("label", "cp-field");
      wrapper.append(make("span", "", "Coordinate"), control);
      target.append(wrapper);
    }

    function renderSources() {
      const container = el("cp-sources");
      container.replaceChildren();
      const experiments = editor.experimentList();
      const view = state.view;
      el("cp-add-source").hidden = name(view) === "records";
      view.data.experiments.forEach((source, index) => {
        const row = make("div", "cp-source-row");
        const select = document.createElement("select");
        select.setAttribute("aria-label", `Experiment ${index + 1}`);
        for (const experiment of experiments) select.append(new Option(experiment.path, experiment.path));
        if (source.path && !experiments.some((experiment) => experiment.path === source.path)) {
          select.append(new Option(`${source.path} (not found)`, source.path));
        }
        select.value = source.path;
        select.addEventListener("change", () => {
          source.path = select.value;
          if (!source.label || experiments.some((experiment) => experiment.label === source.label)) {
            source.label = experiments.find((experiment) => experiment.path === select.value)?.label || "";
            renderSources();
          }
          editor.changed("data", { context: true });
        });
        const label = document.createElement("input");
        label.type = "text";
        label.placeholder = "Name in the legend";
        label.setAttribute("aria-label", `Legend name of experiment ${index + 1}`);
        label.value = source.label;
        label.addEventListener("change", () => {
          source.label = label.value;
          editor.changed("data");
          editor.renderFields();
        });
        const remove = make("button", "cp-icon", "×");
        remove.type = "button";
        remove.setAttribute("aria-label", "Remove experiment");
        remove.addEventListener("click", () => {
          view.data.experiments.splice(index, 1);
          renderSources();
          editor.changed("data", { context: true });
        });
        row.append(select, label, remove);
        container.append(row);
      });
    }

    function addSource() {
      const used = new Set(state.view.data.experiments.map((source) => source.path));
      const list = editor.experimentList();
      const next = list.find((experiment) => !used.has(experiment.path)) || list[0];
      state.view.data.experiments.push({ path: next?.path || "", label: next?.label || "" });
      renderSources();
      editor.changed("data", { context: true });
    }

    function renderContextInfo() {
      const info = el("cp-context-info");
      const ctx = state.context;
      if (!ctx?.sources?.length) {
        info.textContent = "";
        return;
      }
      const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;
      const parts = [
        plural(ctx.outer_folds.length, "outer fold"),
        ctx.has_model_selection ? plural(ctx.configs.length, "configuration") : "no model selection",
        plural(ctx.runs, ctx.scope === "model_selection" ? "model-selection run" : "final run"),
        plural(ctx.varying_hyperparameters.length, "varying hyperparameter"),
      ];
      const entries = Object.entries(ctx.data_splits || {});
      const files = [...new Set(entries.filter(([, item]) => item.file).map(([, item]) => item.file))];
      const missing = entries.filter(([, item]) => item.origin === "missing").length;
      const lines = [`These experiments contain ${parts.join(", ")}.`];
      if (files.length) lines.push(`Data splits: ${files.join("; ")}`);
      if (missing) lines.push("The data splits file is not recorded; pass --splits-root to locate it.");
      info.textContent = lines.join("\n");
    }

    function render() {
      const comparison = name(state.view) === "comparison";
      el("cp-tab-data").classList.toggle("cp-comparison", comparison);
      if (comparison) return;
      renderInputs();
      renderSources();
      renderContextInfo();
    }

    return { render, renderFilters, renderSources, renderContextInfo, addSource };
  }

  window.MLWizAnalysisData = { create };
})();
