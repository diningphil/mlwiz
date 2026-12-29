/* Plots and tables tab: examples, the editor and saved items.

   The editor has three panes. The outline lists the open figure and its
   plots (or one table); the preview renders the whole document; the
   inspector edits the selection. A figure selection shows layout and paper
   style. A plot selection shows its Data, Plot and Appearance. The panes
   live in analysis_outline.js, analysis_data.js, analysis_fields.js and
   analysis_appearance.js; this file holds state, context and rendering. */
(() => {
  "use strict";

  const storageKey = "mlwiz-plots-editor-v3";
  const model = window.MLWizAnalysisDocuments;
  const emptyContext = { quantities: [], quantity_info: [], hyperparameters: [], defaults: {}, requirements: {}, groupings: window.MLWizAnalysisFields.GROUPINGS };
  const state = {
    initialized: false,
    registry: null,
    experiments: [],
    exampleExperiments: [],
    examples: [],
    saved: [],
    savedGroups: { plot: true, table: true },
    inputCatalog: [],
    section: "examples",
    document: null,
    /** "figure" or the index of the selected plot; always 0 for a table. */
    selection: 0,
    get view() {
      if (!this.document) return null;
      if (this.document.table) return this.document;
      return typeof this.selection === "number" ? this.document.panels[this.selection] : null;
    },
    tab: "data",
    touched: new Set(),
    preferred: new Map(),
    savedId: null,
    examplesMode: false,
    context: emptyContext,
    contextKey: "",
    contextView: null,
    contextRequest: 0,
    contextPending: false,
    renderTimer: null,
    renderToken: 0,
    /** Id of the running job that renders the document. */
    renderJob: null,
    outdated: [],
    objects: [],
    pendingExample: null,
    pickerKind: "plot",
    newTable: false,
    thumbnails: new Map(),
    thumbnailQueue: [],
    thumbnailsRunning: 0,
    bulkRender: null,
  };

  const el = (id) => document.getElementById(id);
  const clone = model.copy;
  const same = model.same;

  function make(tag, className = "", text = "") {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  async function api(path, options = {}) {
    const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
    const text = await response.text();
    let payload = {};
    try {
      payload = text ? JSON.parse(text) : {};
    } catch (_error) {
      payload = { error: text };
    }
    if (!response.ok) throw requestError(payload, response.status);
    return payload;
  }

  function requestError(payload, status) {
    const error = new Error(payload.error || `Request failed (${status})`);
    error.details = Array.isArray(payload.details) ? payload.details : [];
    return error;
  }

  const errorText = (error) => [error.message, ...(error.details || []).map((detail) => `• ${detail}`)].join("\n");
  const post = (path, body) => api(path, { method: "POST", body: JSON.stringify(body) });

  function notice(message, kind = "error") {
    const box = el("cp-notice");
    const text = message instanceof Error ? message.message : message;
    const details = message instanceof Error ? message.details || [] : [];
    box.hidden = !text;
    box.replaceChildren();
    if (text) box.append(make("div", "cp-notice-title", text));
    if (details.length) {
      const list = make("ul", "cp-notice-details");
      list.replaceChildren(...details.map((detail) => make("li", "", detail)));
      box.append(list);
    }
    box.classList.toggle("error", kind === "error");
  }

  const routine = (name) => state.registry?.routines.find((item) => item.name === name) || null;
  const currentDocument = () => model.compact(state.document, state.registry);
  const experimentList = () => state.examplesMode ? state.exampleExperiments : state.experiments;

  /** The name of the only plot or table a template document holds, or null for a multi-plot figure. */
  const templateName = (document) => document.table || (document.panels?.length === 1 ? document.panels[0].plot : null);

  // ------------------------------------------------------------------ //
  // Opening documents and selecting parts of them
  // ------------------------------------------------------------------ //

  function openDocument(document, { examples = false, savedId = null, selection = null } = {}) {
    try { state.document = model.hydrate(document, state.registry); }
    catch (error) { notice(error); return false; }
    const panels = state.document.panels;
    state.selection = panels
      ? (selection === "figure" || (typeof selection === "number" && panels[selection]) ? selection : panels.length === 1 ? 0 : "figure")
      : 0;
    clearTimeout(state.renderTimer);
    state.renderToken += 1;
    el("cp-preview").replaceChildren();
    el("cp-warnings").replaceChildren();
    state.examplesMode = examples;
    state.savedId = savedId;
    state.outdated = [];
    state.objects = [];
    showStale();
    resetSelection();
    persist();
    renderForm();
    refreshEditorContext();
    return true;
  }

  function resetSelection() {
    const compacted = currentDocument();
    const item = compacted.panels ? compacted.panels[state.selection] : compacted;
    state.touched = new Set(Object.keys(item?.options || {}));
    state.preferred = new Map();
    state.context = emptyContext;
    state.contextView = null;
    state.contextKey = "";
  }

  /** Select the figure ("figure") or one of its plots (an index). */
  function select(selection) {
    if (!state.document?.panels || selection === state.selection) return;
    state.selection = selection;
    resetSelection();
    persist();
    renderForm();
    refreshEditorContext({ render: false });
  }

  function persist() {
    if (!state.document) return;
    try {
      localStorage.setItem(storageKey, JSON.stringify({
        document: currentDocument(), examples: state.examplesMode, savedId: state.savedId, selection: state.selection, tab: state.tab,
      }));
    } catch (_error) {
      // Storage may be disabled; the editor still works for this session.
    }
  }

  function restore() {
    try {
      const stored = JSON.parse(localStorage.getItem(storageKey) || "null");
      if (stored?.document) {
        state.tab = stored.tab || state.tab;
        return openDocument(stored.document, { examples: stored.examples, savedId: stored.savedId, selection: stored.selection });
      }
    } catch (_error) {
      // Start from a new figure below.
    }
    return false;
  }

  function newFigure() {
    state.examplesMode = state.examplesMode || !state.experiments.length;
    openDocument(model.figure({ plot: "curves", data: { experiments: currentExperimentSources() } }), { examples: state.examplesMode });
    openPicker("plot");
  }

  function newTable() {
    state.newTable = true;
    openPicker("table");
  }

  function currentExperimentSources() {
    if (state.examplesMode || !state.experiments.length) {
      const first = state.exampleExperiments[0];
      return state.examplesMode && first ? [{ path: first.path, label: first.label }] : [];
    }
    const selected = window.MLWizDashboard?.selectedPath?.() || "";
    const paths = state.experiments.map((item) => item.path);
    const path = paths.find((candidate) => selected === candidate || selected.startsWith(`${candidate}/`)) || paths[0];
    return [{ path, label: path === "." ? "experiment" : path.split("/").pop() }];
  }

  // ------------------------------------------------------------------ //
  // Context: what the selected experiments contain
  // ------------------------------------------------------------------ //

  function display(value) {
    if (Array.isArray(value)) return value.length ? value.join(", ") : "(none)";
    if (value === "" || value === null || value === undefined) return "(automatic)";
    return String(value);
  }

  /**
   * Fill untouched options from the experiments and replace values the
   * experiments do not contain. A replaced choice is restored if a later
   * selection contains it again.
   */
  function reconcile() {
    const definition = routine(model.name(state.view));
    if (!definition || !fields.contextReady()) return [];
    const options = state.view.options;
    const changes = [];
    for (const field of definition.params) {
      const preferred = state.preferred.get(field.name);
      if (preferred !== undefined && fields.valueValid(field, preferred)) {
        options[field.name] = clone(preferred);
        state.touched.add(field.name);
        state.preferred.delete(field.name);
        continue;
      }
      const current = options[field.name];
      if (!state.touched.has(field.name)) {
        const derived = fields.derivedValue(field);
        if (derived !== undefined && fields.valueValid(field, derived)) {
          options[field.name] = derived;
          continue;
        }
      }
      if (fields.valueValid(field, current)) continue;
      let replacement = fields.derivedValue(field);
      if (replacement === undefined || !fields.valueValid(field, replacement)) {
        replacement = field.type === "list"
          ? (current || []).filter((item) => fields.itemValid(field, item, fields.options(field)))
          : clone(field.default);
      }
      if (same(replacement, current)) continue;
      options[field.name] = replacement;
      if (state.touched.has(field.name)) {
        changes.push(`${field.label}: ${display(current)} → ${display(replacement)}`);
        state.preferred.set(field.name, clone(current));
        state.touched.delete(field.name);
      }
    }
    if (changes.length) notice(`Changed because the selected experiments do not contain these values:\n${changes.join("\n")}`, "info");
    persist();
    renderFields();
    renderHelp(definition);
    updateDocumentPreview();
    return changes;
  }

  async function refreshContext() {
    const active = state.view;
    if (!active) return false;
    if (active.table === "comparison") {
      state.context = emptyContext;
      state.contextView = active;
      state.contextPending = false;
      return true;
    }
    const paths = active.data.experiments.map((source) => source.path).filter(Boolean);
    const scope = active.options.scope || "final_runs", examples = state.examplesMode;
    const key = JSON.stringify([examples, scope, active.data]);
    if (key === state.contextKey && state.contextView === active) return !state.contextPending;
    const request = ++state.contextRequest;
    state.contextKey = key;
    state.contextView = active;
    state.contextPending = true;
    state.context = emptyContext;
    data.renderContextInfo();
    const current = () => state.view === active && state.contextRequest === request &&
      key === JSON.stringify([state.examplesMode, active.options.scope || "final_runs", active.data]);
    if (!paths.length && !model.stored(active.data)) {
      state.contextPending = false;
      return true;
    }
    const query = new URLSearchParams({ scope });
    paths.forEach((path) => query.append("source", path));
    if (examples) query.set("examples", "1");
    try {
      const payload = model.stored(active.data)
        ? await inputContext(clone(active.data), scope)
        : await api(`/api/analysis/context?${query}`);
      if (!current()) return false;
      if (payload.available_scopes?.length && !payload.available_scopes.includes(scope) &&
          routine(model.name(active)).params.some((field) => field.name === "scope")) {
        active.options.scope = payload.available_scopes[0];
        state.touched.add("scope");
        state.contextKey = "";
        state.contextPending = false;
        return refreshContext();
      }
      // Row filters of imported data belong to the data, so they survive a change of plot type.
      const moved = (payload.data_filters || []).filter((column) => column.name in (active.options.where || {}));
      if (moved.length) {
        active.data.where ||= {};
        for (const column of moved) {
          if (!(column.name in active.data.where)) active.data.where[column.name] = clone(active.options.where[column.name]);
          delete active.options.where[column.name];
        }
        state.contextKey = "";
        state.contextPending = false;
        return refreshContext();
      }
      state.context = payload;
    } catch (error) {
      if (!current()) return false;
      state.context = emptyContext;
      notice(error);
      state.contextPending = false;
      data.renderContextInfo();
      return false;
    }
    state.contextPending = false;
    data.renderContextInfo();
    return true;
  }

  /** What imported or measured data contains; experiments that were not measured yet are measured first. */
  async function inputContext(source, scope) {
    const examples = state.examplesMode;
    if (source.evaluation && source.experiments.length) {
      const { job } = await post("/api/analysis/jobs/start", { mode: "measure", data: source, examples });
      const done = await progress.follow(job);
      if (done.status !== "finished") throw new Error(errorsOf(done) || "Stopped before all experiments were measured.");
    }
    return post("/api/analysis/input-context", { data: source, scope, examples });
  }

  /** Read the context of the selection, adapt its options, and render ("auto" honours the checkbox). */
  function refreshEditorContext({ render = true } = {}) {
    const active = state.view;
    if (!active) {
      if (render === true) scheduleRender(0);
      return Promise.resolve();
    }
    return refreshContext().then((ready) => {
      if (!ready || state.view !== active) return;
      reconcile();
      data.renderFilters();
      if (render === true || (render === "auto" && el("cp-auto").checked)) scheduleRender(0);
    });
  }

  // ------------------------------------------------------------------ //
  // Changing the plot or table type
  // ------------------------------------------------------------------ //

  /**
   * Change the type of the selected plot (or table). Its data is kept;
   * options come from ``template`` or, without one, the options the user
   * set that the new type also has.
   */
  function switchRoutine(name, { template = null } = {}) {
    const next = routine(name);
    const view = state.view;
    if (!next || !view) return;
    if ((next.kind === "table") !== Boolean(state.document.table)) return;
    clearTimeout(state.renderTimer);
    state.renderToken += 1;
    const previous = routine(model.name(view));
    const options = {};
    const touched = new Set();
    const kept = [];
    if (template) {
      for (const [key, value] of Object.entries(template.options || {})) {
        if (next.params.some((field) => field.name === key)) { options[key] = clone(value); touched.add(key); }
      }
    } else if (previous) {
      for (const field of next.params) {
        const old = previous.params.find((item) => item.name === field.name);
        const selection = ["scope", "outer_folds", "configs", "where"].includes(field.name);
        if (!old || old.type !== field.type || (!selection && !state.touched.has(field.name))) continue;
        const value = view.options[field.name];
        if (field.choices && (Array.isArray(value) ? value : [value]).some((item) => !field.choices.includes(item))) continue;
        options[field.name] = clone(value);
        touched.add(field.name);
        if (!selection) kept.push(field.label);
      }
    }
    const nextData = clone(state.examplesMode && template?.data ? template.data : view.data);
    if (state.document.table) {
      state.document = model.hydrate({ table: name, data: nextData, options, name: view.name, description: view.description }, state.registry);
    } else {
      const panel = model.hydrate(model.figure({ plot: name, data: nextData, options }), state.registry).panels[0];
      if (view.show) panel.show = clone(view.show);
      if (view.visible === false) panel.visible = false;
      state.document.panels[state.selection] = panel;
    }
    state.touched = touched;
    state.preferred = new Map();
    state.contextKey = "";
    notice(kept.length ? `Kept from the previous plot: ${kept.join(", ")}.` : "", "info");
    renderForm();
    refreshEditorContext();
  }

  /** A template chosen in the picker. */
  function applyTemplate(item) {
    const creatingTable = state.newTable;
    closePicker();
    const name = templateName(item.document);
    const template = item.document.table ? item.document : item.document.panels?.[0];
    if (creatingTable) {
      const table = clone(item.document);
      state.examplesMode = state.examplesMode || !state.experiments.length;
      if (!state.examplesMode || (!table.data?.experiments?.length && !model.stored(table.data))) {
        table.data = { experiments: currentExperimentSources() };
      }
      openDocument(table, { examples: state.examplesMode });
    } else {
      switchRoutine(name, { template: item.bare ? null : template });
    }
    showSection("editor");
  }

  /** Point every plot (or the table) of ``document`` at the experiment selected in the sidebar. */
  function useOnCurrent(document) {
    if (!state.experiments.length) {
      notice("No experiment was found under the dashboard's results folder.");
      return;
    }
    const next = clone(document);
    const experiments = currentExperimentSources();
    for (const item of next.panels || [next]) if (!model.stored(item.data)) item.data = { experiments: clone(experiments) };
    openDocument(next, { examples: false });
    showSection("editor");
    notice("Now using your experiment. Metrics it does not log were replaced; check each plot before saving.", "info");
  }

  // ------------------------------------------------------------------ //
  // Sections
  // ------------------------------------------------------------------ //

  function showSection(section) {
    state.section = section;
    try { localStorage.setItem(storageKey + "-section", section); } catch (_error) {}
    for (const name of ["examples", "editor", "saved"]) {
      el(`cp-${name}`).hidden = name !== section;
      el(`cp-section-${name}`).classList.toggle("active", name === section);
      el(`cp-section-${name}`).setAttribute("aria-selected", String(name === section));
    }
    if (section === "examples") renderGallery();
    if (section === "saved") {
      loadSaved();
      jobs.reconnect();
    }
    if (section === "editor" && !state.document && !restore()) newFigure();
  }

  // ------------------------------------------------------------------ //
  // Example cards (gallery and picker)
  // ------------------------------------------------------------------ //

  function kindLabel(document) {
    if (document.table) return `Table · ${routine(document.table)?.title || document.table}`;
    if (document.panels.length > 1) return `Figure · ${document.panels.length} plots`;
    return `Plot · ${routine(document.panels[0].plot)?.title || document.panels[0].plot}`;
  }

  /** Examples plus, for the picker, one entry for every type without an example. */
  function pickerItems(kind) {
    const items = state.examples.filter((item) => templateName(item.document) && routine(templateName(item.document))?.kind === kind)
      .map((item) => ({ ...item, definition: routine(templateName(item.document)) }));
    const covered = new Set(items.map((item) => item.definition.name));
    for (const definition of state.registry.routines) {
      if (definition.kind !== kind || covered.has(definition.name)) continue;
      items.push({
        id: `${definition.name}:bare`, kind, title: definition.title, name: definition.title,
        description: definition.description, category: definition.category, bare: true, definition,
        document: kind === "table" ? { table: definition.name } : model.figure({ plot: definition.name }),
      });
    }
    return items;
  }

  function grouped(items) {
    const groups = new Map();
    for (const item of items) {
      const category = item.category || item.definition?.category || "Other";
      if (!groups.has(category)) groups.set(category, []);
      groups.get(category).push(item);
    }
    const order = ["Figures", ...(state.registry.categories || [])];
    return [...groups.entries()].sort(([a], [b]) => (order.indexOf(a) + 1 || 99) - (order.indexOf(b) + 1 || 99));
  }

  function card(item, { onClick, unmet = [], current = false }) {
    const node = make("button", "cp-card");
    node.type = "button";
    if (unmet.length) node.classList.add("cp-card-unmet");
    if (current) node.classList.add("cp-card-current");
    const thumb = make("div", "cp-thumb");
    const body = make("div", "cp-card-body");
    body.append(make("span", `cp-badge cp-badge-${item.kind}`, kindLabel(item.document)));
    body.append(make("strong", "", item.name || item.title));
    body.append(make("p", "", item.description || item.definition?.help?.summary || ""));
    if (unmet.length) body.append(make("p", "cp-card-needs", `Needs ${unmet.join(" ")}`));
    node.append(thumb, body);
    node.addEventListener("click", () => onClick(item));
    if (item.bare) {
      thumb.textContent = "No example yet";
      thumb.classList.add("cp-thumb-error");
    } else {
      queueThumbnail(item, thumb);
    }
    return node;
  }

  function queueThumbnail(item, target) {
    const cached = state.thumbnails.get(item.id);
    if (cached) return showResult(cached, target, { thumbnail: true });
    target.innerHTML = '<span class="cp-spinner"></span>';
    state.thumbnailQueue.push([item, target]);
    pumpThumbnails();
  }

  function pumpThumbnails() {
    while (state.thumbnailsRunning < 2 && state.thumbnailQueue.length) {
      const [item, target] = state.thumbnailQueue.shift();
      state.thumbnailsRunning += 1;
      (async () => {
        try {
          let result = state.thumbnails.get(item.id);
          if (!result) {
            result = await api(`/api/analysis/thumbnail?id=${encodeURIComponent(item.id)}`);
            state.thumbnails.set(item.id, result);
          }
          if (target.isConnected) showResult(result, target, { thumbnail: true });
        } catch (error) {
          target.textContent = errorText(error);
          target.classList.add("cp-thumb-error");
        } finally {
          state.thumbnailsRunning -= 1;
          pumpThumbnails();
        }
      })();
    }
  }

  function renderGallery() {
    const gallery = el("cp-gallery");
    if (gallery.dataset.ready === "1") return;
    gallery.replaceChildren();
    for (const [category, items] of grouped(state.examples)) {
      gallery.append(make("h3", "cp-category", category));
      const grid = make("div", "cp-gallery");
      for (const item of items) grid.append(card(item, { onClick: openExample }));
      gallery.append(grid);
    }
    gallery.dataset.ready = "1";
  }

  async function openExample(example) {
    state.pendingExample = example;
    el("cp-example-kind").textContent = kindLabel(example.document);
    el("cp-example-title").textContent = example.name || example.title;
    el("cp-example-description").textContent = example.description;
    const preview = el("cp-example-preview");
    preview.innerHTML = '<span class="cp-spinner"></span>';
    el("cp-example-dialog").showModal();
    try {
      showResult(await post("/api/analysis/render", { document: example.document, examples: true, format: "svg" }), preview);
    } catch (error) {
      preview.textContent = errorText(error);
    }
  }

  function openPicker(kind = state.document?.table ? "table" : "plot") {
    state.pickerKind = kind;
    el("cp-picker-title").textContent = kind === "table" ? "Choose a table" : "Choose a plot";
    el("cp-picker-search").value = "";
    renderPicker();
    el("cp-picker").showModal();
    el("cp-picker-search").focus();
  }

  function closePicker() {
    if (el("cp-picker").open) el("cp-picker").close();
  }

  function renderPicker() {
    const body = el("cp-picker-body");
    body.replaceChildren();
    const query = el("cp-picker-search").value.trim().toLowerCase();
    const matches = (item) => !query || [item.name, item.title, item.description, item.category, item.definition?.help?.summary]
      .filter(Boolean).join(" ").toLowerCase().includes(query);
    const requirements = state.examplesMode ? {} : state.context?.requirements || {};
    const sources = state.view?.data.experiments || [];
    el("cp-picker-note").textContent = state.examplesMode || !sources.length
      ? "Previews use synthetic experiments."
      : `Faded entries need something ${sources.map((s) => s.label || s.path).join(", ")} does not log.`;
    const currentName = state.newTable ? null : model.name(state.view);
    for (const [category, group] of grouped(pickerItems(state.pickerKind).filter(matches))) {
      body.append(make("h3", "cp-category", category));
      const grid = make("div", "cp-gallery");
      for (const item of group) {
        grid.append(card(item, { onClick: applyTemplate, unmet: requirements[item.definition.name] || [], current: item.definition.name === currentName }));
      }
      body.append(grid);
    }
    if (!body.children.length) body.append(make("p", "cp-empty", "Nothing matches the search."));
  }

  // ------------------------------------------------------------------ //
  // Inspector
  // ------------------------------------------------------------------ //

  const TABS = {
    figure: [["figure", "Figure"]],
    plot: [["data", "Data"], ["plot", "Plot"], ["appearance", "Appearance"]],
    table: [["data", "Data"], ["plot", "Table"]],
  };

  function renderTabs(kind) {
    const tabs = TABS[kind];
    if (!tabs.some(([key]) => key === state.tab)) state.tab = tabs[0][0];
    const bar = el("cp-tabs");
    bar.replaceChildren();
    bar.hidden = tabs.length === 1;
    for (const [key, label] of tabs) {
      const button = make("button", key === state.tab ? "active" : "", label);
      button.type = "button";
      button.setAttribute("role", "tab");
      button.setAttribute("aria-selected", String(key === state.tab));
      button.addEventListener("click", () => { state.tab = key; persist(); renderTabs(kind); });
      bar.append(button);
    }
    for (const key of ["data", "plot", "appearance", "figure"]) el(`cp-tab-${key}`).hidden = key !== state.tab;
  }

  function renderForm() {
    const document = state.document;
    const view = state.view;
    outline.render();
    el("cp-example-banner").hidden = !state.examplesMode;
    renderDownloads(document.table ? "table" : "plot");
    updateDocumentPreview();
    if (!view) {
      el("cp-inspector-kind").textContent = "Figure";
      el("cp-inspector-title").textContent = document.name || "Untitled figure";
      renderTabs("figure");
      outline.renderFigure();
      appearance.renderFigure();
      return;
    }
    appearance.restoreHome();
    const definition = routine(model.name(view));
    const kind = definition.kind;
    el("cp-inspector-kind").textContent = kind === "table" ? "Table" : `Plot ${state.selection + 1} of ${document.panels.length}`;
    el("cp-inspector-title").textContent = definition.title;
    renderTabs(kind);
    el("cp-routine-title").textContent = definition.title;
    el("cp-routine-meta").textContent = definition.tier === "special" ? `${definition.category} · from ${definition.origin}` : definition.category;
    el("cp-routine-description").textContent = definition.description;
    el("cp-choose").textContent = kind === "table" ? "Change table…" : "Change plot…";
    renderHelp(definition);
    data.render();
    tableBuilder.render();
    tableEditor.render();
    renderFields();
  }

  /** Re-render the option controls of the selection. */
  function renderFields() {
    const view = state.view;
    if (!view) return;
    const definition = routine(model.name(view));
    if (definition.name === "comparison") {
      for (const id of ["cp-fields-data", "cp-fields-plot"]) el(id).replaceChildren();
      return;
    }
    fields.sections(el("cp-fields-data"), definition, ["runs"]);
    const table = definition.kind === "table";
    fields.sections(el("cp-fields-plot"), definition, table ? ["data", "axes", "appearance"] : ["data"]);
    el("cp-fields-plot").prepend(naming(view, table ? [["name", "Name"], ["description", "Description"]] : [["description", "Description (not drawn)"]], table ? "Table" : "Plot"));
    if (!table) appearance.render();
  }

  /** Name and description boxes; neither is drawn. */
  function naming(view, keys, what) {
    const group = make("fieldset", "cp-group");
    group.append(make("legend", "", keys.length > 1 ? "Name" : "Notes"));
    for (const [key, label] of keys) {
      const control = document.createElement(key === "name" ? "input" : "textarea");
      control.setAttribute("aria-label", `${what} ${key}`);
      control.value = view[key] || "";
      control.addEventListener("change", () => { view[key] = control.value; changed("draw"); });
      const wrapper = make("label", "cp-field cp-wide");
      wrapper.append(make("span", "", label), control);
      group.append(wrapper);
    }
    return group;
  }

  function renderHelp(definition) {
    const help = definition.help || {};
    const body = el("cp-help-body");
    body.replaceChildren();
    if (help.summary) body.append(make("p", "", help.summary));
    for (const [title, items, tag] of [["What it needs", help.requires, "ul"], ["Steps", help.how_to, "ol"], ["Pitfalls", help.pitfalls, "ul"]]) {
      if (!items?.length) continue;
      body.append(make("h4", "", title));
      const list = make(tag);
      for (const item of items) list.append(make("li", "", item));
      body.append(list);
    }
    el("cp-help").hidden = !body.children.length;
    const unmet = state.examplesMode ? [] : state.context?.requirements?.[definition.name] || [];
    el("cp-unmet").replaceChildren(...unmet.map((reason) => make("li", "", reason)));
  }

  function resetOptions(names) {
    const definition = routine(model.name(state.view));
    for (const name of names) {
      const field = definition.params.find((item) => item.name === name);
      if (!field) continue;
      state.view.options[name] = clone(field.default);
      state.touched.delete(name);
      state.preferred.delete(name);
    }
  }

  /** Set an option of the selection; axis settings tied to a replaced metric restart from their defaults. */
  function setParam(field, value) {
    const view = state.view;
    if (!same(view.options[field.name], value)) {
      const valueMetric = ["quantities", "quantity", "y_quantity"].includes(field.name);
      const axis = field.name === "x_quantity" ? (view.options.horizontal ? "y" : "x")
        : valueMetric ? (view.options.horizontal ? "x" : "y") : null;
      if (axis) {
        resetOptions([`${axis}min`, `${axis}max`, `${axis}label`, `${axis}ticks`, "reference_lines", "point_labels"]);
        for (const [key, style] of Object.entries(view.objects || {})) {
          if (!key.endsWith(`/${axis}label`)) continue;
          delete style.text;
          if (!Object.keys(style).length) delete view.objects[key];
        }
      }
    }
    view.options[field.name] = value;
    state.touched.add(field.name);
    state.preferred.delete(field.name);
    changed(field.stage, { context: field.name === "scope" });
  }

  function renderDownloads(kind) {
    const formats = kind === "table"
      ? [["png", "PNG"], ["svg", "SVG"], ["pdf", "PDF"], ["latex", "LaTeX"], ["markdown", "Markdown"], ["html", "HTML"],
        ["table-csv", "Table (CSV)"], ["csv", "Data (CSV)"], ["json", "Document (JSON)"], ["script", "Python script"]]
      : [["pdf", "PDF"], ["png", "PNG"], ["svg", "SVG"], ["csv", "Data (CSV)"], ["json", "Document (JSON)"], ["script", "Python script"]];
    el("cp-downloads").replaceChildren(...formats.map(([format, label]) => {
      const button = make("button", "", label);
      button.type = "button";
      button.addEventListener("click", () => download(format));
      return button;
    }));
  }

  function updateDocumentPreview() {
    el("cp-document-json").textContent = JSON.stringify(currentDocument(), null, 2);
  }

  function changed(stage, { context = false } = {}) {
    state.renderToken += 1;
    el("cp-preview").classList.remove("cp-busy");
    persist();
    updateDocumentPreview();
    outline.render();
    if (state.selection === "figure") el("cp-inspector-title").textContent = state.document.name || "Untitled figure";
    if (!state.document.table) appearance.renderOverrides();
    if (context) return refreshEditorContext({ render: "auto" });
    if (el("cp-auto").checked) scheduleRender(stage === "draw" ? 250 : 600);
  }

  // ------------------------------------------------------------------ //
  // Rendering and downloads
  // ------------------------------------------------------------------ //

  function scheduleRender(delay, force = false, refresh = false) {
    clearTimeout(state.renderTimer);
    state.renderTimer = setTimeout(() => renderPreview(force, refresh), delay);
  }

  function dataState(info) {
    if (!info?.stored) return "";
    if (info.computed) return " · read from the experiments";
    return ` · using data read on ${new Date(info.stored * 1000).toLocaleString()}`;
  }

  /** The out-of-date banner: which plots read results that have changed since. */
  function showStale() {
    const stale = state.outdated;
    el("cp-stale").hidden = !stale.length;
    if (!stale.length) return;
    const panels = state.document?.panels;
    const which = !panels || panels.length === 1 ? "this data"
      : `the data of plot${stale.length === 1 ? "" : "s"} ${stale.map((index) => index + 1).join(", ")}`;
    el("cp-stale-text").textContent = `Results changed since ${which} was read.`;
  }

  /** Open the series or object style dialog for a clicked part of the preview. */
  function editSeries(object, isCurrent) {
    const panel = state.document?.panels?.[object.panel];
    const supported = panel && routine(panel.plot)?.params.some((field) => field.name === "series_styles");
    if (!object.series || !supported) return false;
    const interaction = window.MLWizAnalysisInteraction;
    interaction.editDialog(interaction.seriesObject(object, panel.options.series_styles), {
      isCurrent,
      apply: (target, patch, reset) => openDocument(interaction.patchSeries(currentDocument(), target, patch, reset),
        { examples: state.examplesMode, savedId: state.savedId, selection: object.panel }),
    });
    return true;
  }

  function showResult(result, target, { thumbnail = false, snapshot = null } = {}) {
    if (result.kind === "table" && snapshot) {
      tableEditor.receive(result, snapshot);
      tableBuilder.receive(result, snapshot);
    }
    target.replaceChildren();
    if (thumbnail && result.preview) {
      const image = document.createElement("img");
      image.alt = "Table preview";
      image.src = result.preview;
      target.append(image);
      return;
    }
    if (result.kind !== "plot") {
      const wrapper = make("div", thumbnail ? "cp-table cp-table-thumb" : "cp-table");
      wrapper.innerHTML = result.html;
      target.append(wrapper);
      return;
    }
    const interaction = window.MLWizAnalysisInteraction;
    const isCurrent = () => same(currentDocument(), snapshot);
    if (snapshot && interaction?.mount({
      target, result, isCurrent, notice,
      edit: (object) => editSeries(object, isCurrent),
      apply: (object, patch, reset) => openDocument(interaction.patchDocument(currentDocument(), object, patch, reset),
        { examples: state.examplesMode, savedId: state.savedId, selection: object.panel ?? "figure" }),
    })) return;
    const image = document.createElement("img");
    image.alt = "Figure preview";
    image.src = result.format === "png" ? result.image : `data:image/svg+xml;charset=utf-8,${encodeURIComponent(result.image)}`;
    target.append(image);
  }

  async function renderPreview(force = false, refresh = false) {
    if (!state.document) return;
    const token = ++state.renderToken;
    const document = currentDocument();
    const status = el("cp-status");
    const items = document.panels || [document];
    if (document.table !== "comparison" && items.some((item) => !item.data?.experiments?.length && !model.stored(item.data))) {
      status.textContent = items.length > 1 ? "Every plot needs an experiment before rendering." : "Add an experiment to render.";
      return;
    }
    status.textContent = "";
    el("cp-preview").classList.add("cp-busy");
    try {
      const started = await post("/api/analysis/jobs/start", {
        mode: "editor", document, examples: state.examplesMode, reuse: !force, refresh,
      });
      if (token !== state.renderToken) return;
      const previous = state.renderJob;
      state.renderJob = started.job.id;
      if (previous && previous !== state.renderJob) progress.cancel(previous);
      const job = await progress.follow(started.job);
      if (state.renderJob === job.id) state.renderJob = null;
      if (token !== state.renderToken) return;
      if (job.status === "cancelled") {
        status.textContent = "Stopped.";
        return;
      }
      if (!job.result) throw new Error(errorsOf(job));
      const result = job.result;
      state.objects = result.objects || [];
      state.outdated = result.panels
        ? result.panels.map((info, index) => info.outdated ? index : -1).filter((index) => index >= 0)
        : result.data_info?.outdated ? [0] : [];
      showStale();
      showResult(result, el("cp-preview"), { snapshot: document });
      el("cp-warnings").replaceChildren(...result.warnings.map((message) => make("li", "", message)));
      status.textContent = `${result.rows.toLocaleString()} data rows${dataState(result.data_info)}`;
      outline.render();
      if (state.view && !state.document.table) appearance.renderOverrides();
      if (el("cp-notice").classList.contains("error")) notice("");
    } catch (error) {
      if (token !== state.renderToken) return;
      status.textContent = "Could not render; see the message above.";
      el("cp-warnings").replaceChildren();
      notice(error);
    } finally {
      if (token === state.renderToken) el("cp-preview").classList.remove("cp-busy");
    }
  }

  function reloadOutdated() {
    scheduleRender(0, true, state.document.table ? true : [...state.outdated]);
  }

  async function download(format) {
    try {
      const response = await fetch("/api/analysis/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ document: currentDocument(), examples: state.examplesMode,
          format: format === "table-csv" ? "csv" : format, ...(format === "table-csv" ? { data: false } : {}) }),
      });
      if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        throw requestError({ error: payload.error || `Download failed (${response.status})`, details: payload.details }, response.status);
      }
      const blob = await response.blob();
      const disposition = response.headers.get("Content-Disposition") || "";
      const name = /filename="([^"]+)"/.exec(disposition)?.[1] || `figure.${format}`;
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = name;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    } catch (error) {
      notice(error);
    }
  }

  // ------------------------------------------------------------------ //
  // Saved items
  // ------------------------------------------------------------------ //

  async function loadSaved() {
    try {
      state.saved = (await api("/api/analysis/items")).items;
      el("cp-saved-count").textContent = String(state.saved.length);
      renderSaved();
    } catch (error) {
      notice(error);
    }
  }

  function savedSearchText(document) {
    return [
      document.name, document.description, document.table, kindLabel(document),
      ...(document.panels || [document]).flatMap((item) => {
        const options = item.options || {};
        return [item.plot, item.data?.artifact, item.data?.evaluation, options.x_quantity, options.y_quantity, options.quantity, ...(options.quantities || [])];
      }),
      ...model.sources(document),
    ].filter(Boolean).join(" ").toLocaleLowerCase();
  }

  function renderSaved() {
    jobs.updateButtons();
    const list = el("cp-saved-list");
    const query = el("cp-saved-search").value.trim().toLocaleLowerCase();
    const terms = query.split(/\s+/).filter(Boolean);
    const matches = state.saved.filter((record) => {
      const text = `${record.id.toLocaleLowerCase()} ${savedSearchText(record.document)}`;
      return terms.every((term) => text.includes(term));
    });
    el("cp-saved-results").textContent = query
      ? `${matches.length} of ${state.saved.length} match`
      : `${state.saved.length} saved`;
    list.replaceChildren();
    if (!state.saved.length) {
      list.append(make("p", "cp-empty", "Nothing saved yet. Build a figure or table in the editor and press Save."));
      return;
    }
    for (const [kind, title] of [["plot", "Figures"], ["table", "Tables"]]) {
      const total = state.saved.filter((record) => model.kind(record.document) === kind).length;
      if (!total) continue;
      const records = matches.filter((record) => model.kind(record.document) === kind);
      const group = make("details", "cp-saved-group");
      group.open = query ? records.length > 0 : state.savedGroups[kind];
      group.addEventListener("toggle", () => {
        if (!query && Array.from(list.children).includes(group)) state.savedGroups[kind] = group.open;
      });
      group.append(make("summary", "", `${title} (${query ? `${records.length} of ` : ""}${total})`));
      const rows = make("div", "cp-saved-group-items");
      for (const record of records) rows.append(savedRow(record));
      if (!records.length) rows.append(make("p", "cp-empty", `No matching ${title.toLowerCase()}.`));
      group.append(rows);
      list.append(group);
    }
    if (!matches.length) list.append(make("p", "cp-empty", "Nothing saved matches the search."));
  }

  function savedRow(record) {
    const row = make("div", "cp-saved-row");
    const preview = make("div", "cp-saved-preview");
    const title = record.document.name || record.id;
    if (record.preview) {
      const image = document.createElement("img");
      image.src = record.preview.image;
      image.alt = `Preview of ${title}`;
      image.loading = "lazy";
      preview.title = `Rendered ${new Date(record.preview.rendered * 1000).toLocaleString()}`;
      preview.append(image);
    } else {
      preview.append(make("span", "", "No preview yet"));
    }
    preview.classList.toggle("cp-updating", state.bulkRender?.current?.id === record.id);
    const info = document.createElement("div");
    info.append(make("strong", "", title),
      make("small", "", `${kindLabel(record.document)} · ${model.sources(record.document).join(", ")} · saved ${new Date(record.updated * 1000).toLocaleString()}`));
    const action = (text, handler, className = "") => {
      const button = make("button", className, text);
      button.type = "button";
      button.addEventListener("click", handler);
      return button;
    };
    row.append(preview, info,
      action("Open", () => { openDocument(record.document, { savedId: record.id }); showSection("editor"); }),
      action("Duplicate", () => { openDocument({ ...record.document, name: `${title} (copy)` }); showSection("editor"); }),
      action("Delete", async () => {
        if (!confirm(`Delete '${title}'?`)) return;
        await post("/api/analysis/items/delete", { id: record.id });
        if (state.savedId === record.id) state.savedId = null;
        loadSaved();
      }, "cp-danger"));
    return row;
  }

  async function save(asNew) {
    if (state.examplesMode) {
      notice("Examples use synthetic experiments. Press 'Use my experiment' before saving.", "info");
      return;
    }
    try {
      const record = await post("/api/analysis/items", { document: currentDocument(), id: asNew ? null : state.savedId });
      state.savedId = record.id;
      persist();
      el("cp-status").textContent = `Saved as ${record.id}`;
      loadSaved();
    } catch (error) {
      notice(error);
    }
  }

  // ------------------------------------------------------------------ //
  // Modules and startup
  // ------------------------------------------------------------------ //

  const editor = {
    state, el, make, clone, same, api, post, notice, routine, currentDocument, openDocument, select, changed,
    setParam, renderForm, renderFields, openPicker, experimentList, currentExperimentSources,
  };
  const fields = window.MLWizAnalysisFields.create(editor);
  editor.fields = fields;
  const data = window.MLWizAnalysisData.create(editor);
  const outline = window.MLWizAnalysisOutline.create(editor);
  const appearance = window.MLWizAnalysisAppearance.create(editor);
  const tableBuilder = window.MLWizAnalysisTableBuilder?.create({ state, el, make, currentDocument, openDocument, changed, inputContext, api, notice }) || { render() {}, receive() {} };
  const tableEditor = window.MLWizAnalysisTables?.create({ state, el, make, currentDocument, changed }) || { render() {}, receive() {} };
  const { errorsOf } = window.MLWizAnalysisJobs;
  const progress = window.MLWizAnalysisJobs.follower({ box: el("cp-progress"), api, post, notice });
  const jobs = window.MLWizAnalysisJobs.create({ state, el, post, api, make, notice, errorText, renderSaved, loadSaved });

  function bind() {
    for (const name of ["examples", "editor", "saved"]) el(`cp-section-${name}`).addEventListener("click", () => showSection(name));
    el("cp-new-figure").addEventListener("click", newFigure);
    el("cp-new-table").addEventListener("click", newTable);
    el("cp-choose").addEventListener("click", () => openPicker());
    el("cp-picker").addEventListener("close", () => { state.newTable = false; });
    el("cp-picker-search").addEventListener("input", renderPicker);
    el("cp-saved-search").addEventListener("input", renderSaved);
    el("cp-add-source").addEventListener("click", data.addSource);
    el("cp-render").addEventListener("click", () => scheduleRender(0, true));
    el("cp-refresh-data").addEventListener("click", () => scheduleRender(0, true, state.document.table ? true : [state.selection]));
    el("cp-reload").addEventListener("click", reloadOutdated);
    el("cp-update-previews").addEventListener("click", jobs.updatePreviews);
    el("cp-save").addEventListener("click", () => save(false));
    el("cp-save-new").addEventListener("click", () => save(true));
    el("cp-copy-document").addEventListener("click", () => navigator.clipboard?.writeText(JSON.stringify(currentDocument(), null, 2)));
    el("cp-use-current").addEventListener("click", () => useOnCurrent(currentDocument()));
    el("cp-example-open").addEventListener("click", () => {
      el("cp-example-dialog").close();
      openDocument(state.pendingExample.document, { examples: true });
      showSection("editor");
    });
    el("cp-example-current").addEventListener("click", () => {
      el("cp-example-dialog").close();
      useOnCurrent(state.pendingExample.document);
    });
    el("cp-form").addEventListener("submit", (event) => event.preventDefault());
    outline.bind();
  }

  async function initialize() {
    if (state.initialized) {
      if (state.section === "saved") return jobs.reconnect();
      return;
    }
    state.initialized = true;
    bind();
    try {
      const [registry, experiments, examples, exampleExperiments, saved] = await Promise.all([
        api("/api/analysis/registry"),
        api("/api/analysis/experiments"),
        api("/api/analysis/examples"),
        api("/api/analysis/experiments?examples=1"),
        api("/api/analysis/items"),
      ]);
      state.registry = registry;
      state.experiments = experiments.experiments;
      state.examples = examples.examples;
      const labels = new Map(state.examples.flatMap((example) => model.sources(example.document).length
        ? (example.document.panels || [example.document]).flatMap((item) => item.data?.experiments || []) : [])
        .map((source) => [source.path, source.label]));
      state.exampleExperiments = exampleExperiments.experiments.map((item) => ({ ...item, label: labels.get(item.path) || item.label }));
      state.saved = saved.items;
      el("cp-saved-count").textContent = String(state.saved.length);
      el("cp-workspace").textContent = `Saved in ${registry.workspace}`;
      if (!registry.plotting_available) notice("matplotlib is not installed on the server. Install it with pip install 'mlwiz[plots]'.");
      try {
        const section = localStorage.getItem(storageKey + "-section");
        if (["examples", "editor", "saved"].includes(section)) state.section = section;
      } catch (_error) {}
      showSection(state.section);
    } catch (error) {
      state.initialized = false;
      notice(error);
    }
  }

  window.MLWizCustomPlots = { activate: initialize, state };
})();
