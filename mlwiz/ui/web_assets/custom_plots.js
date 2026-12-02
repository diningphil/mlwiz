(() => {
  "use strict";

  const storageKey = "mlwiz-custom-plot-editor-v2";
  const groupBase = ["source", "config", "run", "outer_fold", "quantity"];
  const namespaceLabels = {
    history: "Histories (read at one epoch)",
    result: "Stored results",
    derived: "Derived",
    assessment: "Risk assessment (mean over outer folds)",
    hp: "Hyperparameters",
  };
  const emptyContext = { quantities: [], quantity_info: [], hyperparameters: [], defaults: {}, requirements: {}, groupings: groupBase };
  const state = {
    initialized: false,
    registry: null,
    experiments: [],
    exampleExperiments: [],
    examples: [],
    saved: [],
    section: "examples",
    spec: null,
    figure: null,
    viewIndex: 0,
    touched: new Set(),
    preferred: new Map(),
    savedId: null,
    examplesMode: false,
    context: emptyContext,
    contextKey: "",
    renderTimer: null,
    renderToken: 0,
    pendingExample: null,
    pickerTier: "standard",
    thumbnails: new Map(),
    thumbnailQueue: [],
    thumbnailsRunning: 0,
    bulkRender: null,
  };

  const el = (id) => document.getElementById(id);

  async function api(path, options = {}) {
    const response = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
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
    box.style.whiteSpace = "pre-wrap";
  }

  function make(tag, className = "", text = "") {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function routine(name) {
    return state.registry?.routines.find((item) => item.name === name) || null;
  }

  function clone(value) {
    return value === undefined ? undefined : JSON.parse(JSON.stringify(value));
  }

  const same = (left, right) => JSON.stringify(left) === JSON.stringify(right);

  function defaultsFor(definition) {
    const params = {};
    for (const field of definition.params) params[field.name] = clone(field.default);
    return params;
  }

  function compactParams(definition, params) {
    const output = {};
    for (const field of definition.params) {
      const value = params[field.name];
      if (!same(value, field.default)) output[field.name] = value;
    }
    return output;
  }

  function currentViewSpec() {
    const definition = routine(state.spec.routine);
    return {
      version: 1,
      kind: definition?.kind || "plot",
      routine: state.spec.routine,
      name: state.spec.name || "",
      notes: state.spec.notes || "",
      sources: state.spec.sources.filter((source) => source.path),
      params: definition ? compactParams(definition, state.spec.params) : {},
      style: Object.fromEntries(Object.entries(state.spec.style).filter(([key, value]) => !same(value, state.figure?.style?.[key] ?? state.registry.style_defaults?.[key]))),
      ...(state.spec.input ? { input: clone(state.spec.input) } : {}),
    };
  }

  function currentSpec() {
    const view = currentViewSpec();
    if (!state.figure) return view;
    state.figure.views[state.viewIndex] = window.MLWizAnalysisDocuments.fromSpec(view);
    return clone(state.figure);
  }

  function normalizeSources(sources) {
    return (sources || []).map((source) => (typeof source === "string" ? { path: source, label: "" } : { path: source.path, label: source.label || "" }));
  }

  /** Open a spec as it is: every parameter it sets counts as chosen by the user. */
  function loadSpec(spec, { examples = false, savedId = null, touched = null, viewIndex = 0 } = {}) {
    state.figure = spec.views ? clone(spec) : null;
    state.viewIndex = viewIndex;
    if (state.figure) spec = window.MLWizAnalysisDocuments.toSpec(state.figure.views[viewIndex], state.figure);
    else if (spec.plot || spec.table) spec = window.MLWizAnalysisDocuments.toSpec(spec);
    const definition = routine(spec.routine);
    if (!definition) {
      notice(`Routine '${spec.routine}' is not registered in this dashboard (missing plugin?).`);
      return;
    }
    clearTimeout(state.renderTimer);
    state.renderToken += 1;
    el("cp-preview").replaceChildren();
    state.examplesMode = examples;
    state.savedId = savedId;
    state.spec = {
      routine: spec.routine,
      name: spec.name || "",
      notes: spec.notes || "",
      sources: normalizeSources(spec.sources),
      input: clone(spec.input),
      params: { ...defaultsFor(definition), ...clone(spec.params || {}) },
      style: { ...state.registry.style_defaults, ...(spec.style || {}) },
    };
    state.touched = new Set(touched || Object.keys(spec.params || {}));
    state.preferred = new Map();
    persist();
    renderForm();
    refreshContext().then(() => {
      reconcile();
      scheduleRender(0);
    });
  }

  function persist() {
    if (!state.spec) return;
    try {
      localStorage.setItem(storageKey, JSON.stringify({ spec: currentSpec(), examples: state.examplesMode, savedId: state.savedId, touched: [...state.touched] }));
    } catch (_error) {
      // Storage may be disabled; the editor still works for this session.
    }
  }

  function restore() {
    try {
      const stored = JSON.parse(localStorage.getItem(storageKey) || "null");
      if (stored?.spec && (stored.spec.views || stored.spec.plot || stored.spec.table || routine(stored.spec.routine))) {
        loadSpec(stored.spec, { examples: stored.examples, savedId: stored.savedId, touched: stored.touched });
        return true;
      }
    } catch (_error) {
      // Fall back to a fresh spec below.
    }
    return false;
  }

  function freshSpec() {
    state.figure = null;
    const sources = currentExperimentSources();
    const first = state.registry.routines.find((item) => item.name === "trajectory") || state.registry.routines.find((item) => item.kind !== "evaluator");
    state.examplesMode = false;
    state.spec = { routine: first.name, name: "", sources, params: defaultsFor(first), style: { ...state.registry.style_defaults } };
    state.touched = new Set();
    state.preferred = new Map();
    renderForm();
    refreshContext().then(() => {
      reconcile();
      scheduleRender(0);
    });
    openPicker();
  }

  function experimentList() {
    return state.examplesMode ? state.exampleExperiments : state.experiments;
  }

  // ------------------------------------------------------------------ //
  // Context: what the selected experiments contain
  // ------------------------------------------------------------------ //

  function contextReady() {
    return Boolean(state.context?.defaults && Object.keys(state.context.defaults).length);
  }

  function hyperparameterNames(filter = () => true) {
    return (state.context.hyperparameters || []).filter(filter).map((item) => item.name);
  }

  function options(field) {
    const ctx = state.context || emptyContext;
    switch (field.derive) {
      case "quantities": return ctx.quantities || [];
      case "histories": return ctx.histories || [];
      case "results": return ctx.results || [];
      case "hyperparameters": return hyperparameterNames();
      case "numeric_hyperparameters": return ctx.numeric_hyperparameters || [];
      case "varying_hyperparameters": return ctx.varying_hyperparameters || [];
      case "groupings": return ctx.groupings || groupBase;
      case "splits": return ctx.splits || [];
      case "result_metrics": return ctx.result_metrics || [];
      case "config_metrics": return ctx.config_metrics || [];
      case "outer_folds": return ctx.outer_folds || [];
      case "configs": return ctx.configs || [];
      default: return field.type === "list" && field.choices ? field.choices : null;
    }
  }

  const isPattern = (value) => typeof value === "string" && /[*?[]/.test(value);

  function itemValid(field, item, available) {
    if (field.widget === "objectives") {
      const [direction, ...rest] = String(item).split(":");
      return ["max", "min"].includes(direction) && available.includes(rest.join(":"));
    }
    if (field.widget === "group_by" || field.widget === "group_by_single") {
      return item === "none" || groupBase.includes(item) || available.includes(item);
    }
    if (field.derive === "quantities" || field.derive === "histories") {
      return available.includes(item) || (isPattern(item) && available.some((candidate) => globMatch(item, candidate)));
    }
    return available.some((candidate) => String(candidate) === String(item));
  }

  function globMatch(pattern, text) {
    const source = pattern.replace(/[.+^${}()|\\]/g, "\\$&").replace(/\*/g, ".*").replace(/\?/g, ".");
    return new RegExp(`^${source}$`).test(text);
  }

  function valueValid(field, value) {
    const available = options(field);
    if (!available || !contextReady()) return true;
    if (field.type === "list") return (value || []).every((item) => itemValid(field, item, available));
    if (value === "" || value === null || value === undefined) return field.default === "" || field.optional;
    return itemValid(field, value, available);
  }

  function derivedValue(field) {
    if (!field.default_from || !contextReady()) return undefined;
    let value = state.context.defaults[field.default_from];
    if (value === null || value === undefined) return undefined;
    if (field.type === "list" && !Array.isArray(value)) value = [value];
    if (field.type !== "list" && Array.isArray(value)) value = value[0];
    return value === undefined ? undefined : clone(value);
  }

  /**
   * Fill untouched fields from the experiments and repair fields whose value
   * the experiments do not contain. Returns the user-visible changes.
   */
  function reconcile({ quiet = false } = {}) {
    const definition = routine(state.spec?.routine);
    if (!definition || !contextReady()) return [];
    const changes = [];
    let restored = false;
    for (const field of definition.params) {
      const preferred = state.preferred.get(field.name);
      if (preferred !== undefined && valueValid(field, preferred)) {
        state.spec.params[field.name] = clone(preferred);
        state.touched.add(field.name);
        state.preferred.delete(field.name);
        restored = true;
        continue;
      }
      const current = state.spec.params[field.name];
      if (!state.touched.has(field.name)) {
        const derived = derivedValue(field);
        if (derived !== undefined && valueValid(field, derived) && !same(derived, current)) {
          state.spec.params[field.name] = derived;
          continue;
        }
      }
      if (valueValid(field, current)) continue;
      let replacement = derivedValue(field);
      if (replacement === undefined || !valueValid(field, replacement)) {
        if (field.type === "list") {
          const available = options(field);
          replacement = (current || []).filter((item) => itemValid(field, item, available));
        } else if (valueValid(field, field.default)) {
          replacement = clone(field.default);
        } else {
          replacement = field.default === "" ? "" : clone(field.default);
        }
      }
      if (!same(replacement, current)) {
        state.spec.params[field.name] = replacement;
        if (state.touched.has(field.name)) {
          changes.push(`${field.label}: ${display(current)} → ${display(replacement)}`);
          // Restored automatically if later experiments contain it again.
          state.preferred.set(field.name, clone(current));
          state.touched.delete(field.name);
        }
      }
    }
    if (changes.length && !quiet) {
      notice(`Adapted to the selected experiments (values they do not contain):\n${changes.join("\n")}`, "info");
    } else if (restored && !state.preferred.size && !el("cp-notice").classList.contains("error")) {
      notice("");
    }
    persist();
    renderFields(definition);
    renderHelp(definition);
    updateSpecPreview();
    return changes;
  }

  function display(value) {
    if (Array.isArray(value)) return value.length ? value.join(", ") : "(none)";
    if (value === "" || value === null || value === undefined) return "(automatic)";
    return String(value);
  }

  async function refreshContext() {
    if (!state.spec) return;
    const paths = state.spec.sources.map((source) => source.path).filter(Boolean);
    const scope = state.spec.params.scope || "final_runs";
    const key = JSON.stringify([state.examplesMode, scope, state.spec.sources, state.spec.input]);
    if (key === state.contextKey) return;
    state.contextKey = key;
    if (!paths.length && !state.spec.input) {
      state.context = emptyContext;
      renderContextInfo();
      return;
    }
    const query = new URLSearchParams({ scope });
    paths.forEach((path) => query.append("source", path));
    if (state.examplesMode) query.set("examples", "1");
    try {
      const payload = state.spec.input
        ? await post("/api/analysis/input-context", { input: state.spec.input, sources: state.spec.sources, scope, examples: state.examplesMode })
        : await api(`/api/analysis/context?${query}`);
      if (key === state.contextKey) state.context = payload;
    } catch (error) {
      state.context = emptyContext;
      notice(error);
    }
    renderContextInfo();
  }

  function renderContextInfo() {
    const info = el("cp-context-info");
    const ctx = state.context;
    if (!ctx?.sources?.length) {
      info.textContent = "";
      return;
    }
    const parts = [
      `${ctx.outer_folds.length} outer fold${ctx.outer_folds.length === 1 ? "" : "s"}`,
      ctx.has_model_selection ? `${ctx.configs.length} configurations` : "no model selection",
      `${ctx.runs} ${ctx.scope === "model_selection" ? "model-selection" : "final"} runs`,
      `${ctx.varying_hyperparameters.length} varying hyperparameters`,
    ];
    const entries = Object.entries(ctx.data_splits || {});
    const files = [...new Set(entries.filter(([, item]) => item.file).map(([, item]) => `${item.file}${item.origin === "resolved" ? " (matched by name)" : ""}`))];
    const ambiguous = entries.filter(([, item]) => item.origin === "ambiguous").map(([label]) => label);
    const missing = entries.filter(([, item]) => item.origin === "missing").length;
    const splits = [
      ...files,
      ...(ambiguous.length ? [`several candidates for ${ambiguous.join(", ")}`] : []),
      ...(missing ? [`not recorded for ${missing === entries.length ? "these experiments" : `${missing} experiment(s)`} (pass --splits-root to locate it)`] : []),
    ];
    info.textContent = `${parts.join(" · ")}\nData splits file: ${splits.join("; ")}`;
    info.style.whiteSpace = "pre-wrap";
  }

  // ------------------------------------------------------------------ //
  // Switching routine and applying templates
  // ------------------------------------------------------------------ //

  /**
   * Change routine keeping what still makes sense: the experiments, the
   * style and every data parameter the user chose that the new routine also
   * has. Axis settings are reset; everything else is derived again.
   */
  function switchRoutine(name, { template = null } = {}) {
    const next = routine(name);
    if (!next) return;
    if (state.figure && next.kind !== "plot") { notice("Choose a plot for this figure panel. Open tables separately."); return; }
    clearTimeout(state.renderTimer);
    state.renderToken += 1;
    const previous = routine(state.spec?.routine);
    const params = defaultsFor(next);
    const touched = new Set();
    const kept = [];
    if (template) {
      for (const [key, value] of Object.entries(template.params || {})) {
        if (key in params && !["x_values", "series"].includes(key)) {
          params[key] = clone(value);
          touched.add(key);
        }
      }
    } else if (previous && state.spec) {
      for (const field of next.params) {
        const old = previous.params.find((item) => item.name === field.name);
        if (!old || !state.touched.has(field.name) || old.type !== field.type) continue;
        if (old.section === "axes" && field.name !== "legend") continue;
        params[field.name] = clone(state.spec.params[field.name]);
        touched.add(field.name);
        kept.push(field.label);
      }
    }
    const sources = state.spec?.input || state.spec?.sources?.some((source) => source.path) ? state.spec.sources : currentExperimentSources();
    state.spec = {
      routine: name,
      name: template?.name || "",
      notes: template?.notes || state.spec?.notes || "",
      sources,
      input: clone(template ? template.input : state.spec?.input),
      params,
      style: { ...(state.spec?.style || state.registry.style_defaults), ...(template?.style || {}) },
    };
    state.touched = touched;
    state.preferred = new Map();
    state.savedId = null;
    notice(kept.length ? `Kept from the previous plot: ${kept.join(", ")}. Other fields were filled from the experiments.` : "", "info");
    renderForm();
    state.contextKey = "";
    refreshContext().then(() => {
      reconcile();
      scheduleRender(0);
    });
  }

  function applyTemplate(item) {
    closePicker();
    if (item.saved) {
      loadSpec(item.spec, { savedId: item.id });
      showSection("editor");
      return;
    }
    const hasExperiments = state.experiments.length > 0;
    if (!hasExperiments || item.spec.input || item.spec.views) {
      loadSpec(item.spec, { examples: true });
    } else {
      if (state.examplesMode) {
        state.examplesMode = false;
        state.spec = state.spec ? { ...state.spec, sources: currentExperimentSources() } : null;
      }
      switchRoutine(item.routine, { template: item.spec });
    }
    showSection("editor");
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
      reconnectBulkRender();
    }
    if (section === "editor" && !state.spec) {
      if (!restore()) freshSpec();
    }
  }

  // ------------------------------------------------------------------ //
  // Template cards (Examples gallery and picker)
  // ------------------------------------------------------------------ //

  function templateItems() {
    const items = state.examples.map((example) => ({ ...example, definition: routine(example.routine) }));
    const covered = new Set(items.map((item) => item.routine));
    for (const definition of state.registry.routines) {
      if (definition.kind === "evaluator" || covered.has(definition.name)) continue;
      items.push({
        id: `${definition.name}:bare`,
        routine: definition.name,
        kind: definition.kind,
        title: definition.title,
        description: definition.description,
        category: definition.category,
        tier: definition.tier,
        name: definition.title,
        spec: { kind: definition.kind, routine: definition.name, params: {} },
        bare: true,
        definition,
      });
    }
    return items;
  }

  function categoryOrder() {
    return state.registry.categories || [];
  }

  function groupedByCategory(items) {
    const groups = new Map();
    for (const item of items) {
      const category = item.category || item.definition?.category || "Other";
      if (!groups.has(category)) groups.set(category, []);
      groups.get(category).push(item);
    }
    const order = categoryOrder();
    return [...groups.entries()].sort(([a], [b]) => (order.indexOf(a) + 1 || 99) - (order.indexOf(b) + 1 || 99));
  }

  function card(item, { onClick, unmet = [], current = false }) {
    const node = make("button", "cp-card");
    node.type = "button";
    if (unmet.length) node.classList.add("cp-card-unmet");
    if (current) node.classList.add("cp-card-current");
    const thumb = make("div", "cp-thumb");
    const body = make("div", "cp-card-body");
    const badge = make("span", `cp-badge cp-badge-${item.kind}`, `${item.kind} · ${item.title}`);
    body.append(badge);
    if (item.tier === "special") body.append(" ", make("span", "cp-badge cp-badge-special", "special"));
    body.append(make("strong", "", item.name || item.title));
    body.append(make("p", "", item.definition?.help?.summary || item.description));
    if (unmet.length) body.append(make("p", "cp-card-needs", `Needs: ${unmet.join(" ")}`));
    node.append(thumb, body);
    node.addEventListener("click", () => onClick(item));
    if (item.saved && item.preview) {
      showResult({ kind: "plot", format: "png", image: item.preview.image }, thumb, { thumbnail: true });
    } else if (item.bare || item.saved) {
      thumb.textContent = item.saved ? "Saved plot" : "No template preview";
      thumb.classList.add("cp-thumb-error");
    } else {
      queueThumbnail(item, thumb);
    }
    return node;
  }

  function queueThumbnail(item, target) {
    const cached = state.thumbnails.get(item.id);
    if (cached) {
      showResult(cached, target, { thumbnail: true });
      return;
    }
    target.innerHTML = '<span class="cp-spinner"></span>';
    state.thumbnailQueue.push([item, target]);
    pumpThumbnails();
  }

  async function pumpThumbnails() {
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
    for (const [category, items] of groupedByCategory(templateItems().filter((item) => !item.bare))) {
      gallery.append(make("h3", "cp-category", category));
      const grid = make("div", "cp-gallery");
      for (const item of items) grid.append(card(item, { onClick: openExample }));
      gallery.append(grid);
    }
    gallery.dataset.ready = "1";
  }

  async function openExample(example) {
    state.pendingExample = example;
    el("cp-example-routine").textContent = `${example.kind} · ${example.title}`;
    el("cp-example-title").textContent = example.name || example.title;
    el("cp-example-description").textContent = example.description;
    const preview = el("cp-example-preview");
    preview.innerHTML = '<span class="cp-spinner"></span>';
    el("cp-example-dialog").showModal();
    try {
      const result = await post("/api/analysis/render", { spec: example.spec, examples: true, format: "svg" });
      showResult(result, preview);
    } catch (error) {
      preview.textContent = errorText(error);
    }
  }

  async function openPicker() {
    await loadSaved();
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
    for (const button of document.querySelectorAll("#cp-picker [data-tier]")) {
      button.classList.toggle("active", button.dataset.tier === state.pickerTier);
    }
    const query = el("cp-picker-search").value.trim().toLowerCase();
    const matches = (item) => !query || [item.name, item.title, item.description, item.routine, item.category, item.definition?.help?.summary]
      .filter(Boolean).join(" ").toLowerCase().includes(query);
    const requirements = state.examplesMode ? {} : state.context?.requirements || {};
    const note = el("cp-picker-note");
    if (state.pickerTier === "saved") {
      note.textContent = "Specs saved in this dashboard's workspace; they open exactly as saved.";
      const items = state.saved.map((record) => ({
        id: record.id,
        saved: true,
        preview: record.preview,
        routine: record.spec.routine || record.spec.plot || record.spec.table || "figure",
        kind: record.spec.kind || (record.spec.table ? "table" : "plot"),
        title: record.spec.views ? "Combined figure" : (routine(record.spec.routine || record.spec.plot || record.spec.table)?.title || "Saved view"),
        name: record.spec.name || record.id,
        description: (record.spec.sources || []).map((source) => source.label || source.path).join(", "),
        spec: record.spec,
      })).filter(matches);
      const grid = make("div", "cp-gallery");
      for (const item of items) grid.append(card(item, { onClick: applyTemplate }));
      body.append(items.length ? grid : make("p", "cp-empty", "Nothing saved yet."));
      return;
    }
    note.textContent = state.pickerTier === "special"
      ? "Routines from project plugins and command-line evaluators. They may need artifacts beyond the standard MLWiz results."
      : state.examplesMode || !state.spec?.sources?.length
        ? "Templates are shown on synthetic data."
        : `Faded templates need something the selected experiments (${state.spec.sources.map((s) => s.label || s.path).join(", ")}) do not contain.`;
    const items = templateItems().filter((item) => item.tier === state.pickerTier && matches(item));
    for (const [category, group] of groupedByCategory(items)) {
      body.append(make("h3", "cp-category", category));
      const grid = make("div", "cp-gallery");
      for (const item of group) {
        grid.append(card(item, { onClick: applyTemplate, unmet: requirements[item.routine] || [], current: item.routine === state.spec?.routine }));
      }
      body.append(grid);
    }
    if (state.pickerTier === "special") {
      const evaluators = (state.registry.evaluators || []).filter(matches);
      if (evaluators.length) {
        body.append(make("h3", "cp-category", "Evaluators (command line)"));
        const grid = make("div", "cp-gallery");
        for (const evaluator of evaluators) {
          const node = make("div", "cp-card");
          const content = make("div", "cp-card-body");
          content.append(make("span", "cp-badge cp-badge-special", "evaluator"), make("strong", "", evaluator.title), make("p", "", evaluator.description));
          content.append(make("code", "cp-command", evaluator.command));
          node.append(content);
          grid.append(node);
        }
        body.append(grid);
      }
    }
    if (!body.children.length) body.append(make("p", "cp-empty", query ? "No template matches the search." : "No routines in this group. Project routines appear here when the dashboard starts with --plugins."));
  }

  function currentExperimentSources() {
    const dashboard = window.MLWizDashboard;
    const selected = dashboard?.selectedPath?.() || "";
    const experiments = state.experiments.map((item) => item.path);
    let path = experiments.find((candidate) => selected === candidate || selected.startsWith(`${candidate}/`));
    if (!path) path = experiments[0];
    if (!path) return [];
    const label = path === "." ? "experiment" : path.split("/").pop();
    return [{ path, label }];
  }

  function useOnCurrent(spec) {
    if (!state.experiments.length) {
      notice("No experiment found under the dashboard root.");
      return;
    }
    if (spec.views) {
      const document = clone(spec);
      const experiments = currentExperimentSources();
      document.data = { experiments };
      for (const view of document.views) view.data = { experiments };
      loadSpec(document);
      showSection("editor");
      notice("Every panel now uses the current experiment. Check quantities and grouping before saving.", "info");
      return;
    }
    state.examplesMode = false;
    if (state.spec) {
      state.spec.sources = currentExperimentSources();
      delete state.spec.input;
    }
    const nativeSpec = clone(spec);
    delete nativeSpec.input;
    switchRoutine(spec.routine, { template: nativeSpec });
    if (spec.input) notice("Select your stored input in Data input. Synthetic input references were cleared.", "info");
    showSection("editor");
  }

  // ------------------------------------------------------------------ //
  // Form
  // ------------------------------------------------------------------ //

  function renderForm() {
    const definition = routine(state.spec.routine);
    renderFigureControls();
    el("cp-routine-title").textContent = definition.title;
    el("cp-routine-meta").textContent = [definition.kind, definition.category, definition.tier === "special" ? `special · ${definition.origin}` : ""].filter(Boolean).join(" · ");
    el("cp-routine-description").textContent = definition.description;
    el("cp-name").value = state.spec.name;
    if (el("cp-description")) el("cp-description").value = state.spec.notes || "";
    el("cp-example-banner").hidden = !state.examplesMode;
    renderHelp(definition);
    renderInputs();
    renderSources();
    renderFields(definition);
    renderStyle();
    renderDownloads(definition.kind);
    updateSpecPreview();
  }

  function renderFigureControls() {
    const container = el("cp-figure-controls");
    if (!container) return;
    container.replaceChildren();
    const reopen = (document, index) => loadSpec(document, {
      examples: state.examplesMode, savedId: state.savedId, viewIndex: index,
    });
    if (state.figure) {
      const title = document.createElement("input");
      title.value = state.figure.name || "";
      title.placeholder = "Figure name";
      title.setAttribute("aria-label", "Figure name");
      title.addEventListener("change", () => { state.figure.name = title.value; changed("draw"); });
      const choose = document.createElement("select");
      choose.setAttribute("aria-label", "Panel to edit");
      state.figure.views.forEach((view, index) => choose.append(new Option(
        "Panel " + (index + 1) + ": " + (view.name || view.plot), String(index))));
      choose.value = String(state.viewIndex);
      choose.addEventListener("change", () => reopen(currentSpec(), Number(choose.value)));
      const columns = document.createElement("input");
      columns.type = "number"; columns.min = 1; columns.max = state.figure.views.length;
      columns.value = state.figure.columns || 2;
      columns.setAttribute("aria-label", "Columns");
      columns.title = "Number of panel columns";
      columns.addEventListener("change", () => {
        if (!columns.checkValidity()) return;
        state.figure.columns = Number(columns.value); changed("draw");
      });
      const remove = make("button", "", "Remove panel");
      remove.type = "button"; remove.disabled = state.figure.views.length < 2;
      remove.addEventListener("click", () => {
        const document = currentSpec();
        document.views.splice(state.viewIndex, 1);
        reopen(document, Math.min(state.viewIndex, document.views.length - 1));
      });
      container.append(title, choose, make("span", "", "Columns"), columns, remove);
      container.append(make("p", "cp-help", "Controls below edit the selected panel. Render, Save and Download apply to the whole figure."));
    }
    const add = make("button", "", state.figure ? "Duplicate panel" : "Add a second panel");
    add.type = "button";
    add.disabled = routine(state.spec.routine)?.kind !== "plot";
    add.addEventListener("click", () => {
      const current = currentSpec();
      const document = state.figure ? current : {
        name: current.name || "Combined figure", columns: 2,
        views: [window.MLWizAnalysisDocuments.fromSpec(current)],
      };
      document.views.push(window.MLWizAnalysisDocuments.fromSpec(currentViewSpec()));
      reopen(document, document.views.length - 1);
    });
    container.append(add);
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
    const unmet = state.examplesMode ? [] : state.context?.requirements?.[definition.name] || [];
    el("cp-unmet").replaceChildren(...unmet.map((reason) => make("li", "", reason)));
  }

  async function renderInputs() {
    const target = el("cp-input-controls");
    if (!target) return;
    const activeSpec = state.spec;
    const examples = state.examplesMode;
    try {
      const result = await api("/api/analysis/inputs" + (examples ? "?examples=1" : ""));
      if (state.spec !== activeSpec || examples !== state.examplesMode) return;
      target.replaceChildren();
      const label = make("label");
      label.append(make("span", "", "Input"));
      const select = document.createElement("select");
      select.append(new Option("Experiment results", ""));
      const entries = [];
      for (const item of result.inputs || []) {
        if (!entries.some((other) => same(other.input, item.input))) entries.push(item);
      }
      const match = entries.findIndex((item) => item.input.kind === activeSpec.input?.kind
        && item.input.name === activeSpec.input?.name
        && same(item.input.params || {}, activeSpec.input?.params || {}));
      entries.forEach((item, index) => select.append(new Option(item.input.kind + ": " + item.input.name, String(index))));
      if (activeSpec.input && match < 0) select.append(new Option(activeSpec.input.name + " (unavailable)", "missing"));
      select.value = activeSpec.input ? (match < 0 ? "missing" : String(match)) : "";
      select.addEventListener("change", () => {
        if (select.value === "missing") return;
        activeSpec.input = select.value === "" ? undefined : clone(entries[Number(select.value)].input);
        if (activeSpec.input?.kind === "artifact") activeSpec.sources = [];
        else if (!activeSpec.sources.length) {
          const selectedInput = entries[Number(select.value)];
          const experiments = experimentList();
          const sourceName = (selectedInput?.source || "").split("/").pop();
          const experiment = experiments.find((item) => item.path.split("/").pop() === sourceName) || experiments[0];
          activeSpec.sources = examples
            ? (experiment ? [{ path: experiment.path, label: experiment.label }] : [])
            : currentExperimentSources();
          if (selectedInput?.input.kind === "evaluation" && experiment) {
            activeSpec.sources = [{ path: experiment.path, label: experiment.label }];
          }
        }
        state.contextKey = "";
        renderInputs();
        renderSources();
        changed("data", { context: true });
      });
      label.append(select);
      target.append(label);
      const entry = entries[match];
      if (entry && Object.keys(entry.schema.coordinates || {}).length) {
        const coordinate = make("label");
        coordinate.append(make("span", "", "Sweep coordinate"));
        const x = document.createElement("select");
        for (const [name, meta] of Object.entries(entry.schema.coordinates)) x.append(new Option(meta.label || name, name));
        x.value = activeSpec.input.x || Object.keys(entry.schema.coordinates)[0];
        x.addEventListener("change", () => {
          activeSpec.input.x = x.value;
          changed("data", { context: true });
        });
        coordinate.append(x);
        target.append(coordinate);
      }
      if (entry) target.append(make("p", "cp-help", entry.schema.kind === "summary"
        ? "Stored means and uncertainty are preserved. Choose rows that identify each summary."
        : "Stored observations use the ordinary plotting routines. No evaluator is executed."));
    } catch (error) {
      if (state.spec === activeSpec) notice(error);
    }
  }

  function renderSources() {
    const container = el("cp-sources");
    container.replaceChildren();
    const experiments = experimentList();
    state.spec.sources.forEach((source, index) => {
      const row = make("div", "cp-source-row");
      const select = document.createElement("select");
      for (const experiment of experiments) select.append(new Option(experiment.path, experiment.path));
      if (source.path && !experiments.some((experiment) => experiment.path === source.path)) {
        select.append(new Option(`${source.path} (missing)`, source.path));
      }
      select.value = source.path;
      select.addEventListener("change", () => {
        source.path = select.value;
        if (!source.label || experiments.some((experiment) => experiment.label === source.label)) {
          source.label = experiments.find((experiment) => experiment.path === select.value)?.label || "";
          renderSources();
        }
        changed("data", { context: true });
      });
      const label = document.createElement("input");
      label.type = "text";
      label.placeholder = "Label in legend";
      label.value = source.label;
      label.addEventListener("change", () => {
        source.label = label.value;
        changed("data");
        renderFields(routine(state.spec.routine));
      });
      const remove = make("button", "cp-icon", "×");
      remove.type = "button";
      remove.title = "Remove experiment";
      remove.addEventListener("click", () => {
        state.spec.sources.splice(index, 1);
        renderSources();
        changed("data", { context: true });
      });
      row.append(select, label, remove);
      container.append(row);
    });
  }

  function sourceLabels() {
    return state.spec.sources.map((source) => source.label || (source.path || "").split("/").pop());
  }

  function renderFields(definition) {
    const container = el("cp-dynamic-sections");
    const openState = new Map([...container.querySelectorAll("details[data-section]")].map((node) => [node.dataset.section, node.open]));
    container.replaceChildren();
    for (const entry of definition.layout || []) {
      const fields = definition.params.filter((field) => (field.section || "data") === entry.section);
      if (!fields.length) continue;
      const customized = fields.some((field) => !same(state.spec.params[field.name], field.default));
      const group = entry.collapsed ? make("details", "cp-group") : make("fieldset", "cp-group");
      group.dataset.section = entry.section;
      if (entry.collapsed) {
        group.open = openState.get(entry.section) ?? customized;
        group.append(make("summary", "", customized ? `${entry.title} (customized)` : entry.title));
      } else {
        group.append(make("legend", "", entry.title));
      }
      const grid = make("div", entry.section === "axes" ? "cp-fields cp-axes-grid" : "cp-fields");
      for (const field of fields) grid.append(fieldControl(field));
      group.append(grid);
      container.append(group);
    }
  }

  function labelled(field, control, wide = false) {
    const label = make("label", wide ? "cp-field cp-wide" : "cp-field");
    const title = make("span", "", field.label);
    if (field.default_from && !state.touched.has(field.name) && contextReady()) {
      title.textContent = `${field.label} · from experiments`;
      title.classList.add("cp-derived");
    }
    label.title = field.help || "";
    label.append(title, control);
    if (field.help && wide) label.append(make("small", "", field.help));
    return label;
  }

  function setParam(field, value) {
    state.spec.params[field.name] = value;
    state.touched.add(field.name);
    state.preferred.delete(field.name);
    changed(field.stage, { context: field.name === "scope" });
  }

  function addOption(select, value, label = null) {
    select.append(new Option(label ?? String(value), String(value)));
  }

  function quantityGroups(values) {
    const info = new Map((state.context.quantity_info || []).map((item) => [item.id, item]));
    const groups = new Map();
    for (const value of values) {
      const namespace = info.get(value)?.namespace || String(value).split(":")[0];
      const label = namespaceLabels[namespace] || namespace;
      if (!groups.has(label)) groups.set(label, []);
      groups.get(label).push(value);
    }
    return groups;
  }

  function fillSelect(select, field, values, { placeholder = null } = {}) {
    if (placeholder !== null) addOption(select, "", placeholder);
    if (field.derive === "quantities" || field.derive === "histories" || field.derive === "results") {
      for (const [label, items] of quantityGroups(values)) {
        const group = document.createElement("optgroup");
        group.label = label;
        for (const item of items) group.append(new Option(item, item));
        select.append(group);
      }
    } else {
      for (const value of values) addOption(select, value);
    }
  }

  function selectControl(field, value) {
    const select = document.createElement("select");
    let values = options(field) || [];
    if (field.widget === "group_by_single") values = ["none", ...values.filter((item) => item !== "none")];
    const optional = (field.default === "" || field.optional) && field.widget !== "hyperparameter";
    const placeholder = optional ? "(automatic)" : !value || !values.map(String).includes(String(value)) ? "choose…" : null;
    fillSelect(select, field, values, { placeholder });
    const quantity = field.derive === "quantities" || field.derive === "histories";
    if (value !== "" && value !== null && value !== undefined && !values.map(String).includes(String(value))) {
      addOption(select, value, isPattern(value) ? `${value} (pattern)` : `${value} (not in these experiments)`);
    }
    if (quantity) addOption(select, "__custom__", "Type a quantity or pattern…");
    select.value = value === null || value === undefined ? "" : String(value);
    select.addEventListener("change", () => {
      let next = select.value;
      if (next === "__custom__") {
        next = window.prompt("Quantity id or wildcard pattern (e.g. width:width_*):", value || "") ?? value;
        renderFields(routine(state.spec.routine));
      }
      if (field.type === "int") next = Number(next);
      setParam(field, next);
    });
    return select;
  }

  function fieldControl(field) {
    const value = state.spec.params[field.name];
    if (field.type === "bool") {
      const input = document.createElement("input");
      input.type = "checkbox";
      input.checked = Boolean(value);
      input.addEventListener("change", () => setParam(field, input.checked));
      const label = labelled(field, input);
      label.classList.add("cp-check");
      return label;
    }
    if (field.choices && field.type === "list") return labelled(field, chipsControl(field, [...(value || [])]), true);
    if (field.choices) {
      const select = document.createElement("select");
      let choices = field.choices;
      const available = options(field);
      if (available?.length) choices = choices.filter((choice) => available.includes(choice) || choice === value);
      for (const choice of choices) addOption(select, choice);
      select.value = String(value);
      select.addEventListener("change", () => setParam(field, field.type === "int" ? Number(select.value) : select.value));
      return labelled(field, select);
    }
    if (field.widget === "objectives") return labelled(field, objectivesControl(field, value || []), true);
    if (field.widget === "where") return labelled(field, whereControl(field, value || {}), true);
    if (field.widget === "sources_map") return labelled(field, sourcesMapControl(field, value || {}), true);
    if (field.type === "list" && (field.derive || field.widget === "quantities" || field.widget === "group_by")) {
      return labelled(field, chipsControl(field, [...(value || [])]), true);
    }
    if (field.type !== "list" && field.derive && options(field)) {
      const wide = ["quantity", "hyperparameter"].includes(field.widget);
      return labelled(field, selectControl(field, value), wide);
    }
    if (field.type === "list") {
      const input = document.createElement("input");
      input.type = "text";
      input.placeholder = "comma-separated, empty for all";
      input.value = (value || []).join(", ");
      input.addEventListener("change", () => {
        const items = input.value.split(",").map((item) => item.trim()).filter(Boolean);
        setParam(field, field.item_type === "int" ? items.map(Number).filter(Number.isFinite) : items);
      });
      return labelled(field, input);
    }
    if (field.type === "dict") {
      const area = document.createElement("textarea");
      area.rows = 3;
      area.value = JSON.stringify(value || {}, null, 1);
      area.addEventListener("change", () => {
        try {
          setParam(field, JSON.parse(area.value || "{}"));
          area.classList.remove("cp-invalid");
        } catch (_error) {
          area.classList.add("cp-invalid");
        }
      });
      return labelled(field, area, true);
    }
    const input = document.createElement("input");
    input.type = field.type === "int" || field.type === "float" ? "number" : "text";
    if (field.type === "float") input.step = "any";
    input.value = value ?? "";
    input.placeholder = field.optional ? "auto" : "";
    input.addEventListener(field.stage === "draw" ? "input" : "change", () => {
      if (input.type === "number") {
        if (input.value === "") {
          if (field.optional) setParam(field, null);
          return;
        }
        const number = Number(input.value);
        if (Number.isFinite(number)) setParam(field, field.type === "int" ? Math.round(number) : number);
      } else {
        setParam(field, input.value);
      }
    });
    return labelled(field, input);
  }

  function chipsControl(field, values) {
    const wrapper = make("div", "cp-chips");
    const isInt = field.item_type === "int";
    const draw = () => {
      wrapper.replaceChildren();
      values.forEach((item, index) => {
        const chip = make("span", "cp-chip", String(item));
        const remove = make("button", "", "×");
        remove.type = "button";
        remove.addEventListener("click", () => {
          values.splice(index, 1);
          setParam(field, [...values]);
          draw();
        });
        chip.append(remove);
        wrapper.append(chip);
      });
      const available = (options(field) || (field.widget === "group_by" ? groupBase : [])).filter((item) => !values.map(String).includes(String(item)));
      const select = document.createElement("select");
      fillSelect(select, field, available, { placeholder: field.widget === "group_by" ? "+ add grouping" : "+ add" });
      if (field.derive === "quantities" || field.derive === "histories" || field.widget === "quantities") addOption(select, "__custom__", "Type a quantity or pattern…");
      select.addEventListener("change", () => {
        let item = select.value;
        if (item === "__custom__") item = (window.prompt("Quantity id or wildcard pattern (e.g. width:width_*):", "") || "").trim();
        if (item && !values.map(String).includes(item)) {
          values.push(isInt ? Number(item) : item);
          setParam(field, [...values]);
        }
        draw();
      });
      wrapper.append(select);
    };
    draw();
    return wrapper;
  }

  function objectivesControl(field, values) {
    const wrapper = make("div", "cp-objectives");
    const quantities = options(field) || [];
    const write = () => setParam(field, values.filter((item) => item.split(":").slice(1).join(":")));
    values.forEach((item, index) => {
      const [direction, ...rest] = item.split(":");
      const quantity = rest.join(":");
      const row = make("div", "cp-objective-row");
      const sense = document.createElement("select");
      addOption(sense, "max", "max ↑");
      addOption(sense, "min", "min ↓");
      sense.value = direction;
      sense.addEventListener("change", () => {
        values[index] = `${sense.value}:${quantity}`;
        write();
      });
      const select = document.createElement("select");
      fillSelect(select, { derive: "quantities" }, quantities);
      if (quantity && !quantities.includes(quantity)) addOption(select, quantity, `${quantity} (not in these experiments)`);
      select.value = quantity;
      select.addEventListener("change", () => {
        values[index] = `${sense.value}:${select.value}`;
        write();
      });
      const remove = make("button", "cp-icon", "×");
      remove.type = "button";
      remove.addEventListener("click", () => {
        values.splice(index, 1);
        write();
        renderFields(routine(state.spec.routine));
      });
      row.append(sense, select, remove);
      wrapper.append(row);
    });
    const add = document.createElement("select");
    fillSelect(add, { derive: "quantities" }, quantities.filter((q) => !values.some((item) => item.endsWith(`:${q}`))), { placeholder: "+ add objective" });
    add.addEventListener("change", () => {
      if (!add.value) return;
      const lowered = add.value.toLowerCase();
      const direction = /loss|error|param|time|elapsed|width|depth|flops/.test(lowered) ? "min" : "max";
      values.push(`${direction}:${add.value}`);
      write();
      renderFields(routine(state.spec.routine));
    });
    wrapper.append(add);
    return wrapper;
  }

  function whereControl(field, mapping) {
    const wrapper = make("div", "cp-objectives");
    const hyperparameters = state.context.hyperparameters || [];
    const write = (next) => setParam(field, { ...next });
    for (const [name, wanted] of Object.entries(mapping)) {
      const row = make("div", "cp-objective-row");
      row.style.gridTemplateColumns = "minmax(0, 1fr) minmax(0, 1fr) 28px";
      row.append(make("span", "cp-chip", name));
      const values = hyperparameters.find((item) => item.name === name)?.values || [];
      const select = document.createElement("select");
      for (const value of values) addOption(select, JSON.stringify(value), String(value));
      if (!values.some((value) => same(value, wanted))) addOption(select, JSON.stringify(wanted), `${wanted} (not found)`);
      select.value = JSON.stringify(wanted);
      select.addEventListener("change", () => write({ ...mapping, [name]: JSON.parse(select.value) }));
      const remove = make("button", "cp-icon", "×");
      remove.type = "button";
      remove.addEventListener("click", () => {
        const next = { ...mapping };
        delete next[name];
        write(next);
        renderFields(routine(state.spec.routine));
      });
      row.append(select, remove);
      wrapper.append(row);
    }
    const add = document.createElement("select");
    addOption(add, "", "+ keep only runs where…");
    for (const item of hyperparameters.filter((h) => h.varying && !(h.name in mapping))) addOption(add, item.name);
    add.addEventListener("change", () => {
      const item = hyperparameters.find((h) => h.name === add.value);
      if (!item) return;
      write({ ...mapping, [item.name]: item.values[0] });
      renderFields(routine(state.spec.routine));
    });
    wrapper.append(add);
    return wrapper;
  }

  function sourcesMapControl(field, mapping) {
    const wrapper = make("div", "cp-map");
    const numeric = field.name.startsWith("x");
    for (const label of sourceLabels()) {
      const row = document.createElement("label");
      const name = make("span", "", label);
      const input = document.createElement("input");
      input.type = numeric ? "number" : "text";
      if (numeric) input.step = "any";
      input.value = mapping[label] ?? "";
      input.addEventListener("change", () => {
        const next = { ...mapping };
        if (input.value === "") delete next[label];
        else next[label] = numeric ? Number(input.value) : input.value;
        Object.assign(mapping, next);
        for (const key of Object.keys(mapping)) if (!(key in next)) delete mapping[key];
        setParam(field, { ...next });
      });
      row.append(name, input);
      wrapper.append(row);
    }
    return wrapper;
  }

  function renderStyle() {
    const container = el("cp-fields-style");
    container.replaceChildren();
    const style = state.spec.style;
    const fields = [
      { name: "bundle", label: "venue", choices: state.registry.bundles },
      { name: "palette", label: "palette", choices: state.registry.palettes },
      { name: "width", label: "width", choices: ["half", "full"] },
      { name: "height", label: "height scale", type: "float" },
      { name: "latex", label: "LaTeX text", type: "bool" },
      { name: "grid", label: "grid", type: "bool" },
    ];
    for (const field of fields) {
      let control;
      if (field.choices) {
        control = document.createElement("select");
        for (const choice of field.choices) {
          const label = field.name === "palette" && choice === "okabe_ito"
            ? "Okabe–Ito (colorblind default)" : choice;
          addOption(control, choice, label);
        }
        control.value = style[field.name];
        control.addEventListener("change", () => {
          style[field.name] = control.value;
          changed("draw");
        });
      } else if (field.type === "bool") {
        control = document.createElement("input");
        control.type = "checkbox";
        control.checked = Boolean(style[field.name]);
        control.addEventListener("change", () => {
          style[field.name] = control.checked;
          changed("draw");
        });
      } else {
        control = document.createElement("input");
        control.type = "number";
        control.step = "0.1";
        control.min = "0.2";
        control.max = "5";
        control.value = style[field.name];
        control.addEventListener("change", () => {
          style[field.name] = Number(control.value) || 1;
          changed("draw");
        });
      }
      const label = labelled({ name: field.name, label: field.label, help: "" }, control);
      if (field.type === "bool") label.classList.add("cp-check");
      container.append(label);
    }
  }

  function renderDownloads(kind) {
    const container = el("cp-downloads");
    container.replaceChildren();
    const formats = kind === "table"
      ? [["latex", "LaTeX"], ["markdown", "Markdown"], ["csv", "CSV data"], ["json", "Spec"], ["script", "Python"]]
      : [["pdf", "PDF"], ["png", "PNG"], ["svg", "SVG"], ["csv", "CSV data"], ["json", "Spec"], ["script", "Python"]];
    for (const [format, label] of formats) {
      const button = make("button", "", label);
      button.type = "button";
      button.addEventListener("click", () => download(format));
      container.append(button);
    }
  }

  function updateSpecPreview() {
    el("cp-spec-json").textContent = JSON.stringify(window.MLWizAnalysisDocuments.fromSpec(currentSpec()), null, 2);
  }

  function changed(stage, { context = false } = {}) {
    state.renderToken += 1;
    el("cp-preview").classList.remove("cp-busy");
    persist();
    updateSpecPreview();
    if (context) {
      refreshContext().then(() => {
        reconcile();
        if (el("cp-auto").checked) scheduleRender(0);
      });
      return;
    }
    if (el("cp-auto").checked) scheduleRender(stage === "draw" ? 250 : 600);
  }

  // ------------------------------------------------------------------ //
  // Rendering and downloads
  // ------------------------------------------------------------------ //

  function scheduleRender(delay, force = false) {
    clearTimeout(state.renderTimer);
    state.renderTimer = setTimeout(() => renderPreview(force), delay);
  }

  const waitForRender = () => new Promise((resolve) => setTimeout(resolve, 500));
  const jobRunning = (job) => ["running", "cancelling"].includes(job.status);

  function showResult(result, target, { thumbnail = false } = {}) {
    target.replaceChildren();
    if (result.kind === "plot") {
      const image = document.createElement("img");
      image.alt = "Rendered figure";
      image.src = result.format === "png"
        ? result.image
        : `data:image/svg+xml;charset=utf-8,${encodeURIComponent(result.image)}`;
      target.append(image);
    } else {
      const wrapper = make("div", thumbnail ? "cp-table cp-table-thumb" : "cp-table");
      wrapper.innerHTML = result.html;
      target.append(wrapper);
    }
  }

  async function renderPreview(force = false) {
    if (!state.spec) return;
    const token = ++state.renderToken;
    const spec = currentSpec();
    const status = el("cp-status");
    if (!spec.views && !spec.sources?.length && !spec.input) {
      status.textContent = "Add an experiment to render.";
      return;
    }
    status.textContent = "Rendering…";
    el("cp-preview").classList.add("cp-busy");
    try {
      let { job } = await post("/api/analysis/jobs/start", {
        mode: "editor", spec, examples: state.examplesMode, reuse: !force,
      });
      while (jobRunning(job)) {
        if (token !== state.renderToken) return;
        await waitForRender();
        ({ job } = await api(`/api/analysis/jobs?id=${encodeURIComponent(job.id)}`));
      }
      if (token !== state.renderToken) return;
      if (!job.result) throw new Error(job.errors.map((e) => e.message).join("\n") || "Render cancelled.");
      showResult(job.result, el("cp-preview"));
      el("cp-warnings").replaceChildren(...job.result.warnings.map((message) => make("li", "", message)));
      status.textContent = `${job.result.rows.toLocaleString()} data rows · Rendered`;
      if (el("cp-notice").classList.contains("error")) notice("");
    } catch (error) {
      if (token !== state.renderToken) return;
      status.textContent = "Render failed: see the reasons above";
      el("cp-warnings").replaceChildren();
      notice(error);
    } finally {
      if (token === state.renderToken) el("cp-preview").classList.remove("cp-busy");
    }
  }

  async function download(format) {
    try {
      const response = await fetch("/api/analysis/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ spec: currentSpec(), examples: state.examplesMode, format }),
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
  // Saved specs
  // ------------------------------------------------------------------ //

  async function cancelRenderAll() {
    if (!state.bulkRender) return;
    el("cp-cancel-render-all").disabled = true;
    try {
      await post("/api/analysis/jobs/cancel", { id: state.bulkRender.id });
      el("cp-bulk-status").textContent = "Cancelling… waiting for the current render to finish.";
    } catch (error) {
      el("cp-cancel-render-all").disabled = false;
      notice(error);
    }
  }

  async function watchBulkRender(job) {
    state.bulkRender = job;
    const cancel = el("cp-cancel-render-all");
    const progress = el("cp-bulk-progress");
    updateBulkButtons();
    el("cp-bulk-progress-wrap").hidden = false;
    try {
      for (;;) {
        state.bulkRender = job;
        progress.max = Math.max(job.total, 1);
        progress.value = job.completed;
        cancel.hidden = !jobRunning(job);
        cancel.disabled = job.status === "cancelling";
        const errors = el("cp-bulk-errors");
        errors.hidden = !job.errors.length;
        errors.replaceChildren(...job.errors.map((e) => make("li", "", `${e.name}: ${e.message}`)));
        el("cp-bulk-status").textContent = job.status === "cancelling"
          ? "Cancelling… waiting for the current render to finish."
          : jobRunning(job)
            ? `Rendering ${Math.min(job.completed + 1, job.total)} of ${job.total}: ${job.current}`
            : `${job.status === "cancelled" ? "Cancelled" : "Finished"}: ${job.completed} of ${job.total} processed · ${job.succeeded} rendered · ${job.errors.length} failed`;
        if (job.last_preview) {
          const preview = job.last_preview;
          for (const record of state.saved) {
            if (same(record.spec, preview.spec)) record.preview = preview;
          }
          renderSaved();
        }
        if (!jobRunning(job)) break;
        await waitForRender();
        ({ job } = await api(`/api/analysis/jobs?id=${encodeURIComponent(job.id)}`));
      }
      await loadSaved();
    } catch (error) {
      el("cp-bulk-status").textContent = `Render progress disconnected: ${errorText(error)}. Reopen Saved to reconnect.`;
    } finally {
      state.bulkRender = null;
      cancel.hidden = true;
      updateBulkButtons();
    }
  }

  function updateBulkButtons() {
    el("cp-render-all").disabled = !!state.bulkRender || !state.saved.length;
    el("cp-render-missing").disabled = !!state.bulkRender || !state.saved.some(
      (record) => (record.spec.kind || "plot") === "plot" && !record.preview
    );
  }

  async function renderAllSaved(missingOnly = false) {
    if (state.bulkRender) return;
    state.bulkRender = { id: null };
    updateBulkButtons();
    el("cp-bulk-status").textContent = "Starting saved renders…";
    try {
      const { job } = await post("/api/analysis/jobs/start", { mode: "bulk", missing_only: missingOnly });
      await watchBulkRender(job);
    } catch (error) {
      state.bulkRender = null;
      updateBulkButtons();
      el("cp-bulk-status").textContent = `Render all failed: ${errorText(error)}`;
    }
  }

  async function reconnectBulkRender() {
    if (state.bulkRender) return;
    try {
      const { job } = await api("/api/analysis/jobs?mode=bulk");
      if (job && !state.bulkRender) await watchBulkRender(job);
    } catch (error) {
      notice(error);
    }
  }

  async function loadSaved() {
    try {
      const payload = await api("/api/analysis/specs");
      state.saved = payload.specs;
      el("cp-saved-count").textContent = String(state.saved.length);
      renderSaved();
    } catch (error) {
      notice(error);
    }
  }

  function renderSaved() {
    updateBulkButtons();
    const list = el("cp-saved-list");
    list.replaceChildren();
    if (!state.saved.length) {
      list.append(make("p", "cp-empty", "Nothing saved yet. Render something in the editor and press Save."));
      return;
    }
    for (const record of state.saved) {
      const row = make("div", "cp-saved-row");
      const preview = make("div", "cp-saved-preview");
      if (record.preview) {
        const image = document.createElement("img");
        image.src = record.preview.image;
        image.alt = `Preview of ${record.spec.name || record.id}`;
        image.loading = "lazy";
        preview.title = `Last rendered ${new Date(record.preview.rendered * 1000).toLocaleString()}`;
        preview.append(image);
      } else {
        preview.append(make("span", "", (record.spec.kind === "table" || record.spec.table) ? "Table" : "Not rendered yet"));
      }
      const info = document.createElement("div");
      const sources = (record.spec.sources || []).map((source) => source.label || source.path).join(", ");
      info.append(
        make("strong", "", record.spec.name || record.id),
        make("small", "", `${record.spec.views ? "Figure" : record.spec.kind || (record.spec.table ? "table" : "plot")} · ${record.spec.routine || record.spec.plot || record.spec.table || (record.spec.views.length + " panels")} · ${sources} · updated ${new Date(record.updated * 1000).toLocaleString()}`),
      );
      const open = make("button", "", "Open");
      open.type = "button";
      open.addEventListener("click", () => {
        loadSpec(record.spec, { savedId: record.id });
        showSection("editor");
      });
      const duplicate = make("button", "", "Duplicate");
      duplicate.type = "button";
      duplicate.addEventListener("click", () => {
        loadSpec({ ...record.spec, name: `${record.spec.name || record.id} (copy)` });
        showSection("editor");
      });
      const remove = make("button", "cp-danger", "Delete");
      remove.type = "button";
      remove.addEventListener("click", async () => {
        if (!confirm(`Delete '${record.spec.name || record.id}' from the workspace?`)) return;
        await post("/api/analysis/specs/delete", { id: record.id });
        if (state.savedId === record.id) state.savedId = null;
        loadSaved();
      });
      row.append(preview, info, open, duplicate, remove);
      list.append(row);
    }
  }

  async function save(asNew) {
    if (state.examplesMode) {
      notice("Examples run on synthetic data. Use 'Use on current experiment' before saving.", "info");
      return;
    }
    try {
      const record = await post("/api/analysis/specs", { spec: currentSpec(), id: asNew ? null : state.savedId });
      state.savedId = record.id;
      persist();
      el("cp-status").textContent = `Saved as ${record.id}`;
      loadSaved();
    } catch (error) {
      notice(error);
    }
  }

  // ------------------------------------------------------------------ //
  // Startup
  // ------------------------------------------------------------------ //

  function bind() {
    for (const name of ["examples", "editor", "saved"]) {
      el(`cp-section-${name}`).addEventListener("click", () => showSection(name));
    }
    el("cp-choose").addEventListener("click", openPicker);
    for (const button of document.querySelectorAll("#cp-picker [data-tier]")) {
      button.addEventListener("click", () => {
        state.pickerTier = button.dataset.tier;
        renderPicker();
      });
    }
    el("cp-picker-search").addEventListener("input", renderPicker);
    el("cp-name").addEventListener("change", () => {
      state.spec.name = el("cp-name").value;
      changed("draw");
    });
    el("cp-description").addEventListener("change", () => {
      state.spec.notes = el("cp-description").value;
      changed("draw");
    });
    el("cp-add-source").addEventListener("click", () => {
      const used = new Set(state.spec.sources.map((source) => source.path));
      const next = experimentList().find((experiment) => !used.has(experiment.path)) || experimentList()[0];
      state.spec.sources.push({ path: next?.path || "", label: next?.label || "" });
      renderSources();
      changed("data", { context: true });
    });
    el("cp-render").addEventListener("click", () => scheduleRender(0, true));
    el("cp-render-all").addEventListener("click", () => renderAllSaved(false));
    el("cp-render-missing").addEventListener("click", () => renderAllSaved(true));
    el("cp-cancel-render-all").addEventListener("click", cancelRenderAll);
    el("cp-save").addEventListener("click", () => save(false));
    el("cp-save-new").addEventListener("click", () => save(true));
    el("cp-copy-spec").addEventListener("click", () => navigator.clipboard?.writeText(JSON.stringify(window.MLWizAnalysisDocuments.fromSpec(currentSpec()), null, 2)));
    el("cp-use-current").addEventListener("click", () => useOnCurrent(currentSpec()));
    el("cp-example-open").addEventListener("click", () => {
      el("cp-example-dialog").close();
      loadSpec(state.pendingExample.spec, { examples: true });
      showSection("editor");
    });
    el("cp-example-current").addEventListener("click", () => {
      el("cp-example-dialog").close();
      useOnCurrent(state.pendingExample.spec);
    });
    el("cp-form").addEventListener("submit", (event) => event.preventDefault());
  }

  async function initialize() {
    if (state.initialized) {
      if (state.section === "saved") return reconnectBulkRender();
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
        api("/api/analysis/specs"),
      ]);
      state.registry = registry;
      state.experiments = experiments.experiments;
      state.examples = examples.examples;
      state.exampleExperiments = exampleExperiments.experiments.map((item) => {
        const source = state.examples.flatMap((example) => example.spec.sources || []).find((s) => s.path === item.path);
        return { ...item, label: source?.label || item.label };
      });
      state.saved = saved.specs;
      el("cp-saved-count").textContent = String(state.saved.length);
      el("cp-workspace").textContent = `Workspace · ${registry.workspace}`;
      if (!registry.plotting_available) {
        notice("matplotlib is not installed on the server: install it with pip install 'mlwiz[plots]'.");
      }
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

  window.MLWizCustomPlots = {
    activate: initialize,
    state,
  };
})();
