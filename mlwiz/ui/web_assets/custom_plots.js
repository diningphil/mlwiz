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
    savedGroups: { plot: true, table: true },
    inputCatalog: [],
    section: "examples",
    document: null,
    get view() { return this.document?.views ? this.document.views[this.viewIndex] : this.document; },
    set view(value) { if (this.document?.views) this.document.views[this.viewIndex] = value; else this.document = value; },
    get figure() { return this.document?.views ? this.document : null; },
    viewIndex: 0,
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

  const model = window.MLWizAnalysisDocuments;
  const viewName = model.name;
  const viewKind = model.kind;
  const hasStored = model.stored;
  function currentView() { return model.compact(state.view, state.registry, state.figure || {}); }
  function currentDocument() { return model.compact(state.document, state.registry); }

  function openDocument(document, { examples = false, savedId = null, touched = null, viewIndex = 0 } = {}) {
    try { state.document = model.hydrate(document, state.registry); }
    catch (error) { notice(error); return false; }
    state.viewIndex = state.document.views?.[viewIndex] ? viewIndex : 0;
    clearTimeout(state.renderTimer);
    state.renderToken += 1;
    el("cp-preview").replaceChildren();
    state.examplesMode = examples;
    state.savedId = savedId;
    const selected = document.views ? document.views[state.viewIndex] : document;
    state.touched = new Set(touched || Object.keys(selected.options || {}));
    state.preferred = new Map();
    state.context = emptyContext;
    state.contextView = null;
    state.contextKey = "";
    persist();
    renderForm();
    refreshEditorContext();

    return true;
  }

  function persist() {
    if (!state.view) return;
    try {
      localStorage.setItem(storageKey, JSON.stringify({ document: currentDocument(), examples: state.examplesMode, savedId: state.savedId, viewIndex: state.viewIndex, touched: [...state.touched] }));
    } catch (_error) {
      // Storage may be disabled; the editor still works for this session.
    }
  }

  function restore() {
    try {
      const stored = JSON.parse(localStorage.getItem(storageKey) || "null");
      if (stored?.document && (stored.document.views || stored.document.plot || stored.document.table || routine(viewName(stored.document)))) {
        return openDocument(stored.document, { examples: stored.examples, savedId: stored.savedId, viewIndex: stored.viewIndex || 0, touched: stored.touched });
      }
    } catch (_error) {
      // Fall back to a new document below.
    }
    return false;
  }

  function newDocument() {
    const first = state.registry.routines.find((item) => item.name === "trajectory") ||
      state.registry.routines.find((item) => item.kind !== "evaluator");
    openDocument({[first.kind]: first.name, data: {experiments: currentExperimentSources()}});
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
    const definition = routine(viewName(state.view));
    if (!definition || !contextReady()) return [];
    const changes = [];
    let restored = false;
    for (const field of definition.params) {
      const preferred = state.preferred.get(field.name);
      if (preferred !== undefined && valueValid(field, preferred)) {
        state.view.options[field.name] = clone(preferred);
        state.touched.add(field.name);
        state.preferred.delete(field.name);
        restored = true;
        continue;
      }
      const current = state.view.options[field.name];
      if (!state.touched.has(field.name)) {
        const derived = derivedValue(field);
        if (derived !== undefined && valueValid(field, derived) && !same(derived, current)) {
          state.view.options[field.name] = derived;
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
        state.view.options[field.name] = replacement;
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
    updateDocumentPreview();
    return changes;
  }

  function display(value) {
    if (Array.isArray(value)) return value.length ? value.join(", ") : "(none)";
    if (value === "" || value === null || value === undefined) return "(automatic)";
    return String(value);
  }

  async function refreshContext() {
    const active=state.view;
    if (!active) return false;
    if(active.table==="comparison") {
      state.context=emptyContext;state.contextView=active;state.contextPending=false;return true;
    }
    const paths=active.data.experiments.map(source=>source.path).filter(Boolean);
    const scope=active.options.scope || "final_runs", examples=state.examplesMode;
    const key=JSON.stringify([examples,scope,active.data]);
    if(key===state.contextKey && state.contextView===active)return !state.contextPending;
    const request=++state.contextRequest;
    state.contextKey=key;state.contextView=active;state.contextPending=true;
    state.context=emptyContext;renderContextInfo();
    const current=()=>state.view===active && state.contextRequest===request &&
      key===JSON.stringify([state.examplesMode,active.options.scope || "final_runs",active.data]);
    if(!paths.length && !hasStored(active.data)) {
      state.contextPending=false;return true;
    }
    const query=new URLSearchParams({scope});
    paths.forEach(path=>query.append("source",path));
    if(examples)query.set("examples","1");
    try {
      const payload=hasStored(active.data)
        ? await post("/api/analysis/input-context",{data:clone(active.data),scope,examples})
        : await api(`/api/analysis/context?${query}`);
      if(!current())return false;
      if(payload.available_scopes?.length && !payload.available_scopes.includes(scope) &&
         routine(viewName(active)).params.some(field=>field.name==="scope")) {
        active.options.scope=payload.available_scopes[0];
        state.touched.add("scope");state.contextKey="";state.contextPending=false;
        return refreshContext();
      }
      // Stored row selection belongs to data, so it survives a change of plot type.
      const legacy=(payload.data_filters || []).filter(column=>column.name in (active.options.where || {}));
      if(legacy.length) {
        active.data.where ||= {};
        for(const column of legacy) {
          if(!(column.name in active.data.where))active.data.where[column.name]=clone(active.options.where[column.name]);
          delete active.options.where[column.name];
        }
        state.contextKey="";state.contextPending=false;
        return refreshContext();
      }
      state.context=payload;
    } catch(error) {
      if(!current())return false;
      state.context=emptyContext;notice(error);
      state.contextPending=false;renderContextInfo();return false;
    }
    state.contextPending=false;renderContextInfo();return true;
  }

  function refreshEditorContext({autoOnly=false}={}) {
    const active=state.view;
    return refreshContext().then(ready=>{
      if(!ready || state.view!==active)return;
      reconcile();
      renderDataFilters();
      if(!autoOnly || el("cp-auto").checked)scheduleRender(0);
    });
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
   * has. Compatible axes and presentation settings stay with the view.
   */
  function switchRoutine(name, { template = null } = {}) {
    const next = routine(name);
    if (!next) return;
    if (state.figure && next.kind !== "plot") { notice("Choose a plot for this figure panel. Open tables separately."); return; }
    clearTimeout(state.renderTimer);
    state.renderToken += 1;
    const previous = routine(viewName(state.view));
    const params = defaultsFor(next);
    const touched = new Set();
    const kept = [];
    if (template) {
      for (const [key, value] of Object.entries(template.options || {})) {
        if (key in params && !["x_values", "series"].includes(key)) {
          params[key] = clone(value);
          touched.add(key);
        }
      }
    } else if (previous && state.view) {
      for (const field of next.params) {
        const old = previous.params.find((item) => item.name === field.name);
        const selectionField=["scope","outer_folds","configs","where","winner_only"].includes(field.name);
        if (!old || (!selectionField && !state.touched.has(field.name)) || old.type !== field.type) continue;

        const value = state.view.options[field.name];
        if (field.choices && (Array.isArray(value) ? value : [value]).some(item => !field.choices.includes(item))) continue;
        params[field.name] = clone(value);
        touched.add(field.name);
        kept.push(field.label);
      }
    }
    const data = clone(template?.data || state.view?.data || {experiments: currentExperimentSources()});
    state.view = {
      [next.kind]: name,
      name: template?.name ?? state.view?.name ?? "",
      description: template?.description ?? state.view?.description ?? "",
      visible: template?.visible ?? state.view?.visible ?? true,
      show: clone(template?.show ?? state.view?.show ?? {}),
      objects: clone(template?.objects ?? state.view?.objects ?? {}),
      data,
      options: params,
      style: { ...(state.view?.style || state.registry.style_defaults), ...(template?.style || {}) },
    };
    state.touched = touched;
    state.preferred = new Map();
    if (!state.figure) state.savedId = null;
    notice(kept.length ? `Kept from the previous plot: ${kept.join(", ")}. Other fields were filled from the experiments.` : "", "info");
    renderForm();
    state.contextKey = "";
    refreshEditorContext();
  }

  function applyTemplate(item) {
    closePicker();
    if (state.figure) {
      gridEditor.replaceSelected(item.document, {keepData: !item.saved});
      showSection("editor");
      return;
    }

    if (item.saved) {
      openDocument(item.document, { savedId: item.id });
      showSection("editor");
      return;
    }
    const hasExperiments = state.experiments.length > 0;
    if (!hasExperiments || hasStored(item.document.data) || item.document.views) {
      openDocument(item.document, { examples: true });
    } else {
      if (state.examplesMode) {
        state.examplesMode = false;
        state.view = state.view ? { ...state.view, sources: currentExperimentSources() } : null;
      }
      switchRoutine(item.routine, { template: item.document });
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
    if (section === "editor" && !state.view) {
      if (!restore()) newDocument();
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
        document: { [definition.kind]: definition.name },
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
      const result = await post("/api/analysis/render", { document: example.document, examples: true, format: "svg" });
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
        routine: viewName(record.document) || record.document.plot || record.document.table || "figure",
        kind: viewKind(record.document) || (record.document.table ? "table" : "plot"),
        title: record.document.views ? "Combined figure" : (routine(viewName(record.document) || record.document.plot || record.document.table)?.title || "Saved view"),
        name: record.document.name || record.id,
        description: (record.document.data?.experiments || []).map((source) => source.label || source.path).join(", "),
        document: record.document,
      })).filter(matches);
      const grid = make("div", "cp-gallery");
      for (const item of items) grid.append(card(item, { onClick: applyTemplate }));
      body.append(items.length ? grid : make("p", "cp-empty", "Nothing saved yet."));
      return;
    }
    note.textContent = state.pickerTier === "special"
      ? "Routines from project plugins and command-line evaluators. They may need artifacts beyond the standard MLWiz results."
      : state.examplesMode || !state.view?.data.experiments?.length
        ? "Templates are shown on synthetic data."
        : `Faded templates need something the selected experiments (${state.view.data.experiments.map((s) => s.label || s.path).join(", ")}) do not contain.`;
    const items = templateItems().filter((item) => item.tier === state.pickerTier && matches(item));
    for (const [category, group] of groupedByCategory(items)) {
      body.append(make("h3", "cp-category", category));
      const grid = make("div", "cp-gallery");
      for (const item of group) {
        grid.append(card(item, { onClick: applyTemplate, unmet: requirements[item.routine] || [], current: item.routine === viewName(state.view) }));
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

  function useOnCurrent(document) {
    if (!state.experiments.length) {
      notice("No experiment found under the dashboard root.");
      return;
    }
    if (document.views) {
      const document = clone(document);
      const experiments = currentExperimentSources();
      document.data = { experiments };
      for (const view of document.views) view.data = { experiments };
      openDocument(document);
      showSection("editor");
      notice("Every panel now uses the current experiment. Check quantities and grouping before saving.", "info");
      return;
    }
    state.examplesMode = false;
    const nativeView = clone(document);
    nativeView.data = {experiments: currentExperimentSources()};
    switchRoutine(viewName(nativeView), {template: nativeView});
    if (hasStored(document.data)) notice("Select your stored measurements in Data.", "info");
    showSection("editor");
  }

  // ------------------------------------------------------------------ //
  // Form
  // ------------------------------------------------------------------ //

  function renderForm() {
    const definition = routine(viewName(state.view));
    if(el("cp-view-type-title"))el("cp-view-type-title").textContent=definition.kind==="table" ? "Table" : "Plot";
    el("cp-choose").textContent=definition.kind==="table" ? "Choose table…" : "Choose plot…";
    if(el("cp-publication-style"))el("cp-publication-style").hidden=definition.kind==="table";
    renderFigureControls();
    el("cp-panel-data-title").textContent="Data";
    el("cp-panel-data-help").textContent="Choose a measurement source, then filter the rows for this plot.";
    el("cp-routine-title").textContent = definition.title;
    el("cp-routine-meta").textContent = [definition.kind, definition.category, definition.tier === "special" ? `special · ${definition.origin}` : ""].filter(Boolean).join(" · ");
    el("cp-routine-description").textContent = definition.description;
    el("cp-name").parentElement.hidden=!!state.figure;
    if(el("cp-description"))el("cp-description").parentElement.hidden=!!state.figure;
    el("cp-name").value = state.view.name;
    if (el("cp-description")) el("cp-description").value = state.view.description || "";
    el("cp-example-banner").hidden = !state.examplesMode;
    renderHelp(definition);
    el("cp-panel-data").hidden=viewName(state.view)==="comparison";
    if(viewName(state.view)!=="comparison"){renderInputs();renderSources();}
    tableBuilder.render();
    renderFields(definition);
    renderStyle();
    tableEditor.render();
    renderDownloads(definition.kind);
    updateDocumentPreview();
  }

  const gridEditor = window.MLWizAnalysisGrid.create({
    state, el, make, model, currentDocument, openDocument, changed, openPicker, switchRoutine, notice
  });
  const tableBuilder=window.MLWizAnalysisTableBuilder?.create({state,el,make,currentDocument,openDocument,changed,post,api,notice}) || {render(){},receive(){}};
  const tableEditor=window.MLWizAnalysisTables?.create({state,el,make,currentDocument,changed}) || {render(){},receive(){}};
  function renderFigureControls() { gridEditor.render(); }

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
    const active = state.view, examples = state.examplesMode;
    try {
      const result = await api("/api/analysis/inputs" + (examples ? "?examples=1" : ""));
      if (state.view !== active || examples !== state.examplesMode) return;
      target.replaceChildren();
      state.inputCatalog=result.inputs || [];
      gridEditor.updateDataSummary();
      const label = make("label","cp-field");
      label.append(make("span", "", "Measurement source"));
      const search=document.createElement("input");
      search.type="search";search.placeholder="Search sources or measurements";
      search.setAttribute("aria-label","Search measurement sources");
      const searchLabel=make("label","cp-field");searchLabel.append(make("span","","Find a source"),search);
      target.append(searchLabel);
      const select = document.createElement("select");
      select.append(new Option("Experiment results", ""));
      const entries = (result.inputs || []).filter(item=>(item.schema.kind==="records")===(viewName(active)==="records")).filter(item=>!item.superseded_by || item.data.artifact===active.data.artifact).filter((item,index,all) =>
        all.findIndex((other) => same(other.data,item.data)) === index);
      const selected = entries.findIndex((item) =>
        item.data.artifact === active.data.artifact && item.data.evaluation === active.data.evaluation &&
        same(item.data.parameters || {},active.data.parameters || {}));
      const title=item=>item.provenance?.title || item.provenance?.label || item.data.artifact || item.data.evaluation;
      function fillDatasets() {
        select.replaceChildren(new Option("Experiment results",""));
        const terms=search.value.toLocaleLowerCase().trim().split(/\s+/).filter(Boolean);
        entries.forEach((item,index)=>{
          const text=[title(item),item.data.artifact,item.data.evaluation,item.provenance?.description,
            ...Object.entries(item.schema.quantities || {}).flatMap(([key,meta])=>[key,meta.label])].join(" ").toLocaleLowerCase();
          if(index===selected || terms.every(term=>text.includes(term)))select.append(new Option(
            (item.data.artifact ? "Recorded data · " : "Evaluator output · ")+title(item),String(index)));
        });
        if(hasStored(active.data) && selected<0)select.append(new Option("Stored data unavailable","missing"));
        select.value=hasStored(active.data) ? (selected<0 ? "missing" : String(selected)) : "";
      }
      search.addEventListener("input",fillDatasets);fillDatasets();
      select.setAttribute("aria-label","Measurement source");
      select.addEventListener("change", () => {
        if (state.view !== active) return;
        if (select.value === "missing") return;
        const entry = entries[Number(select.value)];
        active.data = select.value === "" ? {experiments: currentExperimentSources()} : clone(entry.data);
        active.data.experiments ||= [];
        if(active.table && active.presentation) {
          for(const name of ["columns","labels","formats","where","pivot","sort","group_by","search"])
            delete active.presentation[name];
        }
        // A new source gets fresh data bindings; shared mark and venue styling stays.
        resetDataBindings(["where","configs","outer_folds","xmin","xmax","ymin","ymax","xlabel","ylabel","xticks","yticks","reference_lines","point_labels","series_styles"]);
        const definition=routine(viewName(active));
        if(definition.params.some(field=>field.name==="spread"))active.options.spread=entry?.schema.kind==="summary" ? "stored" : clone(definition.params.find(field=>field.name==="spread").default);
        if(definition.params.some(field=>field.name==="level"))active.options.level=entry?.schema.kind==="summary" ? "config" : "run";
        if(entry?.schema.kind==="summary" && definition.params.some(field=>field.name==="show_runs"))active.options.show_runs=false;
        delete active.objects;
        if (active.data.evaluation) {
          const experiment = experimentList().find((item) => item.path.split("/").pop() === entry.source?.split("/").pop());
          active.data.experiments = experiment ? [{path:experiment.path,label:experiment.label}] : currentExperimentSources();
        }
        state.contextKey = "";
        renderInputs(); renderSources(); changed("data",{context:true});
      });
      label.append(select); target.append(label);
      const entry = entries[selected];
      if (entry && Object.keys(entry.schema.coordinates || {}).length) {
        const coordinate = make("label","cp-field");
        coordinate.append(make("span","","Coordinate"));
        const control = document.createElement("select");
        for (const [name,meta] of Object.entries(entry.schema.coordinates)) control.append(new Option(meta.label || name,name));
        control.setAttribute("aria-label","Coordinate for this plot");
        control.value = active.data.coordinate || Object.keys(entry.schema.coordinates)[0];
        control.addEventListener("change",() => {if(state.view!==active)return;active.data.coordinate=control.value; changed("data",{context:true});});
        coordinate.append(control); target.append(coordinate);
      }
      if (entry) {
        const filters=make("div","cp-data-filters");filters.id="cp-data-filters";
        target.append(filters);renderDataFilters();
      }
      if (entry) target.append(make("p","cp-help",entry.schema.kind === "summary" ?
        "Stored means and uncertainty are preserved." : "Stored observations use standard views. Opening a view never runs an evaluator."));
    } catch (error) { if (state.view === active) notice(error); }
  }

  function renderDataFilters() {
    const target=el("cp-data-filters"), active=state.view;
    if(!target || !active || state.contextView!==active)return;
    target.replaceChildren();
    const columns=state.context.data_filters || [];
    if(!columns.length)return;
    target.append(make("strong","","Filter measurements"),
      make("p","cp-help","Choose rows within this source, such as a benchmark dataset or cohort. Only this plot is affected."));
    const mapping={};
    // Show older saved routine filters too, so no existing binding is invisible.
    for(const column of columns)if(column.name in (active.options.where || {}))mapping[column.name]=clone(active.options.where[column.name]);
    Object.assign(mapping,active.data.where || {});
    const write=next=>{
      if(state.view!==active)return;
      active.data.where=clone(next);
      for(const column of columns)if(column.name in (active.options.where || {}))delete active.options.where[column.name];
      if(!Object.keys(active.data.where).length)delete active.data.where;
      changed("data",{context:true});renderDataFilters();gridEditor.updateDataSummary();
    };
    for(const [name,wanted] of Object.entries(mapping)) {
      const column=columns.find(item=>item.name===name);
      const row=make("label","cp-data-filter");
      row.append(make("span","",column?.label || name));
      const select=document.createElement("select");
      select.setAttribute("aria-label","Data filter: "+name);
      select.multiple=Array.isArray(wanted);if(select.multiple)select.size=4;
      if(!select.multiple)select.append(new Option("All values","__all__"));
      const selected=Array.isArray(wanted) ? wanted : [wanted];
      const values=[...(column?.values || [])];
      for(const value of selected)if(!values.some(item=>same(item,value)))values.push(value);
      for(const value of values) {
        const option=new Option(String(value),JSON.stringify(value));
        option.selected=selected.some(item=>same(item,value));select.append(option);
      }
      select.addEventListener("change",()=>{
        const next={...mapping};
        if(select.multiple) {
          const values=Array.from(select.selectedOptions).map(option=>JSON.parse(option.value));
          if(values.length)next[name]=values;else delete next[name];
        } else if(select.value==="__all__")delete next[name];
        else next[name]=JSON.parse(select.value);
        write(next);
      });
      const multiple=make("button","cp-small",select.multiple ? "Choose one" : "Choose several");
      multiple.type="button";multiple.addEventListener("click",()=>write({...mapping,[name]:select.multiple ? selected[0] : selected}));
      const remove=make("button","cp-small","Remove filter");
      remove.type="button";remove.addEventListener("click",()=>{const next={...mapping};delete next[name];write(next);});
      row.append(select,multiple,remove);target.append(row);
    }
    const add=document.createElement("select");
    add.setAttribute("aria-label","Add data filter");
    add.append(new Option("Add a data filter…",""));
    for(const column of columns)if(!(column.name in mapping))add.append(new Option(column.label,column.name));
    add.addEventListener("change",()=>{
      const column=columns.find(item=>item.name===add.value);
      if(column)write({...mapping,[column.name]:column.values[0]});
    });
    target.append(add);
  }

  function renderSources() {
    const container = el("cp-sources");
    container.replaceChildren();
    const experiments = experimentList();
    el("cp-add-source").hidden=viewName(state.view)==="records";
    state.view.data.experiments.forEach((source, index) => {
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
        renderFields(routine(viewName(state.view)));
      });
      const remove = make("button", "cp-icon", "×");
      remove.type = "button";
      remove.title = "Remove experiment";
      remove.addEventListener("click", () => {
        state.view.data.experiments.splice(index, 1);
        renderSources();
        changed("data", { context: true });
      });
      row.append(select, label, remove);
      container.append(row);
    });
  }

  function sourceLabels() {
    return state.view.data.experiments.map((source) => source.label || (source.path || "").split("/").pop());
  }

  function renderFields(definition) {
    const container = el("cp-dynamic-sections");
    const openState = new Map([...container.querySelectorAll("details[data-section]")].map((node) => [node.dataset.section, node.open]));
    container.replaceChildren();
    if(definition.name==="comparison")return;
    for (const entry of definition.layout || []) {
      const fields = definition.params.filter((field) => (field.section || "data") === entry.section);
      if (!fields.length) continue;
      const customized = fields.some((field) => !same(state.view.options[field.name], field.default));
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

  function resetDataBindings(names) {
    const definition=routine(viewName(state.view));
    for(const name of names) {
      const field=definition.params.find(field=>field.name===name);
      if(field){state.view.options[name]=clone(field.default);state.touched.delete(name);state.preferred.delete(name);}
    }
  }

  function setParam(field, value) {
    if(!same(state.view.options[field.name],value)) {
      const valueQuantity=["quantities","quantity","y_quantity"].includes(field.name);
      const axis=field.name==="x_quantity" ? (state.view.options.horizontal ? "y" : "x")
        : valueQuantity ? (state.view.options.horizontal ? "x" : "y") : null;
      if(axis) {
        resetDataBindings([axis+"min",axis+"max",axis+"label",axis+"ticks","reference_lines","point_labels"]);
        for(const [key,style] of Object.entries(state.view.objects || {})) {
          if(key.endsWith("/"+axis+"label")){delete style.text;if(!Object.keys(style).length)delete state.view.objects[key];}
        }
      }
    }
    state.view.options[field.name] = value;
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
        renderFields(routine(viewName(state.view)));
      }
      if (field.type === "int") next = Number(next);
      setParam(field, next);
    });
    return select;
  }

  function fieldControl(field) {
    const value = state.view.options[field.name];
    if (field.widget === "series_styles") {
      const grouping=state.view.options.group_by || state.view.options.color_by || [];
      const labels=grouping.length===1 && grouping[0]==="source" ? state.context.sources || [] : [];
      const wrapper=make("div","cp-field cp-wide");
      wrapper.append(make("span","",field.label),window.MLWizAnalysisSeries.control({
        value,labels,onChange:next=>setParam(field,next),make
      }));
      return wrapper;
    }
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
        renderFields(routine(viewName(state.view)));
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
      renderFields(routine(viewName(state.view)));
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
        renderFields(routine(viewName(state.view)));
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
      renderFields(routine(viewName(state.view)));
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
    const style = state.view.style;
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
      ? [["png","PNG"],["svg","SVG"],["pdf","PDF"],["html","HTML"],["latex", "LaTeX"], ["markdown", "Markdown"], ["csv", "CSV data"], ["table-csv","CSV table"], ["json", "Spec"], ["script", "Python"]]
      : [["pdf", "PDF"], ["png", "PNG"], ["svg", "SVG"], ["csv", "CSV data"], ["json", "Spec"], ["script", "Python"]];
    for (const [format, label] of formats) {
      const button = make("button", "", label);
      button.type = "button";
      button.addEventListener("click", () => download(format));
      container.append(button);
    }
  }

  function updateDocumentPreview() {
    el("cp-spec-json").textContent = JSON.stringify(currentDocument(), null, 2);
  }

  function changed(stage, { context = false } = {}) {
    state.renderToken += 1;
    el("cp-preview").classList.remove("cp-busy");
    persist();
    updateDocumentPreview();
    gridEditor.updateDataSummary();
    if (context) {
      refreshEditorContext({autoOnly:true});
      return;
    }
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
    if (!info || !info.stored) return "";
    const when = new Date(info.stored * 1000).toLocaleString();
    if (info.computed) return ` · data fetched from the experiments and stored ${when}`;
    return ` · stored data from ${when}${info.outdated ? " (results changed since; Refresh data to update)" : ""}`;
  }

  const waitForRender = () => new Promise((resolve) => setTimeout(resolve, 500));
  const jobRunning = (job) => ["running", "cancelling"].includes(job.status);

  function showResult(result, target, { thumbnail = false, snapshot = null } = {}) {
    if(result.kind==="table" && snapshot){tableEditor.receive(result,snapshot);tableBuilder.receive(result,snapshot);}
    target.replaceChildren();
    if(thumbnail && result.preview) {
      const image=document.createElement("img");image.alt="Rendered table preview";image.src=result.preview;
      target.append(image);return;
    }
    if (result.kind === "plot") {
      if (snapshot && window.MLWizAnalysisInteraction?.mount({
        target,result,isCurrent:()=>same(currentDocument(),snapshot),notice,
        apply:(object,patch,reset)=>{
          const next=window.MLWizAnalysisInteraction.patchDocument(currentDocument(),object,patch,reset);
          state.objectUndo={before:clone(snapshot),after:clone(next)};
          openDocument(next,{examples:state.examplesMode,savedId:state.savedId,viewIndex:object.view_index ?? state.viewIndex});
        }
      })) return;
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

  async function renderPreview(force = false, refresh = false) {
    if (!state.view) return;
    const token = ++state.renderToken;
    const document = currentDocument();
    const status = el("cp-status");
    if (!document.views && document.table!=="comparison" && !document.data.experiments?.length && !hasStored(document.data)) {
      status.textContent = "Add an experiment to render.";
      return;
    }
    status.textContent = refresh ? "Fetching data from the experiments…" : "Rendering…";
    el("cp-preview").classList.add("cp-busy");
    try {
      let { job } = await post("/api/analysis/jobs/start", {
        mode: "editor", document: document, examples: state.examplesMode, reuse: !force, refresh,
      });
      while (jobRunning(job)) {
        if (token !== state.renderToken) return;
        await waitForRender();
        ({ job } = await api(`/api/analysis/jobs?id=${encodeURIComponent(job.id)}`));
      }
      if (token !== state.renderToken) return;
      if (!job.result) throw new Error(job.errors.map((e) => e.message).join("\n") || "Render cancelled.");
      showResult(job.result, el("cp-preview"), {snapshot: document});
      el("cp-warnings").replaceChildren(...job.result.warnings.map((message) => make("li", "", message)));
      status.textContent = `${job.result.rows.toLocaleString()} data rows · Rendered${dataState(job.result.data_info)}`;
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
        body: JSON.stringify({ document: currentDocument(), examples: state.examplesMode,
          format:format==="table-csv" ? "csv" : format, ...(format==="table-csv" ? {data:false} : {}) }),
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

  const {cancelRenderAll, watchBulkRender, updateBulkButtons, renderAllSaved, reconnectBulkRender} =
    window.MLWizAnalysisJobs.create({state, el, post, api, make, same, notice, errorText, renderSaved, loadSaved});

  async function loadSaved() {
    try {
      const payload = await api("/api/analysis/items");
      state.saved = payload.items;
      el("cp-saved-count").textContent = String(state.saved.length);
      renderSaved();
    } catch (error) {
      notice(error);
    }
  }

  function savedSearchText(document) {
    const data = document.data || {};
    const options = document.options || {};
    return [
      document.name, document.description, document.plot, document.table,
      data.artifact, data.evaluation,
      ...(data.experiments || []).map(source => typeof source === "string" ? source : [source.label, source.path].join(" ")),
      options.x_quantity, options.y_quantity, ...(options.quantities || []),
      ...(document.views || []).map(savedSearchText),
    ].filter(Boolean).join(" ").toLocaleLowerCase();
  }

  function renderSaved() {
    updateBulkButtons();
    const list = el("cp-saved-list");
    const query = el("cp-saved-search").value.trim().toLocaleLowerCase();
    const terms = query.split(/\s+/).filter(Boolean);
    const matches = state.saved.filter(record => {
      const text = record.id.toLocaleLowerCase() + " " + savedSearchText(record.document);
      return terms.every(term => text.includes(term));
    });
    el("cp-saved-results").textContent = query
      ? `${matches.length} of ${state.saved.length} saved items match`
      : `${state.saved.length} saved item${state.saved.length === 1 ? "" : "s"}`;
    list.replaceChildren();
    if (!state.saved.length) {
      list.append(make("p", "cp-empty", "Nothing saved yet. Render something in the editor and press Save."));
      return;
    }
    const groupKind = record => record.document.views ? "plot" : viewKind(record.document);
    for (const [kind, title] of [["plot", "Plots"], ["table", "Tables"]]) {
      const total = state.saved.filter(record => groupKind(record) === kind).length;
      if (!total) continue;
      const records = matches.filter(record => groupKind(record) === kind);
      const group = make("details", "cp-saved-group");
      group.open = query ? records.length > 0 : state.savedGroups[kind];
      group.addEventListener("toggle", () => {
        // Ignore queued events from groups replaced during a preview refresh.
        if (!query && Array.from(list.children).includes(group)) state.savedGroups[kind] = group.open;
      });
      group.append(make("summary", "", `${title} (${query ? records.length + " of " : ""}${total})`));
      const rows = make("div", "cp-saved-group-items");
      for (const record of records) rows.append(savedRow(record));
      if (!records.length) rows.append(make("p", "cp-empty", "No matching " + title.toLowerCase() + "."));
      group.append(rows);
      list.append(group);
    }
    if (!matches.length) list.append(make("p", "cp-empty", "No saved items match your search."));
  }

  function savedRow(record) {
    const row = make("div", "cp-saved-row");
    const preview = make("div", "cp-saved-preview");
    if (record.preview) {
      const image = document.createElement("img");
      image.src = record.preview.image;
      image.alt = `Preview of ${record.document.name || record.id}`;
      image.loading = "lazy";
      preview.title = `Last rendered ${new Date(record.preview.rendered * 1000).toLocaleString()}`;
      preview.append(image);
    } else {
      preview.append(make("span", "", (viewKind(record.document) === "table" || record.document.table) ? "Table" : "Not rendered yet"));
    }
    const info = document.createElement("div");
    const sources = (record.document.data?.experiments || []).map((source) => source.label || source.path || source).join(", ");
    info.append(
      make("strong", "", record.document.name || record.id),
      make("small", "", `${record.document.views ? "Figure" : viewKind(record.document) || (record.document.table ? "table" : "plot")} · ${viewName(record.document) || record.document.plot || record.document.table || (record.document.views.length + " panels")} · ${sources} · updated ${new Date(record.updated * 1000).toLocaleString()}`),
    );
    const open = make("button", "", "Open");
    open.type = "button";
    open.addEventListener("click", () => {
      openDocument(record.document, { savedId: record.id });
      showSection("editor");
    });
    const duplicate = make("button", "", "Duplicate");
    duplicate.type = "button";
    duplicate.addEventListener("click", () => {
      openDocument({ ...record.document, name: `${record.document.name || record.id} (copy)` });
      showSection("editor");
    });
    const remove = make("button", "cp-danger", "Delete");
    remove.type = "button";
    remove.addEventListener("click", async () => {
      if (!confirm(`Delete '${record.document.name || record.id}' from the workspace?`)) return;
      await post("/api/analysis/items/delete", { id: record.id });
      if (state.savedId === record.id) state.savedId = null;
      loadSaved();
    });
    row.append(preview, info, open, duplicate, remove);
    return row;
  }

  async function save(asNew) {
    if (state.examplesMode) {
      notice("Examples run on synthetic data. Use 'Use on current experiment' before saving.", "info");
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
    el("cp-saved-search").addEventListener("input", renderSaved);
    el("cp-name").addEventListener("change", () => {
      state.view.name = el("cp-name").value;
      changed("draw");
    });
    el("cp-description").addEventListener("change", () => {
      state.view.description = el("cp-description").value;
      changed("draw");
    });
    el("cp-add-source").addEventListener("click", () => {
      const used = new Set(state.view.data.experiments.map((source) => source.path));
      const next = experimentList().find((experiment) => !used.has(experiment.path)) || experimentList()[0];
      state.view.data.experiments.push({ path: next?.path || "", label: next?.label || "" });
      renderSources();
      changed("data", { context: true });
    });
    el("cp-undo-object-style").addEventListener("click",()=>{
      if(!state.objectUndo){notice("No object style edit to undo.","info");return;}
      const undo=state.objectUndo;
      if(!same(currentDocument(),undo.after)){notice("The figure changed after that style edit. Use Reset clicked-object styles to clear styling on the current figure.","info");return;}
      state.objectUndo=null;
      openDocument(undo.before,{examples:state.examplesMode,savedId:state.savedId,viewIndex:state.viewIndex});
    });
    el("cp-reset-object-styles").addEventListener("click",()=>{
      if(!state.document)return;
      const before=currentDocument(),next=clone(before);
      delete next.objects;for(const view of next.views || [])delete view.objects;
      state.objectUndo={before,after:clone(next)};
      openDocument(next,{examples:state.examplesMode,savedId:state.savedId,viewIndex:state.viewIndex});
    });
    el("cp-render").addEventListener("click", () => scheduleRender(0, true));
    el("cp-refresh-data").addEventListener("click", () => scheduleRender(0, true, true));
    el("cp-render-all").addEventListener("click", () => renderAllSaved(false));
    el("cp-render-missing").addEventListener("click", () => renderAllSaved(true));
    el("cp-cancel-render-all").addEventListener("click", cancelRenderAll);
    el("cp-save").addEventListener("click", () => save(false));
    el("cp-save-new").addEventListener("click", () => save(true));
    el("cp-copy-spec").addEventListener("click", () => navigator.clipboard?.writeText(JSON.stringify(currentDocument(), null, 2)));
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
        api("/api/analysis/items"),
      ]);
      state.registry = registry;
      state.experiments = experiments.experiments;
      state.examples = examples.examples;
      state.exampleExperiments = exampleExperiments.experiments.map((item) => {
        const source = state.examples.flatMap((example) => example.document.data?.experiments || []).find((s) => s.path === item.path);
        return { ...item, label: source?.label || item.label };
      });
      state.saved = saved.items;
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
