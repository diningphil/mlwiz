/* Documents as the editor holds them: a figure ({panels: [...]}) or a table.
   hydrate fills every option with its default so controls can bind to it;
   compact drops defaults again, giving the document that is saved and sent. */
(() => {
  const copy = (value) => value === undefined ? undefined : JSON.parse(JSON.stringify(value));
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const name = (item) => item?.plot || item?.table;
  const kind = (document) => document?.table ? "table" : "plot";
  const stored = (data) => Boolean(data?.artifact || data?.evaluation);
  const definitionOf = (registry, item) => registry.routines.find((entry) => entry.name === name(item));

  function defaults(definition) {
    return Object.fromEntries((definition?.params || []).map((field) => [field.name, copy(field.default)]));
  }

  function hydrateItem(item, registry) {
    const definition = definitionOf(registry, item);
    if (!definition) throw new Error(`No plot or table named '${name(item)}'.`);
    item.data = copy(item.data || {});
    item.data.experiments = (item.data.experiments || []).map((source) =>
      typeof source === "string" ? { path: source, label: "" } : { path: source.path, label: source.label || "" });
    if (definition.evaluation && item.data.evaluation !== definition.evaluation) {
      // This plot only shows what one function measured; filters of other data do not apply to it.
      item.data = { evaluation: definition.evaluation, experiments: item.data.experiments };
    }
    item.options = { ...defaults(definition), ...(item.options || {}) };
    if (item.table === "comparison") {
      for (const row of item.options.rows || []) row.data = copy(row.data === undefined ? item.data : row.data);
      item.data = { experiments: [] };
    }
    return item;
  }

  function hydrate(document, registry) {
    const output = copy(document);
    if (output.table) return hydrateItem(output, registry);
    if (!Array.isArray(output.panels) || !output.panels.length) throw new Error("A figure needs at least one plot.");
    output.panels.forEach((panel) => hydrateItem(panel, registry));
    output.style = { ...registry.style_defaults, ...(output.style || {}) };
    output.name ||= "";
    output.description ||= "";
    return output;
  }

  function compactItem(item, registry) {
    const fallback = defaults(definitionOf(registry, item));
    item.options = Object.fromEntries(Object.entries(item.options || {}).filter(([key, value]) => !same(value, fallback[key])));
    if (item.data?.experiments) item.data.experiments = item.data.experiments.filter((source) => source.path);
    for (const key of ["options", "show", "objects", "presentation"]) {
      if (item[key] && !Object.keys(item[key]).length) delete item[key];
    }
    if (item.visible !== false) delete item.visible;
    if (!item.description) delete item.description;
    return item;
  }

  function compact(document, registry) {
    const output = copy(document);
    if (output.table) {
      compactItem(output, registry);
      for (const key of ["name", "description"]) if (!output[key]) delete output[key];
      return output;
    }
    output.panels.forEach((panel) => compactItem(panel, registry));
    output.style = Object.fromEntries(Object.entries(output.style || {}).filter(([key, value]) => !same(value, registry.style_defaults?.[key])));
    for (const key of ["style", "objects"]) if (output[key] && !Object.keys(output[key]).length) delete output[key];
    for (const key of ["name", "description", "xlabel", "ylabel"]) if (!output[key]) delete output[key];
    return output;
  }

  /** A one-panel figure around ``panel``. */
  const figure = (panel, extra = {}) => ({ ...extra, panels: [panel] });

  /** Every experiment a document reads, for search and summaries. */
  function sources(document) {
    const items = document.panels || [document];
    return [...new Set(items.flatMap((item) => (item.data?.experiments || []).map((source) =>
      typeof source === "string" ? source : source.label || source.path)))];
  }

  window.MLWizAnalysisDocuments = { copy, same, name, kind, stored, hydrate, compact, figure, sources };
})();
