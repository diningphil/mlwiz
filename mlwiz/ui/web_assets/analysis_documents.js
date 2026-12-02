/* Authoring documents are independent of editor widgets and render jobs. */
(() => {
  const copy = (value) => JSON.parse(JSON.stringify(value));
  function toSpec(view, shared = {}) {
    const data = view.data || shared.data || {};
    const kind = view.table ? "table" : "plot";
    const spec = {kind, routine: view[kind], name: view.name || "", notes: view.description || "",
      sources: copy(data.experiments || []), params: copy(view.options || {}),
      style: {...(shared.style || {}), ...(view.style || {})}};
    const stored = data.artifact ? "artifact" : data.evaluation ? "evaluation" : null;
    if (stored) {
      spec.input = {kind: stored, name: data[stored]};
      for (const [from, to] of [["parameters", "params"], ["coordinate", "x"], ["where", "where"]])
        if (data[from] !== undefined) spec.input[to] = copy(data[from]);
    }
    return spec;
  }
  function fromSpec(spec) {
    if (spec.views || spec.plot || spec.table) return copy(spec);
    const view = {[spec.kind || "plot"]: spec.routine};
    for (const [from, to] of [["name", "name"], ["notes", "description"], ["params", "options"], ["style", "style"]])
      if (spec[from] && (typeof spec[from] !== "object" || Object.keys(spec[from]).length)) view[to] = copy(spec[from]);
    const data = {};
    if (spec.sources?.length) data.experiments = copy(spec.sources);
    if (spec.input) {
      data[spec.input.kind] = spec.input.name;
      for (const [from, to] of [["params", "parameters"], ["x", "coordinate"], ["where", "where"]])
        if (spec.input[from] !== undefined) data[to] = copy(spec.input[from]);
    }
    if (Object.keys(data).length) view.data = data;
    return view;
  }
  window.MLWizAnalysisDocuments = {toSpec, fromSpec};
})();
