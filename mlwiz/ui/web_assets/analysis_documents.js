/* Native document operations. Editor state, saved items and HTTP use this shape. */
(() => {
  const copy = (value) => value === undefined ? undefined : JSON.parse(JSON.stringify(value));
  const name = (view) => view?.plot || view?.table;
  const kind = (view) => view?.table ? "table" : "plot";
  const stored = (data) => Boolean(data?.artifact || data?.evaluation);
  function hydrate(document, registry) {
    const output = copy(document);
    const expand = (view, shared = {}) => {
      const definition = registry.routines.find((item) => item.name === name(view));
      if (!definition) throw new Error("Unregistered view: " + name(view));
      const defaults = Object.fromEntries(definition.params.map((field) => [field.name, copy(field.default)]));
      view.name ||= "";
      view.description ||= "";
      view.data = copy(view.data === undefined ? (shared.data || {}) : (view.data || {}));
      view.data.experiments = (view.data.experiments || []).map((item) =>
        typeof item === "string" ? {path: item, label: ""} : {path: item.path, label: item.label || ""});
      view.options = {...defaults, ...(view.options || {})};
      if(view.table==="comparison") {
        for(const row of view.options.rows || [])row.data=copy(row.data===undefined ? view.data : row.data);
        view.data={experiments:[]};
      }

      view.style = {...registry.style_defaults, ...(shared.style || {}), ...(view.style || {})};
    };
    if (output.views) {
      output.views.forEach((view) => expand(view, output));
      // A figure-level data block is only an import default, never a live link.
      delete output.data;
    }
    else expand(output);
    return output;
  }
  function compact(document, registry, inherited = {}) {
    const output = copy(document);
    const clean = (view, shared = {}) => {
      const definition = registry.routines.find((item) => item.name === name(view));
      const defaults = Object.fromEntries((definition?.params || []).map((field) => [field.name, field.default]));
      const same = (a,b) => JSON.stringify(a) === JSON.stringify(b);
      view.options = Object.fromEntries(Object.entries(view.options || {}).filter(([key,value]) => !same(value,defaults[key])));
      view.style = Object.fromEntries(Object.entries(view.style || {}).filter(([key,value]) =>
        !same(value,shared.style?.[key] ?? registry.style_defaults?.[key])));
      if (view.data?.experiments) view.data.experiments = view.data.experiments.filter((source) => source.path);
      for (const key of ["options","style"]) if (!Object.keys(view[key]).length) delete view[key];
      for (const key of ["name","description"]) if (!view[key]) delete view[key];
    };
    if (output.views) {
      output.views.forEach((view) => {
        if (view.data === undefined) view.data = copy(output.data || {});
        clean(view,output);
      });
      delete output.data;
    }
    else clean(output,inherited);
    return output;
  }
  window.MLWizAnalysisDocuments = {copy, name, kind, stored, hydrate, compact};
})();
