/* Form controls for plot and table options, driven by the declared parameters
   and by what the selected experiments contain. */
(() => {
  const GROUPINGS = ["source", "config", "run", "outer_fold", "quantity"];
  const NAMESPACES = {
    history: "Logged during training",
    result: "Stored results",
    derived: "Derived",
    assessment: "Risk assessment (mean over outer folds)",
    hp: "Hyperparameters",
  };
  const isPattern = (value) => typeof value === "string" && /[*?[]/.test(value);

  function globMatch(pattern, text) {
    const source = pattern.replace(/[.+^${}()|\\]/g, "\\$&").replace(/\*/g, ".*").replace(/\?/g, ".");
    return new RegExp(`^${source}$`).test(text);
  }

  function create(editor) {
    const { state, make, clone } = editor;

    function contextReady() {
      return Boolean(state.context?.defaults && Object.keys(state.context.defaults).length);
    }

    /** The values a field can take in the selected experiments, or null when unconstrained. */
    function options(field) {
      const ctx = state.context || {};
      switch (field.derive) {
        case "quantities": return ctx.quantities || [];
        case "histories": return ctx.histories || [];
        case "results": return ctx.results || [];
        case "hyperparameters": return (ctx.hyperparameters || []).map((item) => item.name);
        case "numeric_hyperparameters": return ctx.numeric_hyperparameters || [];
        case "varying_hyperparameters": return ctx.varying_hyperparameters || [];
        case "groupings": return ctx.groupings || GROUPINGS;
        case "splits": return ctx.splits || [];
        case "result_metrics": return ctx.result_metrics || [];
        case "config_metrics": return ctx.config_metrics || [];
        case "outer_folds": return ctx.outer_folds || [];
        case "configs": return ctx.configs || [];
        default: return field.type === "list" && field.choices ? field.choices : null;
      }
    }

    function itemValid(field, item, available) {
      if (field.widget === "objectives") {
        const [direction, ...rest] = String(item).split(":");
        return ["max", "min"].includes(direction) && available.includes(rest.join(":"));
      }
      if (field.widget === "group_by") return item === "none" || GROUPINGS.includes(item) || available.includes(item);
      if (field.derive === "quantities" || field.derive === "histories") {
        return available.includes(item) || (isPattern(item) && available.some((candidate) => globMatch(item, candidate)));
      }
      return available.some((candidate) => String(candidate) === String(item));
    }

    function valueValid(field, value) {
      const available = options(field);
      if (!available || !contextReady()) return true;
      if (field.type === "list") return (value || []).every((item) => itemValid(field, item, available));
      if (value === "" || value === null || value === undefined) return field.default === "" || field.optional;
      return itemValid(field, value, available);
    }

    /** The default the experiments suggest for ``field`` (e.g. the first logged metric). */
    function derivedValue(field) {
      if (!field.default_from || !contextReady()) return undefined;
      let value = state.context.defaults[field.default_from];
      if (value === null || value === undefined) return undefined;
      if (field.type === "list" && !Array.isArray(value)) value = [value];
      if (field.type !== "list" && Array.isArray(value)) value = value[0];
      return clone(value);
    }

    const set = (field, value) => editor.setParam(field, value);
    const redraw = () => editor.renderFields();
    const option = (select, value, label = null) => select.append(new Option(label ?? String(value), String(value)));

    function quantityGroups(values) {
      const info = new Map((state.context.quantity_info || []).map((item) => [item.id, item]));
      const groups = new Map();
      for (const value of values) {
        const namespace = info.get(value)?.namespace || String(value).split(":")[0];
        const label = NAMESPACES[namespace] || namespace;
        if (!groups.has(label)) groups.set(label, []);
        groups.get(label).push(value);
      }
      return groups;
    }

    function fill(select, field, values, placeholder = null) {
      if (placeholder !== null) option(select, "", placeholder);
      if (["quantities", "histories", "results"].includes(field.derive)) {
        for (const [label, items] of quantityGroups(values)) {
          const group = document.createElement("optgroup");
          group.label = label;
          for (const item of items) group.append(new Option(item, item));
          select.append(group);
        }
      } else {
        for (const value of values) option(select, value);
      }
    }

    const typesQuantity = (field) => field.derive === "quantities" || field.derive === "histories" || field.widget === "quantities";
    const askQuantity = (current = "") =>
      (window.prompt("Metric name or pattern, for example width:width_*", current) || "").trim();

    function labelled(field, control, wide = false) {
      const label = make("label", wide ? "cp-field cp-wide" : "cp-field");
      const title = make("span", "", field.label);
      if (field.default_from && !state.touched.has(field.name) && contextReady()) {
        title.append(make("small", "cp-derived", " · suggested"));
      }
      label.title = field.help || "";
      label.append(title, control);
      if (field.help && wide) label.append(make("small", "", field.help));
      return label;
    }

    function selectControl(field, value) {
      const select = document.createElement("select");
      const values = options(field) || [];
      const optional = (field.default === "" || field.optional) && field.widget !== "hyperparameter";
      const placeholder = optional ? "Automatic" : !value || !values.map(String).includes(String(value)) ? "Choose…" : null;
      fill(select, field, values, placeholder);
      if (value !== "" && value !== null && value !== undefined && !values.map(String).includes(String(value))) {
        option(select, value, isPattern(value) ? `${value} (pattern)` : `${value} (not in these experiments)`);
      }
      if (typesQuantity(field)) option(select, "__custom__", "Type a name or pattern…");
      select.value = value === null || value === undefined ? "" : String(value);
      select.addEventListener("change", () => {
        let next = select.value;
        if (next === "__custom__") {
          next = askQuantity(value || "") || value;
          redraw();
        }
        set(field, field.type === "int" ? Number(next) : next);
      });
      return select;
    }

    function chipsControl(field, values) {
      const wrapper = make("div", "cp-chips");
      const draw = () => {
        wrapper.replaceChildren();
        values.forEach((item, index) => {
          const chip = make("span", "cp-chip", String(item));
          const remove = make("button", "", "×");
          remove.type = "button";
          remove.setAttribute("aria-label", `Remove ${item}`);
          remove.addEventListener("click", () => { values.splice(index, 1); set(field, [...values]); draw(); });
          chip.append(remove);
          wrapper.append(chip);
        });
        const base = options(field) || (field.widget === "group_by" ? GROUPINGS : []);
        const select = document.createElement("select");
        select.setAttribute("aria-label", `Add to ${field.label}`);
        fill(select, field, base.filter((item) => !values.map(String).includes(String(item))), "Add…");
        if (typesQuantity(field)) option(select, "__custom__", "Type a name or pattern…");
        select.addEventListener("change", () => {
          const item = select.value === "__custom__" ? askQuantity() : select.value;
          if (item && !values.map(String).includes(item)) {
            values.push(field.item_type === "int" ? Number(item) : item);
            set(field, [...values]);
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
      const write = () => set(field, values.filter((item) => item.split(":").slice(1).join(":")));
      values.forEach((item, index) => {
        const [direction, ...rest] = item.split(":");
        const quantity = rest.join(":");
        const row = make("div", "cp-objective-row");
        const sense = document.createElement("select");
        sense.setAttribute("aria-label", "Better when");
        option(sense, "max", "higher is better");
        option(sense, "min", "lower is better");
        sense.value = direction;
        sense.addEventListener("change", () => { values[index] = `${sense.value}:${quantity}`; write(); });
        const select = document.createElement("select");
        select.setAttribute("aria-label", "Objective");
        fill(select, { derive: "quantities" }, quantities);
        if (quantity && !quantities.includes(quantity)) option(select, quantity, `${quantity} (not in these experiments)`);
        select.value = quantity;
        select.addEventListener("change", () => { values[index] = `${sense.value}:${select.value}`; write(); });
        const remove = make("button", "cp-icon", "×");
        remove.type = "button";
        remove.setAttribute("aria-label", "Remove objective");
        remove.addEventListener("click", () => { values.splice(index, 1); write(); redraw(); });
        row.append(select, sense, remove);
        wrapper.append(row);
      });
      const add = document.createElement("select");
      add.setAttribute("aria-label", "Add objective");
      fill(add, { derive: "quantities" }, quantities.filter((q) => !values.some((item) => item.endsWith(`:${q}`))), "Add objective…");
      add.addEventListener("change", () => {
        if (!add.value) return;
        const lower = /loss|error|param|time|elapsed|width|depth|flops/.test(add.value.toLowerCase());
        values.push(`${lower ? "min" : "max"}:${add.value}`);
        write();
        redraw();
      });
      wrapper.append(add);
      return wrapper;
    }

    function whereControl(field, mapping) {
      const wrapper = make("div", "cp-objectives");
      const hyperparameters = state.context.hyperparameters || [];
      const write = (next) => { set(field, { ...next }); redraw(); };
      for (const [name, wanted] of Object.entries(mapping)) {
        const row = make("div", "cp-objective-row");
        row.append(make("span", "cp-chip", name));
        const values = hyperparameters.find((item) => item.name === name)?.values || [];
        const select = document.createElement("select");
        select.setAttribute("aria-label", `Value of ${name}`);
        for (const value of values) option(select, JSON.stringify(value), String(value));
        if (!values.some((value) => editor.same(value, wanted))) option(select, JSON.stringify(wanted), `${wanted} (not found)`);
        select.value = JSON.stringify(wanted);
        select.addEventListener("change", () => write({ ...mapping, [name]: JSON.parse(select.value) }));
        const remove = make("button", "cp-icon", "×");
        remove.type = "button";
        remove.setAttribute("aria-label", `Stop filtering on ${name}`);
        remove.addEventListener("click", () => { const next = { ...mapping }; delete next[name]; write(next); });
        row.append(select, remove);
        wrapper.append(row);
      }
      const add = document.createElement("select");
      add.setAttribute("aria-label", "Keep only runs where");
      option(add, "", "Keep only runs where…");
      for (const item of hyperparameters.filter((h) => h.varying && !(h.name in mapping))) option(add, item.name);
      add.addEventListener("change", () => {
        const item = hyperparameters.find((h) => h.name === add.value);
        if (item) write({ ...mapping, [item.name]: item.values[0] });
      });
      wrapper.append(add);
      return wrapper;
    }

    function seriesControl(field, value) {
      const view = state.view;
      const grouping = view.options.group_by || view.options.color_by || [];
      const labels = grouping.length === 1 && grouping[0] === "source" ? state.context.sources || [] : [];
      const wrapper = make("div", "cp-field cp-wide");
      wrapper.append(make("span", "", field.label),
        window.MLWizAnalysisSeries.control({ value, labels, onChange: (next) => set(field, next), make }));
      return wrapper;
    }

    function numberOrText(field, value) {
      const input = document.createElement("input");
      input.type = field.type === "int" || field.type === "float" ? "number" : "text";
      if (field.type === "float") input.step = "any";
      input.value = value ?? "";
      input.placeholder = field.optional ? "Automatic" : "";
      input.addEventListener(field.stage === "draw" ? "input" : "change", () => {
        if (input.type !== "number") return set(field, input.value);
        if (input.value === "") return field.optional ? set(field, null) : undefined;
        const number = Number(input.value);
        if (Number.isFinite(number)) set(field, field.type === "int" ? Math.round(number) : number);
      });
      return input;
    }

    /** The control for one parameter of the selected plot or table. */
    function control(field) {
      const value = state.view.options[field.name];
      if (field.widget === "series_styles") return seriesControl(field, value);
      if (field.type === "bool") {
        const input = document.createElement("input");
        input.type = "checkbox";
        input.checked = Boolean(value);
        input.addEventListener("change", () => set(field, input.checked));
        const label = labelled(field, input);
        label.classList.add("cp-check");
        return label;
      }
      if (field.choices && field.type === "list") return labelled(field, chipsControl(field, [...(value || [])]), true);
      if (field.choices) {
        const select = document.createElement("select");
        const available = options(field);
        const choices = available?.length ? field.choices.filter((choice) => available.includes(choice) || choice === value) : field.choices;
        for (const choice of choices) option(select, choice);
        select.value = String(value);
        select.addEventListener("change", () => set(field, field.type === "int" ? Number(select.value) : select.value));
        return labelled(field, select);
      }
      if (field.widget === "objectives") return labelled(field, objectivesControl(field, [...(value || [])]), true);
      if (field.widget === "where") return labelled(field, whereControl(field, { ...(value || {}) }), true);
      if (field.type === "list" && (field.derive || field.widget === "quantities" || field.widget === "group_by")) {
        return labelled(field, chipsControl(field, [...(value || [])]), true);
      }
      if (field.type !== "list" && field.derive && options(field)) {
        return labelled(field, selectControl(field, value), ["quantity", "hyperparameter"].includes(field.widget));
      }
      if (field.type === "list") {
        const input = document.createElement("input");
        input.type = "text";
        input.placeholder = "Comma-separated; empty for all";
        input.value = (value || []).join(", ");
        input.addEventListener("change", () => {
          const items = input.value.split(",").map((item) => item.trim()).filter(Boolean);
          set(field, field.item_type === "int" ? items.map(Number).filter(Number.isFinite) : items);
        });
        return labelled(field, input);
      }
      if (field.type === "dict") {
        const area = document.createElement("textarea");
        area.className = "cp-code";
        area.rows = 3;
        area.value = JSON.stringify(value || {}, null, 1);
        area.addEventListener("change", () => {
          try {
            set(field, JSON.parse(area.value || "{}"));
            area.classList.remove("cp-invalid");
          } catch (_error) {
            area.classList.add("cp-invalid");
          }
        });
        return labelled(field, area, true);
      }
      return labelled(field, numberOrText(field, value));
    }

    /** Render the layout sections named in ``sections`` into ``container``. */
    function sections(container, definition, names) {
      const open = new Map([...container.querySelectorAll("details[data-section]")].map((node) => [node.dataset.section, node.open]));
      container.replaceChildren();
      for (const entry of definition.layout || []) {
        if (!names.includes(entry.section)) continue;
        const fields = definition.params.filter((field) => (field.section || "data") === entry.section);
        if (!fields.length) continue;
        const changed = fields.some((field) => !editor.same(state.view.options[field.name], field.default));
        const group = entry.collapsed ? make("details", "cp-group") : make("fieldset", "cp-group");
        group.dataset.section = entry.section;
        if (entry.collapsed) {
          group.open = open.get(entry.section) ?? changed;
          group.append(make("summary", "", entry.title));
        } else {
          group.append(make("legend", "", entry.title));
        }
        const grid = make("div", entry.section === "axes" ? "cp-fields cp-axes-grid" : "cp-fields");
        for (const field of fields) grid.append(control(field));
        group.append(grid);
        container.append(group);
      }
    }

    return { contextReady, options, itemValid, valueValid, derivedValue, labelled, control, sections, option };
  }

  window.MLWizAnalysisFields = { create, GROUPINGS };
})();
