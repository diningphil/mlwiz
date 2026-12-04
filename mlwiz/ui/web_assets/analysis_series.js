/* Per-series appearance (options.series_styles), keyed by the legend name of each series. */
(() => {
  function control({value, labels, onChange, make}) {
    let styles=JSON.parse(JSON.stringify(value || {}));
    const root=make("div","cp-series-editor");
    function update(label,key,value) {
      styles[label] ||= {};
      if(value===undefined)delete styles[label][key];else styles[label][key]=value;
      if(!Object.keys(styles[label]).length)delete styles[label];
      onChange(JSON.parse(JSON.stringify(styles)));
    }
    const names=[...new Set([...labels,...Object.keys(styles)])];
    const rows=make("div");
    for(const name of names) {
      const row=make("details","cp-series-row");
      row.append(make("summary","",name || "All data"));
      const fields=make("div","cp-fields");
      const visible=document.createElement("input");visible.type="checkbox";visible.checked=styles[name]?.visible!==false;
      visible.setAttribute("aria-label","Show series "+name);
      visible.addEventListener("change",()=>update(name,"visible",visible.checked ? undefined : false));
      const show=make("label","cp-check");show.append(visible,make("span","","Show series"));fields.append(show);
      for(const [key,label,choices] of [
        ["label","Legend label"],["color","Colour"],
        ["mark","Marks",["line","points","bar"]],
        ["linestyle","Line style",["-","--",":","-."]],
        ["marker","Marker",["none","o","s","^","D","x","."]],
        ["marker_size","Marker size"],["line_width","Line width"],["opacity","Opacity"]
      ]) {
        const wrapper=make("label","cp-field");wrapper.append(make("span","",label));
        const input=document.createElement(choices ? "select" : "input");
        input.setAttribute("aria-label",label+" for "+name);
        if(choices) {
          input.append(new Option("Automatic",""));
          for(const choice of choices)input.append(new Option(choice,choice));
        } else {
          input.type=["marker_size","line_width","opacity"].includes(key) ? "number" : "text";
          input.placeholder=key==="color" ? "Palette colour" : "Automatic";
          if(input.type==="number"){input.min="0";input.step=".1";if(key==="opacity")input.max="1";}
        }
        input.value=styles[name]?.[key] ?? "";
        input.addEventListener("change",()=>{
          if(!input.checkValidity())return;
          update(name,key,input.value==="" ? undefined : input.type==="number" ? Number(input.value) : input.value);
        });
        wrapper.append(input);fields.append(wrapper);
      }
      row.append(fields);rows.append(row);
    }
    root.append(rows);
    if(!names.length)root.append(make("p","cp-help","Click a curve or bar in the preview to style its series, or type its legend name below."));
    const add=make("div","cp-button-row");const name=document.createElement("input");name.type="text";name.placeholder="Legend name";
    name.setAttribute("aria-label","Series legend label");
    const button=make("button","cp-small","Style this series");button.type="button";
    button.addEventListener("click",()=>{
      const label=name.value.trim();if(!label || names.includes(label))return;
      styles[label] ||= {visible:true};onChange(JSON.parse(JSON.stringify(styles)));
      root.replaceChildren(control({value:styles,labels:[...names,label],onChange,make}));
    });
    add.append(name,button);root.append(add);
    return root;
  }
  window.MLWizAnalysisSeries={control};
})();
