/* Clickable SVG previews. Edits are written to the document (objects or series_styles), never to the SVG. */
(() => {
  const safeTags=new Set(["svg","g","defs","path","use","rect","clipPath","image","text","tspan","line","polyline","polygon","circle","ellipse","title","desc","metadata","linearGradient","radialGradient","stop","style","pattern","symbol","mask"]);
  function svgDocument(text) {
    const parsed=new DOMParser().parseFromString(text,"image/svg+xml");
    if(parsed.querySelector("parsererror") || parsed.documentElement.localName!=="svg")throw new Error("Invalid SVG preview.");
    for(const node of [parsed.documentElement,...parsed.documentElement.querySelectorAll("*")]) {
      if(!safeTags.has(node.localName)){node.remove();continue;}
      if(node.localName==="style" && /@import|expression|url\(/i.test(node.textContent)){node.remove();continue;}
      for(const attr of [...node.attributes]) {
        const name=attr.localName.toLowerCase(),value=attr.value.trim();
        const unsafeURL=name==="href" && !value.startsWith("#") && !/^data:image\/png;base64,[a-z0-9+/=\s]+$/i.test(value);
        if(name.startsWith("on") || unsafeURL || (name==="style" && /@import|expression|url\(\s*['"]?(?!#)/i.test(value)))node.removeAttributeNS(attr.namespaceURI,attr.localName);
      }
    }
    const root=parsed.documentElement;
    for(const attr of [...root.attributes])if(attr.localName.toLowerCase().startsWith("on"))root.removeAttributeNS(attr.namespaceURI,attr.localName);
    return document.importNode(root,true);
  }

  function patchDocument(document,object,patch,reset=false) {
    const next=JSON.parse(JSON.stringify(document));
    const owner=object.panel==null ? next : next.panels?.[object.panel];
    if(!owner)throw new Error("The selected plot is no longer available.");
    const allowed=new Set(object.properties.map(property=>property.name));
    if(Object.keys(patch).some(key=>!allowed.has(key)))throw new Error("Unsupported object style.");
    owner.objects ||= {};
    if(reset)delete owner.objects[object.key];
    else owner.objects[object.key]={...(owner.objects[object.key] || {}),...patch};
    if(!Object.keys(owner.objects).length)delete owner.objects;
    return next;
  }

  const where=object=>object.panel==null ? "Figure" : "Plot "+(object.panel+1);

  /* A clicked line, point set or bar series edits options.series_styles[label] of its plot. */
  const SERIES_PROPERTIES={color:"color",linewidth:"line_width",linestyle:"linestyle",marker:"marker",markersize:"marker_size",alpha:"opacity",visible:"visible"};
  function seriesKey(styles,label) {
    return Object.keys(styles || {}).find(key=>styles[key]?.label===label) || label;
  }
  function seriesObject(object,styles) {
    const key=seriesKey(styles,object.series),current=styles?.[key] || {};
    const properties=object.properties.filter(property=>property.name in SERIES_PROPERTIES).map(property=>{
      const name=SERIES_PROPERTIES[property.name];
      return {...property,name,value:current[name] ?? property.value};
    });
    properties.unshift({name:"label",label:"Name in the legend",type:"text",value:current.label ?? object.series});
    return {...object,key,label:"Series “"+object.series+"”",properties,
      hint:where(object)+" · Applies to this series wherever it is drawn in the plot."};
  }
  function patchSeries(document,object,patch,reset=false) {
    const next=JSON.parse(JSON.stringify(document));
    const panel=next.panels?.[object.panel];
    if(!panel)throw new Error("The selected plot is no longer available.");
    panel.options ||= {};
    const styles={...(panel.options.series_styles || {})};
    if(reset)delete styles[object.key];
    else {
      const merged={...(styles[object.key] || {}),...patch};
      if(merged.label===object.key)delete merged.label;
      if(merged.visible===true)delete merged.visible;
      styles[object.key]=merged;
      if(!Object.keys(merged).length)delete styles[object.key];
    }
    if(Object.keys(styles).length)panel.options.series_styles=styles;else delete panel.options.series_styles;
    return next;
  }

  let dialogNumber=0;
  function editDialog(object,{isCurrent,apply}) {
    const dialog=document.createElement("dialog");dialog.className="cp-dialog cp-object-dialog";
    const form=document.createElement("form");form.method="dialog";
    const title=document.createElement("h2");title.textContent=object.label;title.id="cp-object-title-"+(++dialogNumber);dialog.setAttribute("aria-labelledby",title.id);
    const hint=document.createElement("p");hint.className="cp-help";
    hint.textContent=object.hint || where(object)+" · Saved with the figure. Reset removes this change.";
    const fields=document.createElement("div");fields.className="cp-fields";
    const changed={};
    for(const property of object.properties) {
      const label=document.createElement("label");label.className="cp-field";
      const text=document.createElement("span");text.textContent=property.label;
      const input=document.createElement(property.type==="select" ? "select" : property.name==="text" ? "textarea" : "input");
      input.setAttribute("aria-label",property.label);
      if(property.type==="select") {
        if(!property.choices.includes(property.value)){const keep=new Option("Keep current","");keep.disabled=true;input.append(keep);}
        for(const choice of property.choices)input.append(new Option(choice,choice));
        input.value=property.value;
      } else if(property.type==="checkbox") {input.type="checkbox";input.checked=property.value;}
      else {
        if(input.tagName!=="TEXTAREA")input.type=property.type==="color" ? "color" : property.type==="number" ? "number" : "text";
        input.value=property.value ?? "";
        if(property.type==="number") {
          input.step="any";input.required=true;
          if(property.minimum!==undefined)input.min=property.minimum;
          if(property.maximum!==undefined)input.max=property.maximum;
        }
      }
      input.addEventListener("input",()=>{
        changed[property.name]=property.type==="checkbox" ? input.checked : property.type==="number" ? Number(input.value) : input.value;
      });
      input.addEventListener("change",()=>{
        changed[property.name]=property.type==="checkbox" ? input.checked : property.type==="number" ? Number(input.value) : input.value;
      });
      label.append(text,input);fields.append(label);
    }
    const error=document.createElement("p");error.className="cp-danger";error.setAttribute("role","alert");
    const actions=document.createElement("footer");
    function button(text,action) {
      const b=document.createElement("button");b.type="button";b.className="cp-small";b.textContent=text;b.addEventListener("click",action);return b;
    }
    function commit(reset=false) {
      if(!form.reportValidity())return;
      const defaults=Object.fromEntries(object.properties.map(property=>[property.name,property.value]));
      if(("vmin" in changed || "vmax" in changed) && (changed.vmin ?? defaults.vmin)>=(changed.vmax ?? defaults.vmax)){
        error.textContent="Colour minimum must be smaller than colour maximum.";return;
      }
      if(!isCurrent()){error.textContent="The figure changed while this dialog was open. Close it and use the latest preview.";return;}
      apply(object,changed,reset);dialog.close();
    }
    actions.append(button("Reset",()=>commit(true)),button("Cancel",()=>dialog.close()),button("Apply",()=>commit()));
    form.addEventListener("submit",event=>{event.preventDefault();commit();});
    form.append(title,hint,fields,error,actions);dialog.append(form);document.body.append(dialog);
    dialog.addEventListener("close",()=>dialog.remove(),{once:true});
    dialog.showModal();
    return dialog;
  }

  function mount({target,result,isCurrent,apply,notice,edit=null}) {
    if(result.format!=="svg" || !Array.isArray(result.objects))return false;
    const svg=svgDocument(result.image);
    svg.classList.add("cp-clickable-figure");svg.setAttribute("role","img");svg.setAttribute("aria-label","Figure preview. Click a curve, bar or label to change how it looks.");
    const objects=new Map(result.objects.map(object=>[object.element_id,object]));
    const bar=document.createElement("div");bar.className="cp-object-toolbar";
    const hint=document.createElement("span");hint.textContent="Click a curve, bar or label to change how it looks.";
    const choose=document.createElement("select");choose.setAttribute("aria-label","Choose something to style");
    choose.append(new Option("Or choose from a list…",""));
    for(const object of result.objects)choose.append(new Option(where(object)+" · "+object.label,object.element_id));
    function open(id) {
      if(!isCurrent()){notice("The preview is being updated. Try again when it has rendered.","info");return;}
      const object=objects.get(id);
      if(object && !(edit && edit(object)))editDialog(object,{isCurrent,apply});
    }
    choose.addEventListener("change",()=>{open(choose.value);choose.value="";});
    bar.append(hint,choose);target.append(bar,svg);
    for(const [id,object] of objects) {
      const group=svg.querySelector("#"+id);if(!group)continue;
      group.dataset.plotObject=id;group.classList.add("cp-clickable-object");
      const title=document.createElementNS("http://www.w3.org/2000/svg","title");title.textContent=object.label;group.prepend(title);
      if(object.kind==="line") {
        for(const path of [...group.querySelectorAll("path")]) {
          if(path.closest("defs"))continue;
          const hit=path.cloneNode(false);hit.removeAttribute("id");hit.classList.add("cp-object-hit");
          hit.setAttribute("style","fill:none;stroke:transparent;stroke-width:10px;pointer-events:stroke");
          hit.setAttribute("vector-effect","non-scaling-stroke");path.after(hit);
        }
      }
      if(object.kind==="text" && typeof group.getBBox==="function") {
        let box;
        try{box=group.getBBox();}catch(_error){continue;}
        if(box.width && box.height) {
          const hit=document.createElementNS("http://www.w3.org/2000/svg","rect");
          for(const [name,value] of Object.entries({x:box.x-2,y:box.y-2,width:box.width+4,height:box.height+4}))hit.setAttribute(name,String(value));
          hit.setAttribute("fill","transparent");hit.setAttribute("pointer-events","all");group.prepend(hit);
        }
      }
    }
    svg.addEventListener("click",event=>{
      const group=event.target.closest("[data-plot-object]");
      if(group && svg.contains(group)){event.preventDefault();event.stopPropagation();open(group.dataset.plotObject);}
    });
    return true;
  }
  window.MLWizAnalysisInteraction={mount,editDialog,svgDocument,patchDocument,seriesObject,patchSeries,seriesKey};
})();
