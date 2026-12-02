/* Clickable SVG previews. Style edits change native documents, never SVG data. */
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
    const owner=object.view_index==null ? next : next.views?.[object.view_index];
    if(!owner)throw new Error("The selected plot is no longer available.");
    const allowed=new Set(object.properties.map(property=>property.name));
    if(Object.keys(patch).some(key=>!allowed.has(key)))throw new Error("Unsupported object style.");
    owner.objects ||= {};
    if(reset)delete owner.objects[object.key];
    else owner.objects[object.key]={...(owner.objects[object.key] || {}),...patch};
    if(!Object.keys(owner.objects).length)delete owner.objects;
    return next;
  }

  let dialogNumber=0;
  function editDialog(object,{isCurrent,apply}) {
    const dialog=document.createElement("dialog");dialog.className="cp-dialog cp-object-dialog";
    const form=document.createElement("form");form.method="dialog";
    const title=document.createElement("h2");title.textContent=object.label;title.id="cp-object-title-"+(++dialogNumber);dialog.setAttribute("aria-labelledby",title.id);
    const hint=document.createElement("p");hint.className="cp-help";
    hint.textContent=(object.view_index==null ? "Figure" : "Plot "+(object.view_index+1))+" · Changes apply to this rendered object and are saved with the figure.";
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
    actions.append(button("Reset object style",()=>commit(true)),button("Cancel",()=>dialog.close()),button("Apply style",()=>commit()));
    form.addEventListener("submit",event=>{event.preventDefault();commit();});
    form.append(title,hint,fields,error,actions);dialog.append(form);document.body.append(dialog);
    dialog.addEventListener("close",()=>dialog.remove(),{once:true});
    dialog.showModal();
    return dialog;
  }

  function mount({target,result,isCurrent,apply,notice}) {
    if(result.format!=="svg" || !Array.isArray(result.objects))return false;
    const svg=svgDocument(result.image);
    svg.classList.add("cp-clickable-figure");svg.setAttribute("role","img");svg.setAttribute("aria-label","Rendered figure. Click an object to edit its style.");
    const objects=new Map(result.objects.map(object=>[object.element_id,object]));
    const bar=document.createElement("div");bar.className="cp-object-toolbar";
    const hint=document.createElement("span");hint.textContent="Click a curve, bar, label or other object to edit its style.";
    const choose=document.createElement("select");choose.setAttribute("aria-label","Choose a plot object to style");
    choose.append(new Option("Choose an object…",""));
    for(const object of result.objects)choose.append(new Option((object.view_index==null ? "Figure" : "Plot "+(object.view_index+1))+" · "+object.label,object.element_id));
    function open(id) {
      if(!isCurrent()){notice("The preview is out of date. Wait for the new render before editing an object.","info");return;}
      const object=objects.get(id);if(object)editDialog(object,{isCurrent,apply});
    }
    choose.addEventListener("change",()=>{open(choose.value);choose.value="";});
    bar.append(hint,choose);target.append(bar,svg);
    for(const [id,object] of objects) {
      const group=svg.querySelector("#"+id);if(!group)continue;
      group.dataset.plotObject=id;group.classList.add("cp-clickable-object");
      const title=document.createElementNS("http://www.w3.org/2000/svg","title");title.textContent=object.label+" — click to style";group.prepend(title);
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
  window.MLWizAnalysisInteraction={mount,editDialog,svgDocument,patchDocument};
})();
