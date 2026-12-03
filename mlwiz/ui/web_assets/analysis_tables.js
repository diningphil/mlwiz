/* Shared table authoring works with every registered table. */
(()=>{
 function create({state,el,make,currentDocument,changed}) {
  let metadata=null,metadataKey="";const expanded=new Set();
  const key=doc=>JSON.stringify([doc.table,doc.data,doc.options || {}]);
  const active=()=>state.view;
  const set=(name,value)=>{
   const view=active();view.presentation ||= {};
   if(value===undefined)delete view.presentation[name];else view.presentation[name]=value;
   changed("draw");render();
  };
  function button(text,fn){const b=make("button","cp-small",text);b.type="button";b.addEventListener("click",fn);return b;}
  function field(text,value,update,choices=null,type="text"){
   const label=make("label","cp-field");label.append(make("span","",text));
   const control=document.createElement(choices ? "select" : "input");
   control.setAttribute("aria-label",text);
   if(choices)for(const [value,title] of choices)control.append(new Option(title,value));
   else control.type=type;
   if(type==="checkbox")control.checked=!!value;else control.value=value ?? "";
   control.addEventListener("change",()=>update(type==="checkbox" ? control.checked : control.value));
   label.append(control);return label;
  }
  function disclosure(className,title,key) {
   const node=make("details",className);node.open=expanded.has(key);
   node.append(make("summary","",title));
   node.addEventListener("toggle",event=>{
    if(event.target!==node || !node.isConnected)return;
    if(node.open)expanded.add(key);else expanded.delete(key);
   });
   return node;
  }
  function receive(result,document){
   if(key(document)!==key(currentDocument()))return;
   metadata=result;metadataKey=key(document);render();
  }
  function render(){
   const target=el("cp-table-config");if(!target)return;
   target.hidden=!active()?.table;target.replaceChildren();if(target.hidden)return;
   const p=active().presentation || {};
   target.append(make("legend","","Table layout and appearance"));
   const common=make("div","cp-fields");
   common.append(field("Caption",p.caption || "",value=>set("caption",value)),
    field("Find rows",p.search || "",value=>set("search",value)),
    field("Maximum rows (0 = all)",p.limit || 0,value=>set("limit",Number(value)),null,"number"),
    field("Font size (pt)",p.font_size || 9,value=>set("font_size",Number(value)),null,"number"),
    field("Row spacing",p.row_height || 1.4,value=>set("row_height",Number(value)),null,"number"),
    field("Alternating row shading",p.striped ?? true,value=>set("striped",value),null,"checkbox"),
    field("Transpose",p.transpose || false,value=>set("transpose",value),null,"checkbox"));
   target.append(common);
   if(!metadata || metadataKey!==key(currentDocument())){
    target.append(make("p","cp-help","Render the table to load its column controls. Original measurements remain available in CSV data."));
    return;
   }
   target.append(make("p","cp-help",metadata.display_rows+" displayed rows. Column controls affect presentation; source data is retained."));
   const base=metadata.columns || [],columns=metadata.configured_columns || base;
   const choices=[["__none__","None"],...columns.map(col=>[col.name,col.name || "(row label)"])];
   const order=disclosure("cp-table-section","Sort, group and pivot","layout");
   const sort=p.sort || [];
   for(let index=0;index<sort.length;index++){
    const row=make("div","cp-table-control-row");
    row.append(field("Sort column "+(index+1),sort[index].column,value=>{
     const next=sort.map(item=>({...item}));next[index].column=value;set("sort",next);
    },choices.filter(([value])=>value!=="__none__")),
    field("Sort direction "+(index+1),sort[index].direction || "ascending",value=>{
     const next=sort.map(item=>({...item}));next[index].direction=value;set("sort",next);
    },[["ascending","Ascending"],["descending","Descending"]]),
    button("Remove sort",()=>set("sort",sort.filter((_,other)=>other!==index))));
    order.append(row);
   }
   order.append(button("Add sort",()=>{const column=columns.find(col=>!sort.some(item=>item.column===col.name));if(column)set("sort",[...sort,{column:column.name,direction:"ascending"}]);}));
   order.append(field("Group rows by",p.group_by?.[0] ?? "__none__",value=>set("group_by",value==="__none__" ? [] : [value]),choices));
   const pivot={...(p.pivot || {})},pivotFields=make("div","cp-fields");
   const pivotChoices=[["__none__","None"],...base.map(col=>[col.name,col.name || "(row label)"])];
   const writePivot=()=>{if(["rows","columns","value"].every(key=>key in pivot && pivot[key]!=="__none__")) {
    const view=active();view.presentation={...view.presentation,pivot:{...pivot},columns:[],labels:{},formats:{},where:{},sort:[],group_by:[],search:""};changed("draw");render();
   }};
   for(const [name,title] of [["rows","Pivot rows"],["columns","Pivot columns"],["value","Pivot values"]])
    pivotFields.append(field(title,pivot[name] ?? "__none__",value=>{pivot[name]=value;writePivot();},pivotChoices));
   order.append(make("p","cp-help","Pivot rearranges unique cells without averaging. Choose all three fields to apply."),pivotFields,
    button("Clear pivot",()=>{const view=active();delete view.presentation.pivot;delete view.presentation.columns;delete view.presentation.labels;delete view.presentation.formats;delete view.presentation.where;delete view.presentation.sort;delete view.presentation.group_by;delete view.presentation.search;changed("draw");render();}));
   target.append(order);
   const visible=p.columns?.length ? p.columns : columns.map(col=>col.name);
   const arranged=[...visible,...columns.map(col=>col.name).filter(name=>!visible.includes(name))];
   const list=make("div","cp-table-columns");
   for(const name of arranged){
    const column=columns.find(col=>col.name===name);if(!column)continue;
    const card=disclosure("cp-table-column",p.labels?.[name] || name || "(row label)","column:"+name);
    const tools=make("div","cp-grid-actions");
    tools.append(field("Show column: "+name,visible.includes(name),value=>{
     const next=value ? [...visible,name] : visible.filter(item=>item!==name);
     if(next.length)set("columns",next);
    },null,"checkbox"));
    const move=delta=>{const next=[...visible],index=next.indexOf(name),other=index+delta;
     if(index>=0 && other>=0 && other<next.length){[next[index],next[other]]=[next[other],next[index]];set("columns",next);}};
    tools.append(button("Move column left",()=>move(-1)),button("Move column right",()=>move(1)));card.append(tools);
    card.append(field("Label: "+name,p.labels?.[name] ?? name,value=>set("labels",{...(p.labels || {}),[name]:value})));
    card.append(field("Keep rows: "+name,p.where?.[name]===undefined ? "__all__" : JSON.stringify(p.where[name]),value=>{
     const next={...(p.where || {})};
     if(value==="__all__")delete next[name];else next[name]=JSON.parse(value);
     set("where",next);
    },[["__all__","All values"],...(column.values || []).map(value=>[JSON.stringify(value),String(value)])]));

    const format=p.formats?.[name] || {},write=(key,value)=>{
     const next={...(p.formats || {})},options={...format};
     if(value===undefined)delete options[key];else options[key]=value;
     next[name]=options;set("formats",next);
    };
    const fields=make("div","cp-fields");
    fields.append(field("Alignment: "+name,format.align || "left",value=>write("align",value),[["left","Left"],["center","Center"],["right","Right"]]));
    if(column.numeric){
     fields.append(field("Decimals: "+name,format.decimals ?? "",value=>write("decimals",value==="" ? undefined : Number(value)),null,"number"),
      field("Number style: "+name,format.style || "plain",value=>write("style",value),
       [["plain","Unscaled"],["thousands","Thousands (÷1000)"],["millions","Millions (÷1000000)"],["percent","Percentage (×100)"],["scientific","Scientific"]]),
      field("Highlight: "+name,format.highlight || "",value=>write("highlight",value),[["","None"],["max","Largest"],["min","Smallest"]]),
      field("Prefix: "+name,format.prefix || "",value=>write("prefix",value)),
      field("Suffix: "+name,format.suffix || "",value=>write("suffix",value)));
    }
    card.append(fields,button("Reset column formatting",()=>{const next={...(p.formats || {})};delete next[name];set("formats",next);}));
    list.append(card);
   }
   target.append(make("strong","","Columns"),make("p","cp-help","Open a column to rename, reorder, hide or format it. Numeric mean/spread pairs are formatted together."),list);
  }
  return {render,receive};
 }
 window.MLWizAnalysisTables={create};
})();
