/* Table definitions: rows choose experiments, columns choose what MLWiz recorded about them. */
(()=>{
 function create({state,el,make,currentDocument,openDocument,changed,post,api,notice}) {
  const copy=value=>value===undefined ? undefined : JSON.parse(JSON.stringify(value));
  const expanded=new Set(),contexts=new Map(),pending=new Set();
  let catalog=[],catalogMode=null,loading=false,editable=null,editableKey="";
  const key=doc=>JSON.stringify([doc.table,doc.data,doc.options || {}]);
  const view=()=>state.view;
  const commit=()=>{changed("data");render();};
  const empty={};
  function button(text,run){const node=make("button","cp-small",text);node.type="button";node.addEventListener("click",run);return node;}
  function field(label,value,update,choices=null,type="text"){
   const node=make("label","cp-field");node.append(make("span","",label));
   const control=document.createElement(choices ? "select" : "input");
   control.setAttribute("aria-label",label);if(!choices)control.type=type;
   if(choices){
    const values=[...choices];if(!values.some(([item])=>String(item)===String(value)))values.push([value,String(value || "Not selected")]);
    for(const [item,title] of values)control.append(new Option(title,item));
   }
   if(type==="checkbox")control.checked=!!value;else control.value=value ?? "";
   control.addEventListener("change",()=>update(type==="checkbox" ? control.checked : control.value));
   node.append(control);return node;
  }
  function textChoice(label,value,update,values){
   const node=field(label,value,update),control=node.querySelector("input"),list=document.createElement("datalist");
   list.id="table-choice-"+Math.random().toString(36).slice(2);
   for(const item of values){const value=typeof item==="object" ? item.value : item,label=typeof item==="object" ? item.label : item;list.append(new Option(label,value));}
   control.setAttribute("list",list.id);node.append(list);return node;
  }
  function details(title,id,open=false){
   const node=make("details","cp-table-definition");node.open=expanded.has(id) || open;node.append(make("summary","",title));
   node.addEventListener("toggle",event=>{if(event.target!==node || !node.isConnected)return;if(node.open)expanded.add(id);else expanded.delete(id);});
   return node;
  }
  function loadCatalog(){
   if(loading || catalogMode===state.examplesMode)return;
   loading=true;const mode=state.examplesMode;
   api("/api/analysis/inputs"+(mode ? "?examples=1":"")).then(result=>{
    catalog=result.inputs || [];catalogMode=mode;loading=false;render();
   }).catch(()=>{loading=false;catalogMode=mode;});
  }
  function context(data,scope){
   if(!data || !(data.artifact || data.evaluation || data.experiments?.length))return empty;
   const name=JSON.stringify([state.examplesMode,data,scope]);
   if(contexts.has(name))return contexts.get(name);
   if(!pending.has(name)){
    pending.add(name);const active=view();
    post("/api/analysis/input-context",{data:copy(data),scope,examples:state.examplesMode}).then(result=>{
     contexts.set(name,result);pending.delete(name);if(view()===active)render();
    }).catch(error=>{contexts.set(name,{error:String(error.message || error)});pending.delete(name);if(view()===active)render();});
   }
   return empty;
  }
  function sources(){
   const output=((state.examplesMode ? state.exampleExperiments : state.experiments) || []).map(item=>({
    label:"Experiment · "+item.path,data:{experiments:[{path:item.path,label:item.label || ""}]}
   }));
   for(const item of catalog){
    if(item.superseded_by)continue;
    const data=copy(item.data);
    if(data.evaluation){
     const candidates=(state.experiments || []).filter(experiment=>item.source?.endsWith("/"+experiment.path));
     const source=candidates.sort((a,b)=>b.path.length-a.path.length)[0];
     if(source)data.experiments=[{path:source.path,label:source.label || ""}];
    }
    output.push({label:(item.schema.kind==="records" ? "Recorded table · " : "Measurements · ")+(item.provenance?.title || data.artifact || data.evaluation),data});
   }
   return output;
  }
  const sourceKey=data=>JSON.stringify(data?.artifact ? ["artifact",data.artifact] : data?.evaluation ? ["evaluation",data.evaluation,data.parameters || {}] : ["experiments",(data?.experiments || []).map(item=>typeof item==="string" ? item : item.path)]);
  function sourceField(prefix,data,update,inherit=false){
   const entries=sources(),selected=entries.findIndex(item=>sourceKey(item.data)===sourceKey(data));
   const choices=[[inherit ? "__row__":"__none__",inherit ? "Use this row's experiment":"No experiment (typed by hand)"],...entries.map((item,index)=>[String(index),item.label])];
   let value=data===undefined ? (inherit ? "__row__":"__none__") : selected>=0 ? String(selected) : "__custom__";
   if(value==="__custom__")choices.push([value,"Current custom source"]);
   const control=field(prefix+(inherit ? " source":" experiment"),value,value=>{
    if(value==="__custom__")return;
    update(value.startsWith("__") ? undefined : copy(entries[Number(value)].data));commit();
   },choices);
   const wrapper=make("div","cp-source-picker"),search=document.createElement("input"),select=control.querySelector("select");
   search.type="search";search.placeholder="Find an experiment";
   search.setAttribute("aria-label",prefix+(inherit ? " find source":" find experiment"));
   search.addEventListener("input",()=>{
    select.replaceChildren();
    for(const [item,label] of choices)
     if(String(item).startsWith("__") || item===value || label.toLowerCase().includes(search.value.toLowerCase()))select.append(new Option(label,item));
    select.value=value;
   });
   wrapper.append(search,control);return wrapper;
  }
  function filters(prefix,mapping,choices,update){
   const node=make("div","cp-table-filters");
   for(const [name,value] of Object.entries(mapping || {})){
    const row=make("div","cp-table-control-row"),item=choices.find(item=>item.name===name);
    const values=item?.values || [];
    const write=value=>{update({...mapping,[name]:value});commit();};
    let control;
    if(values.length && values.every(value=>typeof value==="number") && !Array.isArray(value))
      control=field(prefix+" "+name,value,text=>{const number=Number(text);if(Number.isFinite(number))write(number);},null,"number");
    else if(values.length && values.every(value=>typeof value==="string") && !Array.isArray(value))
      control=textChoice(prefix+" "+name,String(value),write,values);
    else control=field(prefix+" "+name,JSON.stringify(value),value=>write(JSON.parse(value)),values.map(value=>[JSON.stringify(value),String(value)]));
    row.append(control,
     button("Remove "+name,()=>{const next={...mapping};delete next[name];update(next);commit();}));
    node.append(row);
   }
   node.append(field(prefix+" add filter","",name=>{
    const item=choices.find(item=>item.name===name);if(item?.values?.length){update({...mapping,[name]:item.values[0]});commit();}
   },[["","Add filter…"],...choices.filter(item=>!(item.name in (mapping || {}))).map(item=>[item.name,item.label || item.name])]));
   return node;
  }
  function ids(prefix,key,values,update){
   return field(prefix+" "+key,(values || []).join(", "),text=>{
    const list=text.trim() ? text.split(",").map(value=>Number(value.trim())) : [];
    if(list.some(value=>!Number.isInteger(value) || value<1)){notice("Enter positive IDs separated by commas.");return;}
    update(list);commit();
   });
  }
  function selection(prefix,owner,data,scope,update,valueLevel=false){
   const ctx=context(data,scope),node=make("div","cp-fields");
   node.append(ids(prefix,"outer fold IDs",owner.outer_folds,values=>{owner.outer_folds=values;update();}),
    ids(prefix,"run IDs",owner.runs,values=>{owner.runs=values;update();}));
   if(scope==="model_selection")node.append(
    ids(prefix,"configuration IDs",owner.configs,values=>{owner.configs=values;update();}),
    field(prefix+" selected configurations only",owner.winner_only || false,value=>{owner.winner_only=value;update();commit();},null,"checkbox"));
   const wrapper=make("div");wrapper.append(node);
   if(data?.artifact || data?.evaluation){
    wrapper.append(filters(prefix+" data filter",valueLevel ? owner.where || {} : data.where || {},ctx.data_filters || [],next=>{
     if(valueLevel)owner.where=next;else data.where=next;update();
    }));
   }else wrapper.append(filters(prefix+" hyperparameter filter",owner.where || {},ctx.hyperparameters || [],next=>{owner.where=next;update();}));
   if(ctx.error)wrapper.append(make("p","cp-help",ctx.error));
   return wrapper;
  }
  const SPLIT_NAMES={training:"Training",validation:"Validation",test:"Test"};
  function quantityLabel(ctx,id){
   const info=(ctx.quantity_info || []).find(item=>item.id===id) || {};
   const metric=String(info.metric || id.split(":").pop()).replace(/_score$/,"").replace(/_loss$/," loss").replace(/_/g," ");
   const text=info.split ? (SPLIT_NAMES[info.split] || info.split)+" "+metric : metric;
   return text.charAt(0).toUpperCase()+text.slice(1);
  }
  const specKey=spec=>JSON.stringify([spec.kind,spec.path || spec.quantity || spec.field || "",
   spec.kind==="metric" ? (spec.scope && spec.scope!=="row" ? spec.scope : "final_runs") : spec.kind==="hyperparameter" ? spec.values || "selected" : ""]);
  function valueGroups(data){
   const finals=context(data,"final_runs"),selection=context(data,"model_selection"),groups=[];
   groups.push(["Typed by hand",[[{kind:"text"},"Manual text"],[{kind:"row_label"},"Row name"]]]);
   const categories=new Map();
   for(const item of finals.properties || []){
    if(!categories.has(item.category))categories.set(item.category,[]);
    const values=item.values || [],example=values.length===1 ? " · "+values[0] : values.length ? " · "+values.length+" values" : "";
    categories.get(item.category).push([{kind:"property",path:item.id},item.label,item.label+example]);
   }
   for(const [category,items] of categories)groups.push([category,items]);
   const metrics=(ctx,scope,test)=>(ctx.quantities || []).filter(test).map(id=>[{kind:"metric",quantity:id,scope},quantityLabel(ctx,id),
    quantityLabel(ctx,id)+(scope==="model_selection" ? " · model selection" : "")]);
   groups.push(["Results · final runs",metrics(finals,"final_runs",id=>id.startsWith("result:"))]);
   groups.push(["Results · model selection",metrics(selection,"model_selection",id=>id.startsWith("result:"))]);
   groups.push(["Time and size · final runs",metrics(finals,"final_runs",id=>id.startsWith("derived:"))]);
   groups.push(["Logged curves · final runs",metrics(finals,"final_runs",id=>!/^(result|derived|assessment|hp):/.test(id))]);
   const varied=new Set((selection.hyperparameters || []).filter(item=>item.varying).map(item=>item.name));
   const parameters=(ctx,values,suffix)=>[...(ctx.hyperparameters || [])].sort((a,b)=>(varied.has(b.name)-varied.has(a.name)) || a.name.localeCompare(b.name))
    .map(item=>[{kind:"hyperparameter",path:item.name,values},item.name+suffix,item.name+suffix+(varied.has(item.name) ? " · varied" : "")]);
   groups.push(["Hyperparameters · selected for final runs",parameters(finals,"selected","")]);
   groups.push(["Hyperparameters · values tried in model selection",parameters(selection,"tried"," (tried)")]);
   if(data?.artifact)groups.push(["Recorded fields",(finals.defaults?.table_columns || []).map(name=>[{kind:"field",field:name},name])]);
   return {groups:groups.filter(([,items])=>items.length),loading:!finals.quantities && !finals.error && !!(data?.experiments?.length || data?.artifact),error:finals.error};
  }
  function valuePicker(prefix,value,data,choose){
   const {groups,loading,error}=valueGroups(data),node=make("label","cp-field"),control=document.createElement("select");
   node.append(make("span","",prefix+" value"));control.setAttribute("aria-label",prefix+" value");
   const entries=new Map(),current=specKey(value);
   for(const [title,items] of groups){
    const group=document.createElement("optgroup");group.label=title;
    for(const [spec,label,display] of items){const key=specKey(spec);entries.set(key,[spec,label]);group.append(new Option(display || label,key));}
    control.append(group);
   }
   if(!entries.has(current))control.prepend(new Option("Current: "+(value.path || value.quantity || value.field || value.kind),current));
   control.value=current;
   control.addEventListener("change",()=>{const [spec,label]=entries.get(control.value) || [];if(spec)choose(copy(spec),label,entries.get(current)?.[1]);});
   node.append(control);
   if(loading)node.append(make("p","cp-help","Loading what this experiment recorded…"));
   else if(error)node.append(make("p","cp-help",error));
   else if(!data?.experiments?.length && !data?.artifact)node.append(make("p","cp-help","Choose an experiment for a row to list its dataset, data loader, results and hyperparameters."));
   return node;
  }
  function labels(){
   const found=[];
   for(const row of view().options?.rows || [])for(const item of row.data?.experiments || [])
    if(item?.label && !found.includes(item.label))found.push(item.label);
   return found;
  }
  function only(data,label){
   if(!label || !data?.experiments)return data;
   return {...data,experiments:data.experiments.filter(item=>item?.label===label)};
  }
  function valueEditor(prefix,value,row,update,rename=null){
   const node=make("div");
   const data=only(value.data ?? row?.data ?? view().data ?? {},value.experiment);
   const named=labels();
   if(value.data===undefined && value.kind!=="text" && value.kind!=="row_label" && (named.length>1 || value.experiment))
    node.append(field(prefix+" reads experiment",value.experiment || "",label=>{
     if(label)value.experiment=label;else delete value.experiment;update(value);commit();
    },[["","Every experiment of the row"],...named.map(label=>[label,"Experiment labelled "+label])]));
   node.append(valuePicker(prefix,value,data,(spec,label,previous)=>{
    if(value.decimals!==undefined && spec.kind==="metric")spec.decimals=value.decimals;
    if(value.data!==undefined)spec.data=value.data;
    if(value.experiment)spec.experiment=value.experiment;
    update(spec);rename?.(label,previous);commit();
   }));
   if(value.kind==="row_label" || value.kind==="property" || value.kind==="hyperparameter"){
    if(value.kind==="hyperparameter")node.append(make("p","cp-help",value.values==="tried"
     ? "Every value of this hyperparameter in the model-selection configurations; null values read as none."
     : "Value in the configuration selected for the final runs; null values read as none."));
   }else if(value.kind==="text"){
    node.append(field(prefix+" default text",value.text || "",text=>{value.text=text;update(value);commit();}));
   }else{
    const fields=make("div","cp-fields"),statistic=value.statistic || (value.kind==="metric" ? "mean":"unique");
    fields.append(field(prefix+" statistic",statistic,statistic=>{value.statistic=statistic;value.spread="none";update(value);commit();},
     [["mean","Mean"],["median","Median"],["min","Minimum"],["max","Maximum"],["sum","Sum"],["std","Sample standard deviation"],["count","Count"],["unique","Unique value(s)"],["first","First value"]]));
    if(value.kind==="metric"){
     const ctx=context(data,value.scope && value.scope!=="row" ? value.scope : "final_runs");
     const number=(label,key,valid,fallback)=>field(prefix+" "+label,value[key] ?? fallback,text=>{
      const parsed=Number(text);if(text==="" || parsed===fallback){delete value[key];update(value);commit();}
      else if(valid(parsed)){value[key]=parsed;update(value);commit();}
     },null,"number");
     fields.append(field(prefix+" uncertainty",value.spread || "none",spread=>{value.spread=spread;update(value);commit();},
      [["none","None"],["std","Population SD"],["sample_std","Sample SD"],["sem","Standard error"],["ci95","95% CI"],["stored","Supplied spread"]]),
      field(prefix+" uncertainty style",value.style || "±",style=>{value.style=style;update(value);commit();},[["±","mean ± spread"],["()","mean (spread)"]]),
      field(prefix+" per run, divided by",value.per || "",per=>{if(per)value.per=per;else delete value.per;update(value);commit();},
       [["","Nothing"],...(ctx.quantities || []).filter(id=>id!==value.quantity).map(id=>[id,quantityLabel(ctx,id)])]),
      number("unit divisor","divide_by",item=>item>0,1),
      field(prefix+" relative to",value.relative_to || "",column=>{if(column)value.relative_to=column;else delete value.relative_to;update(value);commit();},
       [["","Absolute value"],...(view().options?.columns || []).filter(item=>item.value!==value).map(item=>[item.id,"Ratio to the first row with the same "+(item.name || item.id)])]),
      field(prefix+" sampling unit",value.unit || "auto",unit=>{value.unit=unit;update(value);commit();},
       [["auto","Auto: outer folds when available, otherwise runs"],["run","Runs"],["outer_fold","Outer-fold means"]]),
      field(prefix+" decimals",value.decimals ?? 2,text=>{const number=Number(text);if(Number.isInteger(number) && number>=0 && number<=12){value.decimals=number;update(value);commit();}},null,"number"));
     if(!/^(result|derived|assessment):/.test(value.quantity || ""))
      fields.append(field(prefix+" endpoint",String(value.at ?? "best"),at=>{value.at=at;update(value);commit();},[["best","Best checkpoint"],["last","Last recorded value"]]));
    }
    node.append(fields);
   }
   if(value.kind!=="text" && value.kind!=="row_label"){
    const advanced=details(prefix+" source and run selection",prefix+":advanced");
    advanced.append(sourceField(prefix,value.data,data=>{if(data===undefined)delete value.data;else value.data=data;update(value);},true));
    if(value.kind==="metric" || value.kind==="field")
     advanced.append(selection(prefix,value,data,value.scope && value.scope!=="row" ? value.scope : "final_runs",()=>update(value),true));
    node.append(advanced);
   }
   return node;
  }
  function nextId(items,prefix){let index=1;while(items.some(item=>item.id===prefix+"_"+index))index++;return prefix+"_"+index;}
  function rename(column,name){
   const old=column.name;column.name=name;
   const p=view().presentation;if(!p)return;
   if(p.columns)p.columns=p.columns.map(value=>value===old ? name:value);
   if(p.group_by)p.group_by=p.group_by.map(value=>value===old ? name:value);
   if(p.sort)for(const item of p.sort)if(item.column===old)item.column=name;
   for(const key of ["labels","formats","where"])if(p[key] && old in p[key]){p[key][name]=p[key][old];delete p[key][old];}
   if(p.pivot)for(const key of ["rows","columns","value"])if(p.pivot[key]===old)p.pivot[key]=name;
  }
  function receive(result,document){if(key(document)!==key(currentDocument()))return;editable=result.editable;editableKey=key(document);render();}
  function render(){
   const target=el("cp-table-builder");if(!target)return;
   target.hidden=!view()?.table;target.replaceChildren();if(target.hidden)return;
   target.append(make("legend","","Rows and column values"));
   if(view().table!=="comparison"){
    target.append(make("p","cp-help","Build editable rows and columns from the displayed values, then attach experiment metrics or hyperparameters. Save explicitly to replace the saved item."));
    target.append(button("Build editable rows and columns",()=>{
     if(!editable || editableKey!==key(currentDocument())){notice("Render this table first to load its values.");return;}
     const previous=currentDocument(),document={...copy(editable),name:previous.name,description:previous.description};
     document.presentation=Object.fromEntries(Object.entries(previous.presentation || {}).filter(([name])=>["caption","font_size","row_height","striped"].includes(name)));
     openDocument(document,{examples:state.examplesMode,savedId:state.savedId});
    }));return;
   }
   loadCatalog();
   const options=view().options;options.rows ||= [];options.columns ||= [];
   target.append(make("p","cp-help","Each row is an experiment. Each column picks what MLWiz recorded about it: dataset, data splits and loader, model, protocol, results, time, selected or tried hyperparameters, or text typed by hand. Override single cells for exceptions; table layout applies after the values are fetched."));
   const columns=make("div","cp-table-definitions");
   options.columns.forEach((column,index)=>{
    const prefix="Column "+(index+1),card=details(column.name || prefix,"column:"+column.id);
    card.classList.add("cp-builder-column");card.dataset.columnId=column.id;
    const controls=make("div","cp-grid-actions");
    controls.append(button("Remove column",()=>{
     options.columns.splice(index,1);for(const row of options.rows)if(row.cells)delete row.cells[column.id];
     const p=view().presentation;if(p){if(p.columns)p.columns=p.columns.filter(name=>name!==column.name);for(const key of ["labels","formats","where"])if(p[key])delete p[key][column.name];
      if(p.sort)p.sort=p.sort.filter(item=>item.column!==column.name);if(p.group_by)p.group_by=p.group_by.filter(name=>name!==column.name);
      if(p.pivot && Object.values(p.pivot).includes(column.name))delete p.pivot;}
     commit();
    }),button("Move column left",()=>{if(index){[options.columns[index-1],options.columns[index]]=[column,options.columns[index-1]];commit();}}),
    button("Move column right",()=>{if(index<options.columns.length-1){[options.columns[index+1],options.columns[index]]=[column,options.columns[index+1]];commit();}}),
    button("Use column definition for every row",()=>{for(const row of options.rows)if(row.cells)delete row.cells[column.id];commit();}));
    card.append(field(prefix+" name",column.name || "",name=>{rename(column,name);commit();}),controls,
     make("p","cp-help","Choices come from the first row with an experiment. Changing the value replaces this column's cell overrides."));
    const sample=options.rows.find(row=>row.data?.experiments?.length || row.data?.artifact || row.data?.evaluation) || options.rows[0];
    const before=specKey(column.value || {kind:"text"});
    card.append(valueEditor(prefix,column.value || {kind:"text"},sample,value=>{
     column.value=value;
     if(before!==specKey(value))for(const row of options.rows)if(row.cells)delete row.cells[column.id];
    },(label,previous)=>{if(label && (!column.name || /^Column \d+$/.test(column.name) || column.name===previous) && !options.columns.some(other=>other!==column && other.name===label))rename(column,label);}));
    columns.append(card);
   });
   target.append(make("strong","","Columns"),columns,button("Add column",()=>{
    const id=nextId(options.columns,"column");let number=options.columns.length+1;
    while(options.columns.some(column=>column.name==="Column "+number))number++;
    const name="Column "+number;
    options.columns.push({id,name,value:{kind:"text"}});if(view().presentation?.columns?.length)view().presentation.columns.push(name);
    expanded.add("column:"+id);commit();
    target.querySelector('[data-column-id="'+id+'"]')?.scrollIntoView?.({block:"start",behavior:"smooth"});
   }));
   const rows=make("div","cp-table-definitions");
   options.rows.forEach((row,index)=>{
    const prefix="Row "+(index+1),card=details(row.name || prefix,"row:"+row.id);
    card.classList.add("cp-builder-row");card.dataset.rowId=row.id;
    card.append(field(prefix+" name",row.name || "",name=>{row.name=name;commit();}),
     sourceField(prefix,row.data,data=>{row.data=data || {};}));
    if(row.data?.experiments?.length){
     const list=make("div","cp-fields"),experiments=row.data.experiments;
     experiments.forEach((item,position)=>{
      if(typeof item!=="object")return;
      const line=make("div","cp-table-control-row"),name=prefix+" experiment "+(position+1);
      line.append(field(name+" label · "+item.path,item.label || "",label=>{item.label=label;commit();}));
      if(experiments.length>1)line.append(button("Remove "+name,()=>{experiments.splice(position,1);commit();}));
      list.append(line);
     });
     const choices=((state.examplesMode ? state.exampleExperiments : state.experiments) || []).filter(item=>!experiments.some(other=>other?.path===item.path));
     list.append(field(prefix+" add experiment","",path=>{
      if(!path)return;const used=new Set(experiments.map(item=>item?.label));let number=experiments.length+1;
      while(used.has("Experiment "+number))number++;
      experiments.push({path,label:"Experiment "+number});commit();
     },[["","Add another experiment, read by columns through its label…"],...choices.map(item=>[item.path,item.path])]));
     card.append(list);
    }
    if(row.data?.experiments?.length || row.data?.artifact || row.data?.evaluation){
     const runs=details(prefix+" run selection","row:"+row.id+":runs");
     runs.append(make("p","cp-help","Restrict the outer folds, runs, configurations or hyperparameter values read by this row's result columns."),
      selection(prefix,row,row.data,"model_selection",()=>{}));
     card.append(runs);
    }
    const actions=make("div","cp-grid-actions");
    actions.append(button("Duplicate row",()=>{const next=copy(row);next.id=nextId(options.rows,"row");options.rows.splice(index+1,0,next);expanded.add("row:"+next.id);commit();}),
     button("Remove row",()=>{options.rows.splice(index,1);commit();}),
     button("Move row up",()=>{if(index){[options.rows[index-1],options.rows[index]]=[row,options.rows[index-1]];commit();}}),
     button("Move row down",()=>{if(index<options.rows.length-1){[options.rows[index+1],options.rows[index]]=[row,options.rows[index+1]];commit();}}));
    card.append(actions,make("strong","","Cells"));
    for(const column of options.columns){
     const label=prefix+" / "+(column.name || column.id),override=row.cells?.[column.id];
     const save=value=>{row.cells ||= {};if(value===undefined)delete row.cells[column.id];else row.cells[column.id]=value;};
     if(column.value?.kind==="text" && (override===undefined || typeof override!=="object" || override===null)){
      card.append(field(label,override ?? column.value.text ?? "",text=>{save(text);commit();}));
     }else if(override===undefined){
      if(column.value?.kind!=="row_label")card.append(button("Customize "+label,()=>{save(copy(column.value));expanded.add("cell:"+row.id+":"+column.id);commit();}));
     }else{
      const cell=details(label,"cell:"+row.id+":"+column.id);
      if(typeof override==="object" && override!==null)
       cell.append(valueEditor(label,override.kind ? override : {...copy(column.value || {kind:"text"}),...copy(override)},row,save));
      else cell.append(field(label,override ?? "",text=>{save(text);commit();}));
      cell.append(button("Use column value for "+label,()=>{save(undefined);commit();}));card.append(cell);
     }
    }
    rows.append(card);
   });
   target.append(make("strong","","Rows"),rows,button("Add row",()=>{
    const row={id:nextId(options.rows,"row"),name:"New row",data:{},cells:{}};
    options.rows.push(row);expanded.add("row:"+row.id);commit();
    target.querySelector('[data-row-id="'+row.id+'"]')?.scrollIntoView?.({block:"start",behavior:"smooth"});
   }),button("Refresh experiment choices",()=>{contexts.clear();catalogMode=null;render();}),
   field("Stop on unavailable cells",options.strict || false,value=>{options.strict=value;commit();},null,"checkbox"));
  }
  return {render,receive};
 }
 window.MLWizAnalysisTableBuilder={create};
})();
