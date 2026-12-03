const {test}=require("node:test");
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path");
const {JSDOM}=require("jsdom");
const assets=path.resolve(__dirname,"../../mlwiz/ui/web_assets");
const clone=value=>JSON.parse(JSON.stringify(value));
const tick=async()=>{for(let i=0;i<4;i++)await new Promise(r=>setTimeout(r,3));};
function setup(document,intercept){
 const dom=new JSDOM(fs.readFileSync(path.join(assets,"index.html"),"utf8"),{runScripts:"outside-only",url:"http://localhost"});
 const w=dom.window,d=w.document;w.eval(fs.readFileSync(path.join(assets,"analysis_table_builder.js"),"utf8"));
 const state={view:clone(document),examplesMode:false,experiments:[{path:"fixed",label:"Fixed"},{path:"adaptive",label:"Adaptive"}]},notices=[];
 const make=(tag,cls="",text="")=>{const node=d.createElement(tag);node.className=cls;node.textContent=text;return node;};
 const metadata=data=>({quantities:data.experiments?.[0]?.path==="adaptive" ? ["result:adaptive_score"] : ["result:test_main_score","result:validation_main_score","derived:elapsed_seconds","scores:validation_main_score"],
  quantity_info:[{id:"result:test_main_score",split:"test",metric:"main_score"},{id:"result:validation_main_score",split:"validation",metric:"main_score"},{id:"derived:elapsed_seconds",metric:"elapsed_seconds"}],
  properties:data.experiments?.length ? [{id:"dataset.samples",category:"Dataset",label:"Samples",values:["100"]},{id:"loader.batch_size",category:"Data loader",label:"Batch size",values:["32"]}] : [],
  hyperparameters:[{name:"hidden_units",values:[64,128],numeric:true,varying:true},{name:"epochs",values:[5],numeric:true,varying:false}],
  data_filters:[{name:"Dataset",values:["A","B"]}],defaults:{table_columns:["Dataset","Value"]}});
 let builder;
 builder=w.MLWizAnalysisTableBuilder.create({state,el:id=>d.getElementById(id),make,currentDocument:()=>clone(state.view),
  openDocument:doc=>{state.view=clone(doc);builder.render();},changed:()=>{},notice:value=>notices.push(value),
  api:async()=>({inputs:[{data:{artifact:"records"},schema:{kind:"records"},provenance:{title:"Recorded values"}}]}),
  post:async(url,body)=>{const response=intercept?.(body);return response || metadata(body.data);}});
 builder.render();
 const field=label=>Array.from(d.querySelectorAll("[aria-label]")).find(node=>node.getAttribute("aria-label")===label);
 const change=(label,value)=>{const control=field(label);assert.ok(control,label);if(control.type==="checkbox")control.checked=value;else control.value=value;control.dispatchEvent(new w.Event("change"));};
 const choose=(label,text)=>{const control=field(label);assert.ok(control,label);const option=Array.from(control.options).find(item=>item.textContent===text);
  assert.ok(option,label+": "+text+" in "+Array.from(control.options).map(item=>item.textContent).join(" | "));control.value=option.value;control.dispatchEvent(new w.Event("change"));};
 const groups=label=>Array.from(field(label).querySelectorAll("optgroup")).map(group=>group.label);
 return {dom,w,d,state,builder,field,change,choose,groups,notices,button:(text,root=d)=>Array.from(root.querySelectorAll("button")).find(node=>node.textContent===text)};
}
function table(){return {table:"comparison",data:{},options:{rows:[{id:"moon",name:"Moon",data:{},cells:{type:"Synthetic"}}],
 columns:[{id:"dataset",name:"Dataset",value:{kind:"row_label"}},{id:"type",name:"Type",value:{kind:"text"}}]}};}
test("rows are experiments and columns pick what MLWiz recorded about them",async()=>{
 const h=setup(table());
 try{
  await tick();h.button("Add row").click();h.change("Row 2 name","New dataset");
  h.choose("Row 2 experiment","Experiment · fixed");await tick();h.change("Row 2 / Type","Real-world");
  assert.deepEqual(clone(h.state.view.options.rows[1].data),{experiments:[{path:"fixed",label:"Fixed"}]});
  assert.equal(h.state.view.options.rows[1].scope,undefined);
  h.button("Add column").click();await tick();
  assert.deepEqual(h.groups("Column 3 value"),["Typed by hand","Dataset","Data loader","Results · final runs","Results · model selection",
   "Time and size · final runs","Logged curves · final runs","Hyperparameters · selected for final runs","Hyperparameters · values tried in model selection"]);
  h.choose("Column 3 value","Samples · 100");
  let columns=h.state.view.options.columns;
  assert.equal(columns[2].name,"Samples");assert.deepEqual(clone(columns[2].value),{kind:"property",path:"dataset.samples"});
  h.button("Add column").click();await tick();h.choose("Column 4 value","Test main");
  assert.equal(columns[3].name,"Test main");assert.deepEqual(clone(columns[3].value),{kind:"metric",quantity:"result:test_main_score",scope:"final_runs"});
  h.change("Column 4 uncertainty","sample_std");h.change("Column 4 decimals","1");
  assert.equal(columns[3].value.spread,"sample_std");assert.equal(columns[3].value.decimals,1);
  assert.equal(h.field("Column 4 endpoint"),undefined);
  h.button("Add column").click();await tick();h.choose("Column 5 value","hidden_units · varied");
  h.button("Add column").click();await tick();h.choose("Column 6 value","hidden_units (tried) · varied");
  assert.deepEqual(clone(columns[4].value),{kind:"hyperparameter",path:"hidden_units",values:"selected"});
  assert.deepEqual(clone(columns[5].value),{kind:"hyperparameter",path:"hidden_units",values:"tried"});
  assert.equal(columns[5].name,"hidden_units (tried)");
  h.change("Column 4 name","Accuracy");h.choose("Column 4 value","Validation main · model selection");
  assert.equal(columns[3].name,"Accuracy");assert.equal(columns[3].value.scope,"model_selection");assert.equal(columns[3].value.decimals,1);
  h.change("Row 2 configuration IDs","1, 2");
  h.change("Row 2 hyperparameter filter add filter","hidden_units");h.change("Row 2 hyperparameter filter hidden_units","128");
  const row=h.state.view.options.rows[1];
  assert.deepEqual(clone(row.configs),[1,2]);assert.equal(row.where.hidden_units,128);
  h.button("Customize Row 2 / Accuracy").click();
  h.change("Row 2 / Accuracy source","1");await tick();
  h.choose("Row 2 / Accuracy value","Adaptive");
  assert.equal(row.cells[columns[3].id].data.experiments[0].path,"adaptive");
  assert.equal(row.cells[columns[3].id].quantity,"result:adaptive_score");
  h.button("Use column value for Row 2 / Accuracy").click();
  assert.equal(row.cells[columns[3].id],undefined);
  const saved=clone(h.state.view);h.state.view=clone(saved);h.builder.render();await tick();
  assert.equal(h.field("Column 3 value").selectedOptions[0].textContent,"Samples · 100");
  assert.equal(h.field("Row 2 / Type").value,"Real-world");
 }finally{h.dom.window.close();}
});
test("a row holds labelled experiments and columns choose one of them",async()=>{
 const doc=table();doc.options.rows[0].data={experiments:[{path:"fixed",label:"Fixed"}]};
 doc.options.columns.push({id:"score",name:"Score",value:{kind:"metric",quantity:"result:test_main_score",scope:"final_runs"}});
 doc.options.rows[0].cells={score:{runs:[2]}};
 const h=setup(doc);
 try{
  await tick();h.change("Row 1 add experiment","adaptive");await tick();
  const row=h.state.view.options.rows[0];
  assert.deepEqual(clone(row.data.experiments),[{path:"fixed",label:"Fixed"},{path:"adaptive",label:"Experiment 2"}]);
  h.change("Row 1 experiment 2 label · adaptive","AWN");assert.equal(row.data.experiments[1].label,"AWN");
  h.choose("Column 3 reads experiment","Experiment labelled AWN");
  const column=h.state.view.options.columns[2];assert.equal(column.value.experiment,"AWN");
  h.change("Column 3 statistic","sum");h.change("Column 3 unit divisor","60");h.change("Column 3 uncertainty style","()");
  h.choose("Column 3 relative to","Ratio to the first row with the same Dataset");
  await tick();h.choose("Column 3 per run, divided by","Adaptive");
  assert.deepEqual(clone(column.value),{kind:"metric",quantity:"result:test_main_score",scope:"final_runs",experiment:"AWN",
   statistic:"sum",spread:"none",divide_by:60,style:"()",relative_to:"dataset",per:"result:adaptive_score"});
  assert.deepEqual(clone(row.cells.score),{runs:[2]});
  assert.equal(h.field("Row 1 / Score run IDs").value,"2");
  assert.equal(h.field("Row 1 / Score reads experiment").value,"AWN");
  h.change("Row 1 run IDs","1, 3");assert.deepEqual(clone(row.runs),[1,3]);
 }finally{h.dom.window.close();}
});
test("column filters do not mutate a row's recorded-source selection",async()=>{
 const doc=table();doc.options.rows[0].data={artifact:"records",where:{Dataset:"A"}};
 doc.options.columns.push({id:"field",name:"Value",value:{kind:"field",field:"Value"}});
 const h=setup(doc);
 try{
  await tick();h.change("Column 3 data filter add filter","Dataset");h.change("Column 3 data filter Dataset","B");
  assert.deepEqual(clone(h.state.view.options.rows[0].data.where),{Dataset:"A"});
  assert.deepEqual(clone(h.state.view.options.columns[2].value.where),{Dataset:"B"});
 }finally{h.dom.window.close();}
});
test("snapshot tables expose an explicit editable-copy action",async()=>{
 const h=setup({table:"records",data:{artifact:"records"},name:"Published table",presentation:{caption:"Caption"}});
 try{
  h.builder.receive({editable:table()},h.state.view);
  h.button("Build editable rows and columns").click();
  assert.equal(h.state.view.table,"comparison");
  assert.equal(h.state.view.name,"Published table");
  assert.equal(h.state.view.presentation.caption,"Caption");
  assert.ok(h.button("Add row"));assert.ok(h.button("Add column"));
 }finally{h.dom.window.close();}
});
