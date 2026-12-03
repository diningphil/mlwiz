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
 const metadata=data=>({quantities:[data.experiments?.[0]?.path==="adaptive" ? "result:adaptive_score":"result:test_main_score","result:validation_main_score"],
  hyperparameters:[{name:"hidden_units",values:[64,128],numeric:true}],
  data_filters:[{name:"Dataset",values:["A","B"]}],defaults:{table_columns:["Dataset","Value"]}});
 let builder;
 builder=w.MLWizAnalysisTableBuilder.create({state,el:id=>d.getElementById(id),make,currentDocument:()=>clone(state.view),
  openDocument:doc=>{state.view=clone(doc);builder.render();},changed:()=>{},notice:value=>notices.push(value),
  api:async()=>({inputs:[{data:{artifact:"records"},schema:{kind:"records"},provenance:{title:"Recorded values"}}]}),
  post:async(url,body)=>{const response=intercept?.(body);return response || metadata(body.data);}});
 builder.render();
 const field=label=>Array.from(d.querySelectorAll("[aria-label]")).find(node=>node.getAttribute("aria-label")===label);
 const change=(label,value)=>{const control=field(label);assert.ok(control,label);if(control.type==="checkbox")control.checked=value;else control.value=value;control.dispatchEvent(new w.Event("change"));};
 return {dom,w,d,state,builder,field,change,notices,button:(text,root=d)=>Array.from(root.querySelectorAll("button")).find(node=>node.textContent===text)};
}
function table(){return {table:"comparison",data:{},options:{rows:[{id:"moon",name:"Moon",data:{},cells:{type:"Synthetic"}}],
 columns:[{id:"dataset",name:"Dataset",value:{kind:"row_label"}},{id:"type",name:"Type",value:{kind:"text"}}]}};}
test("Table 3 style rows gain manual cells and independently bound metric/hyperparameter columns",async()=>{
 const h=setup(table());
 try{
  await tick();h.button("Add row").click();h.change("Row 2 name","New dataset");
  h.change("Row 2 source","0");await tick();h.change("Row 2 / Type","Real-world");
  h.button("Add column").click();h.change("Column 3 name","Accuracy");h.change("Column 3 value type","metric");await tick();
  h.change("Column 3 metric","result:validation_main_score");h.change("Column 3 run scope","model_selection");await tick();
  h.change("Column 3 configuration IDs","1, 2");
  h.change("Column 3 hyperparameter filter add filter","hidden_units");
  h.change("Column 3 hyperparameter filter hidden_units","128");
  let col=h.state.view.options.columns[2];
  assert.equal(col.value.scope,"model_selection");assert.deepEqual(clone(col.value.configs),[1,2]);
  assert.equal(col.value.where.hidden_units,128);
  assert.deepEqual(clone(h.state.view.options.rows[0].data),{});
  assert.equal(h.state.view.options.rows[1].cells.type,"Real-world");
  assert.equal(h.state.view.options.rows[1].where,undefined);
  h.button("Customize Row 2 / Accuracy").click();
  h.change("Row 2 / Accuracy source","1");await tick();
  h.change("Row 2 / Accuracy run scope","final_runs");await tick();
  h.change("Row 2 / Accuracy metric","result:adaptive_score");
  const row=h.state.view.options.rows[1],id=col.id;
  assert.equal(row.data.experiments[0].path,"fixed");
  assert.equal(row.cells[id].data.experiments[0].path,"adaptive");
  assert.equal(col.value.data,undefined);
  h.button("Use column value for Row 2 / Accuracy").click();
  assert.equal(row.cells[id],undefined);
  const saved=clone(h.state.view);h.state.view=clone(saved);h.builder.render();
  assert.equal(h.field("Column 3 metric").value,"result:validation_main_score");
  assert.equal(h.field("Row 2 / Type").value,"Real-world");
  h.button("Add column").click();h.change("Column 4 value type","hyperparameter");await tick();
  h.change("Column 4 hyperparameter","hidden_units");
  assert.equal(h.state.view.options.columns[3].value.path,"hidden_units");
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
