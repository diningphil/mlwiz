const {test}=require("node:test");
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path");
const {JSDOM}=require("jsdom");
const assets=path.resolve(__dirname,"../../mlwiz/ui/web_assets");
const sources=[
 {data:{artifact:"topology"},schema:{kind:"summary",coordinates:{dataset:{type:"number",label:"Dataset"}},quantities:{"result:depth":{label:"Hidden layers"},"result:width":{label:"Backbone neurons"},"result:readout":{label:"Readout neurons"}}},provenance:{title:"Matched topology measurements"}},
 {data:{artifact:"scaling"},schema:{kind:"summary",coordinates:{share:{type:"number",label:"Training data"}},quantities:{"result:accuracy":{label:"Accuracy"},"result:loss":{label:"Loss"}}},provenance:{title:"Scaling measurements"}}
];
const response=body=>({ok:true,text:async()=>JSON.stringify(body)});
const deferred=()=>{let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b;});return {promise,resolve,reject};};
const tick=async()=>{for(let i=0;i<5;i++)await new Promise(r=>setTimeout(r,5));};
function context(data){
 const item=sources.find(item=>item.data.artifact===data.artifact),quantities=Object.keys(item.schema.quantities);
 return {available_scopes:["final_runs"],scope:"final_runs",sources:["Model"],outer_folds:[1],configs:[],runs:1,has_model_selection:false,
  quantities,histories:quantities,quantity_info:quantities.map(id=>({id,namespace:"result"})),hyperparameters:[],numeric_hyperparameters:[],varying_hyperparameters:[],
  data_filters:[{name:"dataset",label:"Dataset",values:["CreditCards","MiniBooNE","Spiral"]},{name:"cohort",label:"Cohort",values:["original","redone"]}],defaults:{history_quantities:[quantities[0]]},groupings:["source","quantity"],requirements:{},data_splits:{}};
}
function setup(intercept){
 const dom=new JSDOM(fs.readFileSync(path.join(assets,"index.html"),"utf8"),{runScripts:"outside-only",url:"http://localhost"});
 const w=dom.window,d=w.document,calls=[];
 w.fetch=async(url,options)=>{
  const body=options?.body ? JSON.parse(options.body) : undefined;calls.push({url,body});
  if(url==="/api/analysis/inputs")return response({inputs:sources});
  if(url==="/api/analysis/input-context"){
   if(intercept){const pending=intercept(body);if(pending)return pending;}
   return response(context(body.data));
  }
  if(url.endsWith("/start"))return response({job:{id:"job",status:"finished",errors:[],result:{kind:"plot",format:"png",image:"data:image/png;base64,abc",rows:1,warnings:[]}}});
  if(url==="/api/analysis/items" && options?.method==="POST")return response({id:"saved",document:body.document});
  return response({items:[]});
 };
 for(const name of ["analysis_documents.js","analysis_jobs.js","analysis_grid.js","analysis_series.js","analysis_interaction.js"])w.eval(fs.readFileSync(path.join(assets,name),"utf8"));
 w.eval(fs.readFileSync(path.join(assets,"custom_plots.js"),"utf8").replace("activate: initialize,","activate: initialize, testLoad:openDocument, testCurrent:currentDocument, testRefresh:refreshEditorContext, testBind:bind,"));
 const app=w.MLWizCustomPlots;
 const params=[{name:"scope",label:"Runs",type:"str",default:"final_runs",choices:["final_runs","model_selection"],section:"runs"},{name:"where",label:"Where",type:"dict",default:{},widget:"where",section:"runs"},{name:"quantities",label:"Quantities",type:"list",default:["result:depth"],widget:"quantities",derive:"histories",default_from:"history_quantities",section:"data"},
  ...["xlabel","ylabel"].map(name=>({name,label:name,type:"str",default:"",stage:"draw",section:"axes"})),
  ...["xticks","yticks","reference_lines","point_labels","series_styles"].map(name=>({name,label:name,type:"dict",default:{},stage:"draw",section:"axes"}))];
 app.state.registry={routines:[{name:"trajectory",kind:"plot",title:"Curves",description:"",params,layout:[{section:"data",title:"Curves"},{section:"axes",title:"Axes"}]}],style_defaults:{}};
 app.state.initialized=true;app.testBind();d.getElementById("cp-auto").checked=false;
 return {dom,w,d,app,calls,change:(selector,value)=>{const control=d.querySelector(selector);assert.ok(control,selector);control.value=value;control.dispatchEvent(new w.Event("change"));}};

}
const figure=()=>({data:{artifact:"topology"},views:[
 {plot:"trajectory",name:"Depth",options:{quantities:["result:depth"]}},
 {plot:"trajectory",name:"Width",options:{quantities:["result:width"],ylabel:"Old label",xticks:{"0":"Old tick"}},objects:{"axes/0/title":{fontsize:15}}},
 {plot:"trajectory",name:"Readout",options:{quantities:["result:readout"]}}]});

test("data, coordinates and quantities are independent across panel changes and native round trips",async()=>{
 const h=setup();
 try{
  h.app.testLoad(figure(),{savedId:"saved"});await tick();
  h.change('[aria-label="Panel to edit"]',"1");await tick();
  assert.equal(h.d.getElementById("cp-panel-data-title").textContent,"Data");
  assert.equal(h.d.getElementById("cp-panel-data").closest(".cp-grid-card"),h.d.querySelectorAll(".cp-grid-card")[1]);
  const dataset=h.d.querySelector('[aria-label="Measurement source"]');
  assert.match(dataset.textContent,/Matched topology measurements/);
  h.change('[aria-label="Measurement source"]',"1");await tick();
  assert.equal(h.app.state.view.data.artifact,"scaling");
  assert.equal(h.app.state.view.options.ylabel,"");
  assert.deepEqual(Object.keys(h.app.state.view.options.xticks),[]);
  assert.equal(h.app.state.view.objects,undefined);
  assert.deepEqual(Array.from(h.app.state.view.options.quantities),["result:accuracy"]);
  const quantity=h.d.querySelector(".cp-chips select");quantity.value="result:loss";quantity.dispatchEvent(new h.w.Event("change"));await tick();
  h.change('[aria-label="Coordinate for this plot"]',"share");
  h.change('[aria-label="Panel to edit"]',"0");await tick();
  assert.equal(h.app.state.view.data.artifact,"topology");
  assert.deepEqual(Array.from(h.app.state.view.options.quantities),["result:depth"]);
  const saved=JSON.parse(JSON.stringify(h.app.testCurrent()));
  assert.equal(saved.data,undefined);
  assert.equal(saved.views[1].data.artifact,"scaling");
  assert.equal(saved.views[1].data.coordinate,"share");
  h.app.testLoad(saved,{savedId:"saved",viewIndex:1});await tick();
  assert.deepEqual(Array.from(h.app.state.view.options.quantities),["result:accuracy","result:loss"]);
  assert.deepEqual(Array.from(h.app.state.document.views[2].options.quantities),["result:readout"]);
 }finally{h.dom.window.close();}
});

for(const failure of [false,true])test("a late "+(failure?"failed":"successful")+" context cannot change another panel",async()=>{
 const slow=deferred();let count=0;
 const h=setup(body=>body.data.artifact==="topology" && ++count===1 ? slow.promise : null);
 try{
  const doc=figure();doc.views[1].data={artifact:"scaling"};doc.views[1].options.quantities=["result:accuracy"];
  h.app.testLoad(doc);await tick();
  h.change('[aria-label="Panel to edit"]',"1");await tick();
  assert.equal(h.app.state.context.quantities[0],"result:accuracy");
  if(failure)slow.reject(new Error("Late failure"));else slow.resolve(response(context({artifact:"topology"})));
  await tick();
  assert.equal(h.app.state.context.quantities[0],"result:accuracy");
  assert.deepEqual(Array.from(h.app.state.view.options.quantities),["result:accuracy"]);
  assert.doesNotMatch(h.d.getElementById("cp-notice").textContent,/Late failure/);
 }finally{h.dom.window.close();}
});

test("a panel can change the dataset rows inside an artifact, select several, clear and reopen without changing other plots",async()=>{
 const h=setup();
 try{
  const doc=figure();doc.views[1].options.where={dataset:"CreditCards"};
  h.app.testLoad(doc,{viewIndex:1});await tick();
  const original=JSON.parse(JSON.stringify(h.app.testCurrent()));
  h.change('[aria-label="Data filter: dataset"]',JSON.stringify("MiniBooNE"));await tick();
  assert.equal(h.app.state.view.data.where.dataset,"MiniBooNE");
  assert.equal(h.app.state.view.options.where.dataset,undefined);
  let saved=JSON.parse(JSON.stringify(h.app.testCurrent()));
  assert.deepEqual(saved.views[0],original.views[0]);assert.deepEqual(saved.views[2],original.views[2]);
  h.app.testLoad(saved,{viewIndex:1});await tick();
  assert.equal(h.d.querySelector('[aria-label="Data filter: dataset"]').value,JSON.stringify("MiniBooNE"));
  h.change('[aria-label="Add data filter"]',"cohort");await tick();
  assert.equal(h.app.state.view.data.where.cohort,"original");
  const several=Array.from(h.d.querySelectorAll("button")).find(button=>button.textContent==="Choose several");several.click();await tick();
  const select=h.d.querySelector('[aria-label="Data filter: dataset"]');
  for(const option of select.options)option.selected=["CreditCards","MiniBooNE"].includes(JSON.parse(option.value));
  select.dispatchEvent(new h.w.Event("change"));await tick();
  assert.deepEqual(Array.from(h.app.state.view.data.where.dataset),["CreditCards","MiniBooNE"]);
  const remove=Array.from(h.d.querySelectorAll("button")).find(button=>button.textContent==="Remove filter");remove.click();await tick();
  assert.equal(h.app.state.view.data.where.dataset,undefined);
  saved=JSON.parse(JSON.stringify(h.app.testCurrent()));h.app.testLoad(saved,{viewIndex:1});await tick();
  assert.equal(h.app.state.view.data.where.cohort,"original");
 }finally{h.dom.window.close();}
});

test("replacing a plot input selects an available run scope instead of retaining incompatible rows",async()=>{
 const h=setup();
 try{
  const doc=figure();doc.views[0].options.scope="model_selection";
  h.app.testLoad(doc);await tick();
  assert.equal(h.app.state.view.options.scope,"final_runs");
  assert.equal(h.app.state.document.views[1].options.scope,"final_runs");
 }finally{h.dom.window.close();}
});

test("plot controls live inside their card, survive layout redraws and return home for standalone plots",async()=>{
 const h=setup();
 try{
  h.app.testLoad(figure());await tick();
  const editor=h.d.getElementById("cp-plot-editor"),data=h.d.getElementById("cp-panel-data");
  assert.equal(editor.closest(".cp-grid-card"),h.d.querySelector(".cp-grid-card"));
  assert.equal(h.d.getElementById("cp-figure-controls").contains(editor),false);
  assert.equal(h.d.getElementById("cp-plot-editor-home").contains(editor),false);
  h.change('[aria-label="Columns"]',"3");await tick();
  assert.equal(h.d.getElementById("cp-plot-editor"),editor);
  assert.equal(data.closest(".cp-grid-card"),h.d.querySelector(".cp-grid-card"));
  h.change('[aria-label="Panel to edit"]',"1");await tick();
  assert.equal(data.closest(".cp-grid-card"),h.d.querySelectorAll(".cp-grid-card")[1]);
  const active=data.closest("details");active.open=false;await tick();
  assert.equal(data.closest("details").open,false);
  const third=h.d.querySelectorAll(".cp-grid-card")[2];third.open=true;await tick();
  assert.equal(h.app.state.viewIndex,2);
  assert.equal(data.closest(".cp-grid-card"),h.d.querySelectorAll(".cp-grid-card")[2]);
  assert.equal(h.d.querySelectorAll("#cp-panel-data").length,1);
  h.app.testLoad({plot:"trajectory",data:{artifact:"topology"}});await tick();
  assert.equal(h.d.getElementById("cp-plot-editor-home").contains(editor),true);
  assert.equal(h.d.getElementById("cp-plot-editor-home").hidden,false);
  assert.equal(h.d.getElementById("cp-panel-controls").hidden,true);
 }finally{h.dom.window.close();}
});

test("source labels distinguish a measurement collection from dataset rows",async()=>{
 const h=setup();
 try{
  h.app.testLoad(figure());await tick();
  const source=h.d.querySelector('[aria-label="Measurement source"]');
  assert.match(source.textContent,/Recorded data/);
  assert.doesNotMatch(source.textContent,/Dataset:/);
  assert.equal(source.closest("label").classList.contains("cp-field"),true);
  assert.equal(h.d.querySelector('[aria-label="Search measurement sources"]').type,"search");
  h.change('[aria-label="Add data filter"]',"dataset");await tick();
  assert.ok(h.d.querySelector('[aria-label="Data filter: dataset"]'));
  assert.match(h.d.getElementById("cp-data-filters").textContent,/Choose rows within this source/);
 }finally{h.dom.window.close();}
});
