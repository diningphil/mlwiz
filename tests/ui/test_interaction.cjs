const {test}=require("node:test");
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path");
const {JSDOM}=require("jsdom");
const assets=path.resolve(__dirname,"../../mlwiz/ui/web_assets");
function setup(){
 const dom=new JSDOM("<!doctype html><body><div id='preview'></div></body>",{runScripts:"outside-only",url:"http://localhost"});
 const w=dom.window;
 w.HTMLDialogElement.prototype.showModal=function(){this.open=true;};
 w.HTMLDialogElement.prototype.close=function(){this.open=false;this.dispatchEvent(new w.Event("close"));};
 w.eval(fs.readFileSync(path.join(assets,"analysis_interaction.js"),"utf8"));
 return {dom,w,api:w.MLWizAnalysisInteraction,target:w.document.getElementById("preview")};
}
const object=(kind="line")=>({key:"axes/0/"+kind+"/Series/0",element_id:"mlwiz-object",view_index:1,kind,label:"Series",
 properties:[{name:"alpha",label:"Opacity",type:"number",value:1,minimum:0,maximum:1},
             {name:"visible",label:"Visible",type:"checkbox",value:true},
             {name:"color",label:"Colour",type:"color",value:"#0072b2"}]});
const svg=kind=>'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><g id="mlwiz-object">'+
 (kind==="text" ? '<text x="5" y="20">Label</text>' : kind==="bar" ? '<rect x="10" y="10" width="10" height="30"/>' : '<path d="M 0 0 L 50 50" fill="none" stroke="#0072b2"/>')+'</g></svg>';
for(const kind of ["line","points","bar","band","text","image","patch","legend"]){
 test("clicking "+kind+" opens its style dialog and applies only edited properties",()=>{
  const {dom,w,api,target}=setup();let edit;
  try{
   assert.equal(api.mount({target,result:{format:"svg",image:svg(kind),objects:[object(kind)]},isCurrent:()=>true,apply:(...args)=>edit=args,notice:()=>{}}),true);
   target.querySelector('[data-plot-object] path, [data-plot-object] rect, [data-plot-object] text').dispatchEvent(new w.MouseEvent("click",{bubbles:true}));
   const dialog=w.document.querySelector("dialog");assert.ok(dialog.open);
   const input=dialog.querySelector('[aria-label="Opacity"]');input.value=".4";input.dispatchEvent(new w.Event("input"));
   [...dialog.querySelectorAll("button")].find(button=>button.textContent==="Apply style").click();
   assert.equal(edit[0].view_index,1);assert.equal(edit[1].alpha,.4);
   assert.deepEqual(Object.keys(edit[1]),["alpha"]);
   assert.equal(w.document.querySelector("dialog"),null);
  }finally{dom.window.close();}
 });
}
test("cancel, reset and stale-preview guards prevent unintended edits",()=>{
 const {dom,w,api,target}=setup();let edits=0,reset=false,current=true,notices=0;
 try{
  api.mount({target,result:{format:"svg",image:svg("line"),objects:[object()]},isCurrent:()=>current,apply:(o,p,r)=>{edits++;reset=r;},notice:()=>notices++});
  const click=()=>target.querySelector('[data-plot-object] path').dispatchEvent(new w.MouseEvent("click",{bubbles:true}));
  click();[...w.document.querySelectorAll("dialog button")].find(button=>button.textContent==="Cancel").click();assert.equal(edits,0);
  click();current=false;[...w.document.querySelectorAll("dialog button")].find(button=>button.textContent==="Apply style").click();
  assert.equal(edits,0);assert.match(w.document.querySelector('[role="alert"]').textContent,/figure changed/);
  w.document.querySelector("dialog").close();click();assert.equal(notices,1);assert.equal(w.document.querySelector("dialog"),null);
  current=true;click();[...w.document.querySelectorAll("dialog button")].find(button=>button.textContent==="Reset object style").click();
  assert.equal(edits,1);assert.equal(reset,true);
 }finally{dom.window.close();}
});
test("SVG previews remove active content and external resources",()=>{
 const {dom,api}=setup();
 try{
  const clean=api.svgDocument('<svg xmlns="http://www.w3.org/2000/svg" onload="bad()"><script>bad()</script><foreignObject/><g onclick="bad()"><use href="https://example.com/a"/><path style="fill:url(https://example.com/a)" d="M0 0"/></g></svg>');
  assert.equal(clean.querySelector("script,foreignObject"),null);
  assert.equal(clean.getAttribute("onload"),null);
  assert.equal(clean.querySelector("g").getAttribute("onclick"),null);
  assert.equal(clean.querySelector("use").getAttribute("href"),null);
  assert.equal(clean.querySelector("path").getAttribute("style"),null);
 }finally{dom.window.close();}
});
test("object patches target the correct grid plot, preserve other styles and survive JSON round trips",()=>{
 const {dom,api}=setup();
 try{
  const original={views:[{plot:"trajectory"},{plot:"scatter",objects:{other:{alpha:.2}}}]};
  const next=api.patchDocument(original,object(),{alpha:.4});
  assert.equal(original.views[1].objects[object().key],undefined);
  assert.equal(next.views[0].objects,undefined);
  assert.equal(next.views[1].objects[object().key].alpha,.4);
  assert.equal(next.views[1].objects.other.alpha,.2);
  const reopened=JSON.parse(JSON.stringify(next));
  assert.equal(reopened.views[1].objects[object().key].alpha,.4);
  const cleared=api.patchDocument(reopened,object(),{},true);
  assert.equal(cleared.views[1].objects[object().key],undefined);
  const first=api.patchDocument(original,{...object(),view_index:0},{visible:false});
  assert.equal(first.views[0].objects[object().key].visible,false);
  const shared=api.patchDocument(original,{...object(),view_index:null},{alpha:.5});
  assert.equal(shared.objects[object().key].alpha,.5);
  assert.throws(()=>api.patchDocument(original,{...object(),view_index:3},{alpha:.4}),/no longer/);
 }finally{dom.window.close();}
});

test("clicking the actual dashboard preview updates the clicked grid plot and supports undo",()=>{
 const dom=new JSDOM(fs.readFileSync(path.join(assets,"index.html"),"utf8"),{runScripts:"outside-only",url:"http://localhost"});
 const w=dom.window,d=w.document;
 w.HTMLDialogElement.prototype.showModal=function(){this.open=true;};
 w.HTMLDialogElement.prototype.close=function(){this.open=false;this.dispatchEvent(new w.Event("close"));};
 w.fetch=async()=>({ok:true,text:async()=>JSON.stringify({inputs:[],sources:[],defaults:{},outer_folds:[],hyperparameters:[],varying_hyperparameters:[]})});
 try{
  for(const file of ["analysis_documents.js","analysis_jobs.js","analysis_grid.js","analysis_series.js","analysis_interaction.js"])w.eval(fs.readFileSync(path.join(assets,file),"utf8"));
  w.eval(fs.readFileSync(path.join(assets,"custom_plots.js"),"utf8").replace("activate: initialize,","activate: initialize, testShow:showResult, testCurrent:currentDocument, testBind:bind,"));
  const app=w.MLWizCustomPlots;
  app.state.registry={routines:["trajectory","scatter"].map(name=>({name,kind:"plot",title:name,params:[],layout:[],help:{}})),style_defaults:{}};
  app.state.document=w.MLWizAnalysisDocuments.hydrate({data:{artifact:"example"},views:[{plot:"trajectory"},{plot:"scatter"}]},app.state.registry);
  app.state.savedId="saved-grid";app.testBind();
  const before=app.testCurrent();
  app.testShow({kind:"plot",format:"svg",image:svg("line"),objects:[object()]},d.getElementById("cp-preview"),{snapshot:before});
  d.querySelector('[data-plot-object] path').dispatchEvent(new w.MouseEvent("click",{bubbles:true}));
  const input=d.querySelector('dialog [aria-label="Opacity"]');input.value=".6";input.dispatchEvent(new w.Event("input"));
  [...d.querySelectorAll("dialog button")].find(button=>button.textContent==="Apply style").click();
  assert.equal(app.state.document.views[1].objects[object().key].alpha,.6);
  assert.equal(app.state.document.views[0].objects,undefined);
  assert.equal(app.state.savedId,"saved-grid");
  assert.equal(app.state.viewIndex,1);
  d.getElementById("cp-undo-object-style").click();
  assert.equal(app.testCurrent().views[1].objects,undefined);
 }finally{dom.window.close();}
});
