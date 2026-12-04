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
const object=(kind="line")=>({key:"axes/0/"+kind+"/Series/0",element_id:"mlwiz-object",panel:1,kind,label:"Series",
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
   [...dialog.querySelectorAll("button")].find(button=>button.textContent==="Apply").click();
   assert.equal(edit[0].panel,1);assert.equal(edit[1].alpha,.4);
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
  click();current=false;[...w.document.querySelectorAll("dialog button")].find(button=>button.textContent==="Apply").click();
  assert.equal(edits,0);assert.match(w.document.querySelector('[role="alert"]').textContent,/figure changed/);
  w.document.querySelector("dialog").close();click();assert.equal(notices,1);assert.equal(w.document.querySelector("dialog"),null);
  current=true;click();[...w.document.querySelectorAll("dialog button")].find(button=>button.textContent==="Reset").click();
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
test("object patches target the correct plot, preserve other styles and survive JSON round trips",()=>{
 const {dom,api}=setup();
 try{
  const original={panels:[{plot:"curves"},{plot:"scatter",objects:{other:{alpha:.2}}}]};
  const next=api.patchDocument(original,object(),{alpha:.4});
  assert.equal(original.panels[1].objects[object().key],undefined);
  assert.equal(next.panels[0].objects,undefined);
  assert.equal(next.panels[1].objects[object().key].alpha,.4);
  assert.equal(next.panels[1].objects.other.alpha,.2);
  const cleared=api.patchDocument(JSON.parse(JSON.stringify(next)),object(),{},true);
  assert.equal(cleared.panels[1].objects[object().key],undefined);
  const shared=api.patchDocument(original,{...object(),panel:null},{alpha:.5});
  assert.equal(shared.objects[object().key].alpha,.5);
  assert.throws(()=>api.patchDocument(original,{...object(),panel:3},{alpha:.4}),/no longer/);
 }finally{dom.window.close();}
});
test("series edits are keyed by legend name, follow renamed series and drop no-op values",()=>{
 const {dom,api}=setup();
 try{
  const line={...object(),series:"Model",properties:[{name:"color",label:"Colour",type:"color",value:"#0072b2"},{name:"linewidth",label:"Line width",type:"number",value:1}]};
  const target=api.seriesObject(line,{});
  assert.equal(target.key,"Model");
  assert.deepEqual(target.properties.map(p=>p.name),["label","color","line_width"]);
  const document={panels:[{plot:"curves"},{plot:"curves",options:{series_styles:{Other:{color:"#000"}}}}]};
  let next=api.patchSeries(document,target,{color:"#ff0000",label:"Model"});
  assert.deepEqual(JSON.parse(JSON.stringify(next.panels[1].options.series_styles)),{Other:{color:"#000"},Model:{color:"#ff0000"}});
  next=api.patchSeries(next,{...target,key:"Model"},{label:"Renamed"});
  const renamed=api.seriesObject({...line,series:"Renamed"},next.panels[1].options.series_styles);
  assert.equal(renamed.key,"Model","a renamed series still edits its original entry");
  next=api.patchSeries(next,renamed,{},true);
  assert.deepEqual(JSON.parse(JSON.stringify(next.panels[1].options.series_styles)),{Other:{color:"#000"}});
  assert.equal(document.panels[1].options.series_styles.Model,undefined);
 }finally{dom.window.close();}
});
