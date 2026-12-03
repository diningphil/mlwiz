/* Run with: node --test tests/ui/test_render_all.cjs */
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

class Element {
  constructor(tag = "div") {
    this.tagName = tag;
    this.children = [];
    this.hidden = false;
    this.disabled = false;
    this.value = 0;
    this._text = "";
    this.classList = { add() {}, remove() {}, toggle() {}, contains() { return false; } };
  }
  set textContent(value) { this._text = value; this.children = []; }
  get textContent() { return this._text + this.children.map((c) => c.textContent || "").join(""); }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this._text = ""; this.children = nodes; }
  addEventListener(name, callback) { this.listeners ||= {}; this.listeners[name] = callback; }
  removeAttribute(name) { delete this[name]; }
}

const assets = path.resolve(__dirname, "../../mlwiz/ui/web_assets");
function harness(fetch) {
  const ids = ["cp-saved-search", "cp-saved-results", "cp-render-all", "cp-render-missing", "cp-cancel-render-all", "cp-bulk-status",
    "cp-bulk-progress", "cp-bulk-progress-wrap", "cp-bulk-errors", "cp-saved-list", "cp-saved-count", "cp-status", "cp-preview", "cp-warnings", "cp-notice", "cp-context-info"];
  const html = fs.readFileSync(path.join(assets, "index.html"), "utf8");
  for (const id of ids) assert.ok(html.includes('id="' + id + '"'), "Missing control " + id);
  const elements = Object.fromEntries(ids.map((id) => [id, new Element()]));
  elements["cp-saved-search"].value = "";
  const context = {
    window: {}, fetch, Date, JSON, Set, Map, URLSearchParams, setTimeout: (fn) => setImmediate(fn),
    document: { getElementById: (id) => elements[id], createElement: (tag) => new Element(tag) },
  };
  vm.createContext(context);
  vm.runInContext(fs.readFileSync(path.join(assets, "analysis_documents.js"), "utf8"), context);
  vm.runInContext(fs.readFileSync(path.join(assets, "analysis_jobs.js"), "utf8"), context);
  vm.runInContext(fs.readFileSync(path.join(assets, "analysis_grid.js"), "utf8"), context);
  vm.runInContext(fs.readFileSync(path.join(assets, "analysis_series.js"), "utf8"), context);
  const source = fs.readFileSync(path.join(assets, "custom_plots.js"), "utf8");
  vm.runInContext(source.replace("activate: initialize,",
    "activate: initialize, renderAllSaved, cancelRenderAll, reconnectBulkRender, renderPreview, currentDocument, refreshContext, renderSaved,"), context);
  return { app: context.window.MLWizCustomPlots, elements };
}
const response = (body, ok = true) => ({ ok, status: ok ? 200 : 400, text: async () => JSON.stringify(body) });
const records = (count) => Array.from({ length: count }, (_, i) => ({
  id: "plot-" + i, updated: 1,
  document: { plot: "trajectory", name: "Plot " + i, data: {experiments: []} },
  preview: null,
}));
const plot = { kind: "plot", rows: 4, format: "png", image: "data:image/png;base64,abc", warnings: [] };
const deferred = () => { let resolve; const promise = new Promise((r) => { resolve = r; }); return { promise, resolve }; };

const job = (status = "running") => ({
 id:"server-job",status,total:3,completed:0,succeeded:0,current:"Plot 0",errors:[],
});
test("Render all delegates execution to one server job and polls progress", async () => {
 const done={...job("finished"),completed:3,succeeded:2,errors:[{name:"Plot 1",message:"Bad configuration"}]};
 const calls=[];
 const {app,elements:e}=harness(async(url,options)=>{
  calls.push(url);
  if(url.endsWith("/start"))return response({job:job()});
  if(url.includes("/jobs?id="))return response({job:done});
  return response({items:records(3)});
 });
 await app.renderAllSaved();
 assert.equal(calls.filter(u=>u.endsWith("/start")).length,1);
 assert.ok(!calls.includes("/api/analysis/render"),"browser must not own the render queue");
 assert.equal(e["cp-bulk-progress"].value,3);
 assert.match(e["cp-bulk-status"].textContent,/2 rendered · 1 failed/);
 assert.match(e["cp-bulk-errors"].textContent,/Bad configuration/);
});
test("a new page reconnects to an existing job without restarting renders", async()=>{
 const calls=[];
 const {app,elements:e}=harness(async(url)=>{
  calls.push(url);
  if(url.includes("mode=bulk"))return response({job:job()});
  if(url.includes("id="))return response({job:{...job("finished"),completed:3,succeeded:3}});
  return response({items:records(3)});
 });
 await app.reconnectBulkRender();
 assert.ok(!calls.some(u=>u.endsWith("/start")));
 assert.equal(e["cp-bulk-progress"].value,3);
 assert.match(e["cp-bulk-status"].textContent,/Finished: 3 of 3/);
});
test("cancellation targets the server job; navigating does not create another queue",async()=>{
 const entered=deferred(),finish=deferred();
 let starts=0,cancels=0;
 const {app,elements:e}=harness(async(url)=>{
  if(url.endsWith("/start")){starts++;return response({job:job()});}
  if(url.endsWith("/cancel")){cancels++;return response({job:job("cancelling")});}
  if(url.includes("id=")){entered.resolve();await finish.promise;return response({job:{...job("cancelled"),completed:1,succeeded:1}});}
  return response({items:records(3)});
 });
 const active=app.renderAllSaved();await entered.promise;
 await app.renderAllSaved();await app.reconnectBulkRender();
 await app.cancelRenderAll();
 assert.equal(e["cp-cancel-render-all"].disabled,true);
 finish.resolve();await active;
 assert.equal(starts,1);assert.equal(cancels,1);
 assert.match(e["cp-bulk-status"].textContent,/Cancelled: 1 of 3/);
});
test("a disconnected progress request restores controls so the job can reconnect",async()=>{
 const {app,elements:e}=harness(async(url)=>{
  if(url.endsWith("/start"))return response({job:job()});
  throw new Error("Offline");
 });
 app.state.saved=records(1);
 await app.renderAllSaved();
 assert.equal(app.state.bulkRender,null);
 assert.equal(e["cp-render-all"].disabled,false);
 assert.match(e["cp-bulk-status"].textContent,/disconnected/);
});
test("late results cannot overwrite another plot; returning and a fresh page restore the matching render",async()=>{
 const first=deferred(),entered=deferred();
 let aCalls=0;
 const requests=[];
 const fetch=async(url,options)=>{
  const body=JSON.parse(options.body);requests.push(body);
  if(body.document.name==="A"&&++aCalls===1){entered.resolve();await first.promise;}
  return response({job:{...job("finished"),result:{...plot,image:"data:image/png;base64,"+body.document.name}}});
 };
 const setup=(h,name)=>{
  h.app.state.registry={routines:[{name:"trajectory",kind:"plot",params:[]}],style_defaults:{}};
  h.app.state.document={plot:"trajectory",name,data:{experiments:[{path:"fixed_mlp",label:""}]},options:{},style:{}};
 };
 const h=harness(fetch);setup(h,"A");
 const a=h.app.renderPreview();await entered.promise;
 setup(h,"B");await h.app.renderPreview();
 first.resolve();await a;
 assert.equal(h.elements["cp-preview"].children[0].src,"data:image/png;base64,B");
 setup(h,"A");await h.app.renderPreview();
 assert.equal(h.elements["cp-preview"].children[0].src,"data:image/png;base64,A");
 const reloaded=harness(fetch);setup(reloaded,"A");await reloaded.app.renderPreview();
 assert.equal(reloaded.elements["cp-preview"].children[0].src,"data:image/png;base64,A");
 assert.equal(requests.at(-1).reuse,true);
 await reloaded.app.renderPreview(true);
 assert.equal(requests.at(-1).reuse,false,"manual Render starts a new render job");
 assert.equal(requests.at(-1).refresh,false,"manual Render reuses stored data");
 await reloaded.app.renderPreview(true,true);
 assert.equal(requests.at(-1).refresh,true,"Refresh data recomputes the stored data");
});
test("the status says whether data was stored or fetched again",async()=>{
 const stored=Date.UTC(2026,11,3,15,0)/1000;
 for(const [info,pattern] of [[{stored,computed:false},/stored data from/],[{stored,computed:false,outdated:true},/results changed since; Refresh data/],[{stored,computed:true},/fetched from the experiments/]]){
  const h=harness(async()=>response({job:{...job("finished"),result:{...plot,data_info:info}}}));
  h.app.state.registry={routines:[{name:"trajectory",kind:"plot",params:[]}],style_defaults:{}};
  h.app.state.document={plot:"trajectory",name:"A",data:{experiments:[{path:"fixed_mlp",label:""}]},options:{},style:{}};
  await h.app.renderPreview(true);
  assert.match(h.elements["cp-status"].textContent,pattern);
 }
});
test("returning from another dashboard tab reconnects the Saved panel",async()=>{
 let reconnects=0;
 const {app,elements:e}=harness(async(url)=>{
  if(url.includes("mode=bulk")){
   reconnects++;
   return response({job:{...job("finished"),completed:3,succeeded:3}});
  }
  return response({items:records(3)});
 });
 app.state.initialized=true;app.state.section="saved";
 await app.activate();
 assert.equal(reconnects,1);
 assert.match(e["cp-bulk-status"].textContent,/Finished: 3 of 3/);
});
test("Render missing previews requests only missing plots and shares progress/cancellation controls",async()=>{
 let request;
 const {app,elements:e}=harness(async(url,options)=>{
  if(url.endsWith("/start")){
   request=JSON.parse(options.body);
   return response({job:{...job("finished"),total:1,completed:1,succeeded:1}});
  }
  return response({items:[]});
 });
 await app.renderAllSaved(true);
 assert.equal(request.mode,"bulk");
 assert.equal(request.missing_only,true);
 assert.match(e["cp-bulk-status"].textContent,/Finished: 1 of 1/);
 assert.equal(e["cp-render-missing"].disabled,true);
});

test("Stored artifact references survive serialization and render without experiments", async () => {
 let submitted;
 const {app} = harness(async (url, options) => {
   if (url.endsWith("/start")) {
     submitted = JSON.parse(options.body);
     return response({job:{...job("finished"),result:plot}});
   }
   return response({});
 });
 app.state.registry={routines:[{name:"scatter",kind:"plot",params:[]}]};
 app.state.document={plot:"scatter",options:{},style:{},data:{experiments:[],artifact:"pruning",coordinate:"fraction",where:{method:["soft"]}}};
 const serialized = app.currentDocument();
 assert.equal(serialized.data.artifact,"pruning");
 assert.deepEqual(serialized.data.where.method,["soft"]);
 await app.renderPreview();
 assert.equal(submitted.document.data.coordinate,"fraction");
 assert.equal(submitted.document.data.experiments.length,0);
});
test("Stored input context loads without source experiment paths", async () => {
 let requested;
 const {app} = harness(async (url, options) => {
   requested={url,body:JSON.parse(options.body)};
   return response({sources:[],quantities:["accuracy"]});
 });
 app.state.document={plot:"scatter",options:{},data:{experiments:[],artifact:"pruning"}};
 await app.refreshContext();
 assert.equal(requested.url,"/api/analysis/input-context");
 assert.equal(requested.body.data.artifact,"pruning");
 assert.equal(app.state.context.quantities[0],"accuracy");
});

test("editing a panel preserves an explicit override of shared figure style", () => {
 const {app} = harness(async()=>response({}));
 app.state.registry={routines:[{name:"trajectory",kind:"plot",params:[]}],style_defaults:{palette:"okabe_ito"}};
 app.state.document={name:"Comparison",style:{palette:"paultol_muted"},views:[{plot:"trajectory"},{plot:"scatter"}]};
 app.state.viewIndex=0;
 app.state.document.views[0]={plot:"trajectory",name:"Panel A",description:"Description",data:{experiments:[]},options:{},style:{palette:"okabe_ito"}};
 const saved=app.currentDocument();
 assert.equal(saved.views[0].style.palette,"okabe_ito");
 assert.equal(saved.style.palette,"paultol_muted");
 assert.equal(saved.views[1].plot,"scatter");
 assert.equal(saved.views[0].description,"Description");
});


test("saved items group plots and figures before tables, with search across names and nested views", () => {
 const {app,elements:e}=harness(async()=>response({}));
 app.state.saved=[
  {id:"table",updated:1,document:{table:"summary",name:"Results",description:"Frozen validation means"}},
  {id:"figure",updated:1,document:{name:"Paper Figure 32",views:[{plot:"pareto_frontier",name:"Covertype",data:{artifact:"soap.paper.selection"}}]}},
  {id:"plot",updated:1,document:{plot:"trajectory",name:"Learning curve"}},
 ];
 app.renderSaved();
 const groups=e["cp-saved-list"].children;
 assert.equal(groups[0].children[0].textContent,"Plots (2)");
 assert.equal(groups[1].children[0].textContent,"Tables (1)");
 assert.equal(groups[0].children[1].children.length,2);
 e["cp-saved-search"].value="COVERTYPE pareto";
 app.renderSaved();
 assert.equal(e["cp-saved-list"].children[0].children[1].children.length,1);
 assert.match(e["cp-saved-results"].textContent,/1 of 3/);
 e["cp-saved-search"].value="frozen means";
 app.renderSaved();
 assert.equal(e["cp-saved-list"].children[1].open,true);
 assert.match(e["cp-saved-list"].children[1].children[0].textContent,/Tables \(1 of 1\)/);
 e["cp-saved-search"].value="no such item";
 app.renderSaved();
 assert.match(e["cp-saved-results"].textContent,/0 of 3/);
 assert.equal(app.state.saved.length,3,"search must not change the saved queue");
});

test("saved group collapse survives refresh and searching temporarily reveals matches", () => {
 const {app,elements:e}=harness(async()=>response({}));
 app.state.saved=records(2);
 app.renderSaved();
 const old=e["cp-saved-list"].children[0];
 old.open=false;old.listeners.toggle();
 app.renderSaved();
 assert.equal(e["cp-saved-list"].children[0].open,false);
 old.open=true;old.listeners.toggle();
 assert.equal(app.state.savedGroups.plot,false,"detached toggle events must not change state");
 e["cp-saved-search"].value="Plot 1";
 app.renderSaved();
 assert.equal(e["cp-saved-list"].children[0].open,true);
 e["cp-saved-search"].value="";
 app.renderSaved();
 assert.equal(e["cp-saved-list"].children[0].open,false);
});


test("missing-preview controls include saved tables",()=>{
 const h=harness(async()=>response({items:[]}));
 h.app.state.saved=[{id:"table",updated:1,document:{table:"summary",name:"Table",data:{experiments:[]}},preview:null}];
 h.app.renderSaved();
 assert.equal(h.elements["cp-render-missing"].disabled,false);
});
