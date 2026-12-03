const {test}=require("node:test");
const assert=require("node:assert/strict"),fs=require("node:fs"),vm=require("node:vm"),path=require("node:path");
const context={window:{}};
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.resolve(__dirname,"../../mlwiz/ui/web_assets/analysis_documents.js"),"utf8"),context);
const model=context.window.MLWizAnalysisDocuments;
const registry={routines:[{name:"trajectory",params:[{name:"smoothing",default:1}]},{name:"scatter",params:[]}],
 style_defaults:{palette:"okabe_ito"}};
test("style defaults compact away while each panel retains its own data",()=>{
 const original={data:{experiments:["run"]},style:{palette:"paultol_muted"},views:[
  {plot:"trajectory"},{plot:"scatter",style:{palette:"okabe_ito"}}]};
 const editable=model.hydrate(original,registry);
 assert.equal(editable.views[0].style.palette,"paultol_muted");
 assert.equal(editable.views[1].style.palette,"okabe_ito");
 editable.views.push(model.copy(editable.views[1]));
 const saved=model.compact(editable,registry);
 assert.equal(saved.data,undefined);
 assert.equal(saved.views[0].data.experiments[0].path,"run");
 editable.views[0].data.experiments[0].path="different";
 assert.equal(editable.views[1].data.experiments[0].path,"run");
 assert.equal(saved.views[1].style.palette,"okabe_ito");
 assert.equal(saved.views[2].style.palette,"okabe_ito");
 assert.equal(original.views.length,2);
 const reopened=model.hydrate(saved,registry);
 assert.equal(reopened.views[2].style.palette,"okabe_ito");
});
test("a panel data override replaces inherited stored measurements completely",()=>{
 const document={data:{artifact:"sweep",where:{method:"soft"}},views:[
  {plot:"trajectory"},{plot:"scatter",data:{experiments:["other"]}}]};
 const editable=model.hydrate(document,registry);
 assert.equal(editable.views[1].data.artifact,undefined);
 assert.equal(editable.views[1].data.where,undefined);
 assert.equal(editable.views[0].data.artifact,"sweep");
});
test("an explicit option equal to its default has the same compact document",()=>{
 const view=model.hydrate({plot:"trajectory",options:{smoothing:1}},registry);
 assert.equal(model.compact(view,registry).options,undefined);
});



test("comparison row sources are explicit independent selections",()=>{
 const registry={routines:[{name:"comparison",kind:"table",params:[{name:"rows",default:[]},{name:"columns",default:[]}]}],style_defaults:{}};
 const source={table:"comparison",data:{experiments:["fixed_mlp"]},options:{rows:[{id:"a"},{id:"b"}],columns:[]}};
 const model=(()=>{const vm=require("node:vm");const context={window:{}};vm.createContext(context);vm.runInContext(fs.readFileSync(path.resolve(__dirname,"../../mlwiz/ui/web_assets/analysis_documents.js"),"utf8"),context);return context.window.MLWizAnalysisDocuments;})();
 const doc=model.hydrate(source,registry);
 assert.equal(doc.data.experiments.length,0);
 doc.options.rows[0].data.experiments.push({path:"adaptive_mlp",label:"Other"});
 assert.equal(doc.options.rows[1].data.experiments.length,1);
 assert.equal(model.compact(doc,registry).options.rows[1].data.experiments[0].path,"fixed_mlp");
});
