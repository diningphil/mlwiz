const {test}=require("node:test");
const assert=require("node:assert/strict"),fs=require("node:fs"),vm=require("node:vm"),path=require("node:path");
class Node {
 constructor(tag,text=""){this.tag=tag;this.textContent=text;this.children=[];this.handlers={};this.attrs={};}
 append(...nodes){this.children.push(...nodes);}
 replaceChildren(...nodes){this.children=nodes;}
 addEventListener(name,fn){this.handlers[name]=fn;}
 setAttribute(name,value){this.attrs[name]=value;}
 checkValidity(){return true;}
 querySelector(tag){return this.children.find(node=>node.tag===tag);}
 click(){if(!this.disabled)this.handlers.click?.();}
 change(value){if(this.type==="checkbox")this.checked=value;else this.value=value;this.handlers.change?.();}
}
function setup(document){
 const registry={routines:[{name:"scatter",params:[]},{name:"trajectory",params:[]},{name:"summary",params:[]}],style_defaults:{palette:"okabe_ito"}};
 const root=new Node("div"),state={registry,viewIndex:0,examplesMode:false,savedId:"saved"};
 Object.defineProperties(state,{figure:{get:()=>state.document.views ? state.document : null},view:{get:()=>state.document.views?.[state.viewIndex] || state.document}});
 const context={window:{},document:{createElement:tag=>new Node(tag)},Option:class extends Node{constructor(text,value){super("option",text);this.value=value;}}};
 vm.createContext(context);
 for(const file of ["analysis_documents.js","analysis_grid.js"])vm.runInContext(fs.readFileSync(path.resolve(__dirname,"../../mlwiz/ui/web_assets",file),"utf8"),context);
 const model=context.window.MLWizAnalysisDocuments;
 state.document=model.hydrate(document,registry);
 const notices=[];let editor,changes=0;
 const currentDocument=()=>model.compact(state.document,registry);
 const openDocument=(doc,options)=>{state.document=model.hydrate(doc,registry);state.viewIndex=options.viewIndex;editor.render();};
 editor=context.window.MLWizAnalysisGrid.create({state,el:()=>root,make:(tag,cls,text)=>{const n=new Node(tag,text);n.className=cls;return n;},model,currentDocument,openDocument,changed:()=>changes++,openPicker:()=>{},notice:value=>notices.push(value)});
 editor.render();
 const all=()=>{const out=[];const visit=node=>{out.push(node);node.children?.forEach(visit);};visit(root);return out;};
 const field=label=>all().find(node=>node.attrs?.["aria-label"]===label);
 const buttons=text=>all().filter(node=>node.tag==="button"&&node.textContent===text);
 return {state,editor,all,field,buttons,currentDocument,notices,get changes(){return changes;}};
}
test("grid cards edit shared layout and independent presentation, with collapse distinct from visibility",()=>{
 const h=setup({views:[{plot:"scatter"},{plot:"trajectory"}]});
 h.field("Shared x label").change("Model size");
 h.field("Plot description 2").change("Learning across epochs");
 h.field("Show plot 1").change(false);
 assert.equal(h.currentDocument().xlabel,"Model size");
 assert.equal(h.currentDocument().views[1].description,"Learning across epochs");
 assert.equal(h.currentDocument().views[0].visible,false);
 assert.equal(h.field("Show plot 2").disabled,true,"last visible plot cannot be hidden");
 h.buttons("Collapse all")[0].click();
 assert.ok(h.all().filter(n=>n.tag==="details").every(n=>!n.open));
 assert.equal(h.currentDocument().views[0].visible,false);
 h.buttons("Expand all")[0].click();
 assert.ok(h.all().filter(n=>n.tag==="details").every(n=>n.open));
});
test("duplicate, reorder and remove preserve ordinary views and always leave a visible plot",()=>{
 const h=setup({views:[{plot:"scatter",name:"A",visible:false},{plot:"trajectory",name:"B"}]});
 h.buttons("Duplicate")[1].click();
 assert.equal(h.state.viewIndex,2);
 assert.equal(h.currentDocument().views[2].plot,"trajectory");
 h.buttons("Move up")[2].click();
 assert.equal(h.state.viewIndex,1);
 h.buttons("Remove")[1].click();
 h.buttons("Remove")[1].click();
 assert.equal(h.currentDocument().views.length,1);
 assert.equal(h.currentDocument().views[0].visible,true);
});
test("standard templates replace just the selected plot and appearance can be reused across types",()=>{
 const h=setup({data:{artifact:"measurements"},views:[{plot:"scatter"},{plot:"trajectory"}]});
 h.editor.replaceSelected({plot:"trajectory",data:{artifact:"example"}},{keepData:true});
 assert.equal(h.state.view.data.artifact,"measurements");
 assert.equal(h.currentDocument().views.length,2);
 h.state.view.style.palette="paultol_muted";
 h.buttons("Use selected appearance for all plots")[0].click();
 assert.ok(h.state.document.views.every(view=>view.style.palette==="paultol_muted"));
 h.editor.replaceSelected({table:"summary"});
 assert.equal(h.currentDocument().views.length,2);
 assert.equal(h.notices.length,1);
});


test("a new panel starts without data and duplication copies selections independently",()=>{
 const h=setup({data:{artifact:"first"},views:[{plot:"trajectory"}]});
 h.buttons("Add plot…")[0].click();
 assert.equal(h.state.view.data.artifact,undefined);
 assert.equal(h.currentDocument().views[0].data.artifact,"first");
 h.buttons("Duplicate")[0].click();
 h.state.view.data.artifact="changed copy";
 assert.equal(h.currentDocument().views[0].data.artifact,"first");
});


test("changing a standard plot template keeps the selected rows and run scope",()=>{
 const h=setup({views:[{plot:"trajectory",data:{artifact:"selection",where:{dataset:"CreditCards"}},options:{scope:"model_selection"}}]});
 h.state.registry.routines.find(item=>item.name==="scatter").params.push({name:"scope",default:"final_runs"});
 h.editor.replaceSelected({plot:"scatter"},{keepData:true});
 assert.equal(h.state.view.plot,"scatter");
 assert.equal(h.state.view.data.where.dataset,"CreditCards");
 assert.equal(h.state.view.options.scope,"model_selection");
});
