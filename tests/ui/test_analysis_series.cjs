const {test}=require("node:test");
const assert=require("node:assert/strict"),fs=require("node:fs"),vm=require("node:vm"),path=require("node:path");
class Element {
 constructor(tag,text=""){this.tag=tag;this.textContent=text;this.children=[];this.handlers={};this.attrs={};}
 append(...nodes){this.children.push(...nodes);}
 replaceChildren(...nodes){this.children=nodes;}
 addEventListener(name,fn){this.handlers[name]=fn;}
 setAttribute(name,value){this.attrs[name]=value;}
 checkValidity(){return true;}
 change(value){if(this.type==="checkbox")this.checked=value;else this.value=value;this.handlers.change?.();}
 click(){this.handlers.click?.();}
}
function setup(value,labels){
 const context={window:{},document:{createElement:tag=>new Element(tag)},Option:class extends Element {constructor(text,value){super("option",text);this.value=value;}}};
 vm.createContext(context);
 vm.runInContext(fs.readFileSync(path.resolve(__dirname,"../../mlwiz/ui/web_assets/analysis_series.js"),"utf8"),context);
 let result;
 const root=context.window.MLWizAnalysisSeries.control({value,labels,onChange:value=>result=value,make:(tag,cls,text)=>new Element(tag,text)});
 const all=()=>{const out=[];const visit=node=>{out.push(node);node.children.forEach(visit);};visit(root);return out;};
 return {field:name=>all().find(node=>node.attrs["aria-label"]===name),all,get result(){return result;}};
}
test("per-series controls edit visibility, marks, colours and labels without changing other series",()=>{
 const h=setup({Other:{color:"#E69F00"}},["Soft pruning","Other"]);
 h.field("Show series Soft pruning").change(false);
 h.field("Marks for Soft pruning").change("points");
 h.field("Colour for Soft pruning").change("#0072B2");
 h.field("Legend label for Soft pruning").change("Edited label");
 h.field("Marker size for Soft pruning").change("5");
 assert.equal(h.result["Soft pruning"].visible,false);
 assert.equal(h.result["Soft pruning"].mark,"points");
 assert.equal(h.result["Soft pruning"].label,"Edited label");
 assert.equal(h.result["Soft pruning"].marker_size,5);
 assert.equal(h.result.Other.color,"#E69F00");
});
test("automatic settings remove overrides and arbitrary existing legend labels can be customized",()=>{
 const h=setup({Model:{mark:"bar"}},["Model"]);
 h.field("Marks for Model").change("");
 assert.equal(h.result.Model,undefined);
 h.field("Series legend label").value="Group A";
 h.all().find(node=>node.tag==="button").click();
 h.field("Opacity for Group A").change(".4");
 assert.equal(h.result["Group A"].opacity,.4);
 h.field("Show series Group A").change(false);
 assert.equal(h.result["Group A"].visible,false);
});
