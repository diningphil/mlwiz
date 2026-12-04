const {test}=require("node:test");
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path");
const {JSDOM}=require("jsdom");
const assets=path.resolve(__dirname,"../../mlwiz/ui/web_assets");
const clone=value=>JSON.parse(JSON.stringify(value));
function setup(){
 const dom=new JSDOM(fs.readFileSync(path.join(assets,"index.html"),"utf8"),{runScripts:"outside-only",url:"http://localhost"});
 const w=dom.window,d=w.document;w.eval(fs.readFileSync(path.join(assets,"analysis_tables.js"),"utf8"));
 const state={view:{table:"records",data:{artifact:"benchmark"},presentation:{}}},changes=[];
 const make=(tag,cls="",text="")=>{const node=d.createElement(tag);node.className=cls;node.textContent=text;return node;};
 const app=w.MLWizAnalysisTables.create({state,el:id=>d.getElementById(id),make,currentDocument:()=>clone(state.view),changed:stage=>changes.push(stage)});
 const columns=[{name:"Dataset",values:["Moon","Spiral"],numeric:false},{name:"Model",values:["A","B"],numeric:false},{name:"Accuracy",values:["9.0 ± 0.3","12.0 ± 0.2"],numeric:true}];
 app.receive({columns,configured_columns:columns,display_rows:4},state.view);
 const field=label=>d.querySelector('[aria-label="'+label+'"]');
 const change=(label,value)=>{const control=field(label);assert.ok(control,label);if(control.type==="checkbox")control.checked=value;else control.value=value;control.dispatchEvent(new w.Event("change"));};
 return {dom,w,d,state,changes,app,field,change,button:text=>Array.from(d.querySelectorAll("button")).find(node=>node.textContent===text)};
}
test("the shared table controls select, label and format columns without editing source data",()=>{
 const h=setup();
 try{
  const data=clone(h.state.view.data);
  h.change("Label: Accuracy","Validation (%)");
  h.change("Decimals: Accuracy","1");
  h.change("Highlight: Accuracy","max");
  h.change("Alignment: Accuracy","right");
  h.change("Keep rows: Dataset",JSON.stringify("Moon"));
  h.change("Show column: Model",false);
  assert.deepEqual(clone(h.state.view.presentation.columns),["Dataset","Accuracy"]);
  assert.equal(h.state.view.presentation.labels.Accuracy,"Validation (%)");
  assert.equal(h.state.view.presentation.formats.Accuracy.decimals,1);
  assert.equal(h.state.view.presentation.formats.Accuracy.highlight,"max");
  assert.equal(h.state.view.presentation.where.Dataset,"Moon");
  assert.deepEqual(clone(h.state.view.data),data);
  assert.ok(h.changes.every(stage=>stage==="draw"));
 }finally{h.dom.window.close();}
});
test("sorting, row groups and explicit pivots are authored without JSON",()=>{
 const h=setup();
 try{
  h.button("Add sort").click();
  h.change("Sort column 1","Accuracy");h.change("Sort direction 1","descending");
  assert.deepEqual(clone(h.state.view.presentation.sort),[{column:"Accuracy",direction:"descending"}]);
  h.change("Group rows by","Dataset");
  h.change("Pivot rows","Dataset");h.change("Pivot columns","Model");
  assert.equal(h.state.view.presentation.pivot,undefined,"incomplete pivot does not trigger an invalid render");
  h.change("Pivot values","Accuracy");
  assert.deepEqual(clone(h.state.view.presentation.pivot),{rows:"Dataset",columns:"Model",value:"Accuracy"});
  assert.deepEqual(clone(h.state.view.presentation.sort),[]);
  h.button("Clear pivot").click();assert.equal(h.state.view.presentation.pivot,undefined);
 }finally{h.dom.window.close();}
});
test("column details stay open after edits and stale metadata cannot replace another table",async()=>{
 const h=setup();
 try{
  let card=Array.from(h.d.querySelectorAll(".cp-table-column")).find(node=>node.textContent.includes("Accuracy"));
  const toggled=new Promise(r=>card.addEventListener("toggle",r,{once:true}));card.open=true;await toggled;
  h.change("Decimals: Accuracy","3");
  card=Array.from(h.d.querySelectorAll(".cp-table-column")).find(node=>node.textContent.includes("Accuracy"));
  assert.equal(card.open,true);
  const old=clone(h.state.view);h.state.view.data={artifact:"other"};h.app.render();
  h.app.receive({columns:[{name:"Wrong",values:[]}],display_rows:1},old);
  assert.equal(h.field("Label: Wrong"),null);
  assert.match(h.d.getElementById("cp-table-config").textContent,/Render the table/);
 }finally{h.dom.window.close();}
});
