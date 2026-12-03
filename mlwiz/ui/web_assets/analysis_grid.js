/* Grid authoring uses ordinary views: selecting a card opens the normal plot editor. */
(() => {
  function create({state, el, make, model, currentDocument, openDocument, changed, openPicker, switchRoutine, notice}) {
    const expanded = new Set([0]);
    let dataSummaries=[],lastView=null;
    const reopen = (value,index) => openDocument(value,{examples:state.examplesMode,savedId:state.savedId,viewIndex:index});
    const save = () => { changed("draw"); };
    function button(text, action, disabled=false) {
      const control=make("button","cp-small",text);control.type="button";control.disabled=disabled;
      control.addEventListener("click",action);return control;
    }
    function field(label, value, update, choices=null, type="text") {
      const wrapper=make("label","cp-grid-field");
      wrapper.append(make("span","",label));
      const control=document.createElement(choices ? "select" : "input");
      if (choices) for (const [value,text] of choices) control.append(new Option(text,value));
      else control.type=type;
      control.setAttribute("aria-label",label);control.value=value ?? "";
      if(type==="number"){control.min="1";control.step="1";}
      control.addEventListener("change",()=>{if(control.checkValidity())update(control.value);});
      wrapper.append(control);return wrapper;
    }
    function check(label, checked, update, disabled=false) {
      const wrapper=make("label","cp-check");const control=document.createElement("input");
      control.type="checkbox";control.checked=checked;control.disabled=disabled;control.setAttribute("aria-label",label);
      control.addEventListener("change",()=>update(control.checked));
      wrapper.append(control,make("span","",label));return wrapper;
    }
    function select(index) { expanded.clear();expanded.add(index); reopen(currentDocument(),index); }
    function editData(index) {
      select(index);
      const target=el("cp-panel-data");
      target?.scrollIntoView?.({block:"start",behavior:"smooth"});
      target?.focus?.();
    }
    function replaceSelected(document, {keepData=false}={}) {
      if(model.kind(document)==="table"){notice("Grid panels need plots. Open tables from Saved.");return;}
      const data=model.copy(state.view.data);
      const incoming=model.hydrate(document,state.registry);
      const views=incoming.views || [incoming];
      if(keepData) for(const view of views) {
        view.data=model.copy(data);
        const definition=state.registry.routines.find(item=>item.name===model.name(view));
        for(const name of ["scope","outer_folds","configs","where","winner_only"]) {
          if(definition?.params.some(field=>field.name===name) && state.view.options[name]!==undefined)
            view.options[name]=model.copy(state.view.options[name]);
        }
      }
      const grid=currentDocument();
      grid.views.splice(state.viewIndex,1,...views.map(view=>model.compact(view,state.registry)));
      reopen(grid,state.viewIndex);
    }
    function dataSummary(view) {
      const entry=(state.inputCatalog || []).find(item=>item.data.artifact===view.data?.artifact && item.data.evaluation===view.data?.evaluation);
      const dataset=entry?.provenance?.title || entry?.provenance?.label || view.data?.artifact || view.data?.evaluation ||
        (view.data?.experiments || []).map(source=>source.label || source.path || source).join(", ") || "Not selected";
      const quantities=view.options?.quantities?.join(", ") || view.options?.y_quantity || view.options?.quantity || "Choose in Edit data";
      const filters={...(view.options?.where || {}),...(view.data?.where || {})};
      const rows=Object.entries(filters).map(([name,value])=>name+"="+(Array.isArray(value) ? value.join(", ") : value)).join(" · ");
      return "Data: "+dataset+(rows ? " · "+rows : "")+" · Quantities: "+quantities;
    }
    function updateDataSummary() {
      dataSummaries.forEach((node,index)=>{if(state.figure?.views[index])node.textContent=dataSummary(state.figure.views[index]);});
    }
    function render() {
      const target=el("cp-figure-controls");if(!target)return;
      const editor=el("cp-plot-editor"),home=el("cp-plot-editor-home");
      // Preserve the live editor while rebuilding layout cards.
      if(editor && home && editor!==home)home.append(editor);
      const panels=el("cp-panel-controls") || target;
      target.replaceChildren();
      if(panels!==target)panels.replaceChildren();
      panels.hidden=!state.figure;
      if(state.view!==lastView) {expanded.add(state.viewIndex);lastView=state.view;}
      if(home && home!==target)home.hidden=!!state.figure;
      dataSummaries=[];
      if(!state.figure) {
        target.append(make("p","cp-help","Combine this plot with other plots. Each stays editable with its own data, axes and appearance."));
        target.append(button("Create grid",()=>{
          const view=currentDocument();
          if(model.kind(view)!=="plot"){notice("A grid contains plots; keep this table as a separate saved item.");return;}
          reopen({name:view.name || "New figure",columns:2,views:[view]},0);
        },model.kind(state.view)!=="plot"));
        return;
      }
      const grid=state.figure;
      const layout=make("div","cp-grid-layout");
      layout.append(field("Figure name",grid.name,value=>{grid.name=value;save();}),
        field("Columns",grid.columns || 2,value=>{grid.columns=Number(value);save();render();},null,"number"),
        field("Shared x label",grid.xlabel,value=>{grid.xlabel=value;save();render();}),
        field("Shared y label",grid.ylabel,value=>{grid.ylabel=value;save();render();}),
        field("Legends",grid.legend || "each",value=>{grid.legend=value;save();render();},
          [["each","Per plot"],["shared","One shared legend"],["none","No legends"]]));
      const size=grid.size || ["",""];
      for(const [index,label] of [[0,"Width (inches)"],[1,"Height (inches)"]]) {
        const input=field(label,size[index],value=>{
          if(!value){delete grid.size;save();render();return;}
          grid.size ||= [7,Math.max(3,3*Math.ceil(grid.views.length/(grid.columns || 2)))];
          grid.size[index]=Number(value);save();
        },null,"number");
        const number=input.querySelector("input");number.min=".1";number.max="100";number.step=".1";
        layout.append(input);
      }
      layout.append(check("Share x limits and scale",!!grid.sharex,value=>{grid.sharex=value;save();}),
        check("Share y limits and scale",!!grid.sharey,value=>{grid.sharey=value;save();}),
        check("Only outer tick labels",!!grid.outer_labels,value=>{grid.outer_labels=value;save();render();}));
      target.append(layout);
      panels.append(make("p","cp-help","Open a plot card to edit its data, plot type, axes and appearance. Collapsing it hides its controls; Show plot controls whether it is rendered."));
      const jump=field("Panel to edit",state.viewIndex,value=>select(Number(value)),
        grid.views.map((view,index)=>[String(index),String(index+1)+": "+(view.name || model.name(view))]));
      panels.append(jump);
      const cards=make("div","cp-grid-cards");
      grid.views.forEach((view,index)=>{
        const card=make("details","cp-grid-card"+(index===state.viewIndex ? " active" : ""));
        card.open=expanded.has(index);
        let wasOpen=card.open;
        card.addEventListener("toggle",event=>{
          if(event.target!==card || card.open===wasOpen)return;
          wasOpen=card.open;
          if(card.open) {
            expanded.add(index);
            if(index!==state.viewIndex)select(index);
          } else expanded.delete(index);
        });
        const summary=make("summary");
        summary.append(make("strong","",String(index+1)+". "+(view.name || model.name(view))),
          make("small","","Row "+(Math.floor(index/(grid.columns || 2))+1)+", column "+(index%(grid.columns || 2)+1)+(view.visible===false ? " · hidden" : "")));
        card.append(summary);
        const tools=make("div","cp-grid-actions");
        tools.append(button("Edit plot",()=>select(index)),
          button("Edit data",()=>editData(index)),
          button("Duplicate",()=>{const doc=currentDocument();doc.views.splice(index+1,0,model.copy(doc.views[index]));expanded.add(index+1);reopen(doc,index+1);}),
          button("Move up",()=>{const doc=currentDocument();[doc.views[index-1],doc.views[index]]=[doc.views[index],doc.views[index-1]];reopen(doc,index-1);},index===0),
          button("Move down",()=>{const doc=currentDocument();[doc.views[index+1],doc.views[index]]=[doc.views[index],doc.views[index+1]];reopen(doc,index+1);},index===grid.views.length-1),
          button("Remove",()=>{const doc=currentDocument();doc.views.splice(index,1);if(!doc.views.some(view=>view.visible!==false))doc.views[0].visible=true;const selected=state.viewIndex>index ? state.viewIndex-1 : state.viewIndex;reopen(doc,Math.min(selected,doc.views.length-1));},grid.views.length===1));
        const dataLabel=make("p","cp-grid-data-summary",dataSummary(view));
        dataSummaries.push(dataLabel);card.append(dataLabel);
        card.append(tools);
        card.append(field("Plot type "+(index+1),model.name(view),value=>{
          select(index);switchRoutine(value);
        },state.registry.routines.filter(item=>item.kind!=="table" && item.kind!=="evaluator")
          .map(item=>[item.name,item.title || item.name])));

        card.append(field("Plot name "+(index+1),view.name,value=>{view.name=value;save();render();}),
          field("Plot description "+(index+1),view.description,value=>{view.description=value;save();}));

        const lastVisible=grid.views.filter(item=>item.visible!==false).length===1 && view.visible!==false;
        card.append(check("Show plot "+(index+1),view.visible!==false,value=>{view.visible=value;save();render();},lastVisible));
        const presentation=make("div","cp-grid-presentation");
        for(const [key,label] of [["xlabel","X axis label"],["ylabel","Y axis label"],["xticklabels","X tick labels"],["yticklabels","Y tick labels"],["title","Title"],["legend",grid.legend==="shared" ? "Include in shared legend" : "Legend"]]) {
          const inherited=key==="xlabel" ? !grid.xlabel : key==="ylabel" ? !grid.ylabel : true;
          presentation.append(check(label,view.show?.[key] ?? inherited,value=>{view.show ||= {};view.show[key]=value;save();}));
        }
        card.append(presentation);
        if(index===state.viewIndex && editor && editor!==target) {
          const host=make("div","cp-panel-editor");
          host.setAttribute("aria-label","Controls for plot "+(index+1));
          host.append(editor);card.append(host);
        }
        cards.append(card);
      });
      panels.append(cards);
      const actions=make("div","cp-grid-actions");
      actions.append(button("Add plot…",()=>{
        const doc=currentDocument();doc.views.push({plot:"trajectory",data:{experiments:[]},style:model.copy(state.view.style)});
        expanded.add(doc.views.length-1);reopen(doc,doc.views.length-1);openPicker();
      }),button("Expand all",()=>{grid.views.forEach((_,i)=>expanded.add(i));render();}),
      button("Collapse all",()=>{expanded.clear();render();}));
      actions.append(button("Use selected appearance for all plots",()=>{
        const style=model.copy(state.view.style);
        const appearance=["mark","uncertainty","horizontal","stacked","marker_size","line_width","opacity","series_styles","value_floor"];
        for(const view of grid.views) {
          view.style=model.copy(style);
          const definition=state.registry.routines.find(item=>item.name===model.name(view));
          for(const field of definition?.params || []) {
            const value=state.view.options?.[field.name];
            if(!appearance.includes(field.name) || value===undefined)continue;
            if(field.choices && !field.choices.includes(value))continue;
            view.options ||= {};view.options[field.name]=model.copy(value);
          }
        }
        save();render();
      }));
      panels.append(actions);
    }
    return {render,select,editData,replaceSelected,updateDataSummary};
  }
  window.MLWizAnalysisGrid={create};
})();
