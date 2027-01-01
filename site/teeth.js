/* Designer and inspector answer independently. This page never reads motion grades. */
(() => {
  "use strict";
  const $=k=>document.getElementById(k);
  const tell=(k,v)=>{$(k).textContent=v;};
  const el=(name,v,cls="")=>{const n=document.createElement(name);n.textContent=v;n.className=cls;return n;};
  const select=(node,yes)=>node.setAttribute("aria-pressed",String(yes));
  const roles=["designer","inspector"];
  const data=window.nanoBlanks, colors=["x","y"],joints=["X","Y"];
  const labels=["lower right","lower left","upper right","upper left"];
  const board={};
  let camera,pendingView=null;
  let split="test",role="designer",code="00",opening=0,entry=0;
  const active=()=>board[split][role],items=()=>data.panels[split],item=()=>items()[entry];
  const designing=()=>role==="designer",answer=()=>designing()?code:opening;
  const sites=()=>joints.map(k=>item().drawing.indexOf(k));
  const complete=v=>item().drawing.replace("X",v[0]).replace("Y",v[1]);
  const pair=(a,b)=>[a,b].join("");
  const blankCount=()=>active().rows.filter(v=>v===null).length;
  const token=()=>split+"-"+role;
  const saved=(msg,err=false)=>{tell("saved",msg);$("saved").classList.toggle("error",err);};

  function download(name,kind,value){
    const blob=typeof value==="string"?new Blob([value],{type:kind}):value;
    const a=document.createElement("a");
    a.download=name;a.href=URL.createObjectURL(blob);
    document.body.append(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(a.href),15000);
  }

  const smallLabel=window.matchMedia("(max-width: 455px)");
  function record(saveViewport=false){
    const state=active();
    const left=blankCount(),n=state.rows.length,val=state.rows[entry];
    const title=designing()?"Designer":"Inspector";
    const count=(n-left)+" of "+n;
    tell("counter",count+" saved");
    tell("progress",title+" · "+(split==="test"?"Random":"Repeating")+" · "+count+" recorded.");
    tell("notice",val===null?"Preview only. Record your answer to keep it.":val===answer()?"Recorded "+val+" for this drawing.":"Recorded "+val+". This preview has not been recorded.");
    $("apply").firstChild.textContent=(val===null?"Record ":"Update ")+answer()+" ";
    $("apply").disabled=val===answer();$("erase").disabled=val===null;
    $("advance").disabled=!left;
    $("submit").disabled=!!left;
    tell("remaining",left?left+" unanswered. Record every drawing to save a complete submission.":"The answer sheet is complete. Save JSONL for the command-line scorer.");
    tell("pattern","Copy this preview to the "+left+" unanswered rows in this set. Existing answers stay in place.");
    tell("fill","Fill blanks with "+answer());
    $("fill").disabled=!left;
    $("undo").disabled=state.bulk===null;
    if(!saveViewport)return;
    const index=$("entry");
    Array.from(index.options).forEach((option,i)=>{
      const t=(smallLabel.matches?"#":"Drawing ")+(i+1)+(state.rows[i]!==null?" ✓":"");
      if(t!==option.textContent)option.textContent=t;
    });
  }

  function edit(i,val) {
    const state=active();
    state.rows[i]=val;
    if(state.bulk) {
      state.bulk.delete(i);
      if(!state.bulk.size)state.bulk=null;
    }
    record(true);
  }
  function bulk(){
    const state=active();
    const missing=state.rows.flatMap((v,i)=>v===null?[i]:[]);
    if(!missing.length)return;
    state.bulk=new Set(missing);
    for(const i of missing)state.rows[i]=answer();
    record(true);
    saved("Filled "+missing.length+" blanks with "+answer()+".");
  }
  function restore(){
    if(!active().bulk)return;
    for(const i of active().bulk)active().rows[i]=null;
    active().bulk=null;
    record(true);
    saved("Cleared the copied answers. Your other changes are intact.");
  }
  function saveDraft(){
    const raw={version:1,source:data.source,split,role,rows:active().rows};
    download(token()+"-draft.json","application/json",JSON.stringify(raw)+"\n");
    saved("Draft prepared for "+split+" · "+role+".");
  }
  function submit(){
    if(blankCount())return;
    const lines=items().map(({id},i)=>JSON.stringify({answer:active().rows[i],id}));
    download(token()+".jsonl","application/x-ndjson",lines.join("\n")+"\n");
    saved("Submission ready with "+lines.length+" answers.");
  }
  async function loadDraft(){
    const file=$("picker").files[0],where=token();
    $("picker").value="";
    if(!file)return;
    let d;
    try{
      if(file.size>32000)throw Error("too large");
      const raw=await file.text();
      d=JSON.parse(raw);
      if(!d||typeof d!=="object"||d.version!==1||d.source!==data.source||
           Object.keys(d).join(",")!=="version,source,split,role,rows"||raw.trim()!==JSON.stringify(d))
        throw Error("format");
    }catch{saved("Use an unedited Two Cuts draft from this question set.",true);return;}
    if(where!==token()||d.role!==role||d.split!==split) {
      saved("Choose the same role and question set as the draft, then open it again.",true);return;
    }
    const valid=a=>designing()?typeof a==="string"&&/^[0-3]{2}$/.test(a):Number.isInteger(a)&&a>=0&&a<=15;
    if(!Array.isArray(d.rows)||d.rows.length!==items().length||d.rows.some(a=>a!==null&&!valid(a))){
      saved("Invalid answer sheet. No answers changed.",true);return;
    }
    const state=active(),conflict=d.rows.findIndex((v,i)=>v!==null&&state.rows[i]!==null&&v!==state.rows[i]);
    if(conflict!==-1){saved("Your answer for drawing "+(conflict+1)+" differs. No answers changed.",true);return;}
    const before=blankCount();
    d.rows.forEach((v,i)=>{if(v!==null)state.rows[i]=v;});
    const n=before-blankCount();
    if(n){state.bulk=null;visit(entry);}
    saved("Recovered "+n+" answers.");
  }

  function colorWord(id,word,blank=false){
    const ids=sites();
    $(id).replaceChildren(...Array.from(word,(v,i)=>el("span",v,colors[ids.indexOf(i)]||"")));
    $(id).setAttribute("aria-label",(blank?"Drawing ":"Wheel ")+Array.from(word).join(" "));
  }
  function preview(home=false) {
    const ids=sites(),design=designing(),d=item().drawing;
    colorWord("strip",d,true);
    tell("tipSites","X at tooth "+ids[0]+"   /   Y at tooth "+ids[1]);
    tell("prompt",design?"Keep one pair at each tip.":"Find a weak opening.");
    tell("instructions",design?"Choose a cut for X and a cut for Y. Aim for useful work across all 128 starts.":"Choose the opening where switching to better cuts could gain the most credit. You have one inspection.");
    $("cuts").hidden=!design;$("starts").hidden=design;
    roles.forEach(name=>select($(name),role===name));
    joints.forEach((key,i)=>Array.from($("cut"+key).children).forEach((n,j)=>select(n,String(j)===code[i])));
    Array.from($("angles").children).forEach((n,j)=>select(n,j===opening));
    if(design)colorWord("word",complete(code));
    else {tell("word","Opening "+opening);$("word").removeAttribute("aria-label");}
    tell("choice",design?"Answer "+code:"8 starts");
    tell("mount","Driver "+data.positions[opening].driver+" · follower register "+data.positions[opening].clock);
    $("opening").value=opening;
    tell("indexValue",opening);
    $("xyz").disabled=$("json").disabled=!design;
    tell("fileNote",design?"13,880 atoms · 115,570.736 Da. XYZ uses the chosen opening. JSON includes local coordinates, transforms and bonds.":"The inspector sees a schematic with all four pairs at each blank. Switch to Designer for an exportable wheel.");
    const describe=(i,j)=>joints[j]+" at tooth "+i+(design?" keeps carbons "+data.tips[i][Number(code[j])].join(" and ")+".":" has four possible pairs.");
    tell("indices",ids.map(describe).join(" "));
    record();camera.show(item(),designing()?code:null,opening,home,pendingView);pendingView=null;
  }
  function visit(i,home=false){
    const state=active();
    entry=state.index=i;
    $("entry").value=i;
    const val=state.rows[i];
    if(designing()){code=val??"00";opening=0;}
    else {code="00";opening=val??0;}
    $("prev").disabled=i===0;$("next").disabled=i+1===items().length;
    preview(home);
  }
  function switchTo(s,r,init=false){
    if(!init&&s===split&&r===role)return;
    if(!init)active().index=entry;
    const same=s===split;
    split=s;role=r;
    if(!same||init){
      $("entry").replaceChildren(...items().map((v,i)=>new Option("Drawing "+(i+1),String(i))));
    }
    $("panel").value=s;
    pendingView=designing()?0:3;
    visit(same?entry:active().index,true);record(true);saved("");
  }
  function nextBlank(){
    const {rows}=active();
    for(let i=1;i<=rows.length;i++){
      const n=(entry+i)%rows.length;
      if(rows[n]===null){visit(n);return;}
    }
  }
  function button(i,j){
    const n=el("button",String(j));
    n.setAttribute("aria-label",joints[i]+" cut "+j+", "+labels[j]);
    const ns="http://www.w3.org/2000/svg";
    const chart=document.createElementNS(ns,"svg");
    chart.setAttribute("viewBox","0 0 22 32");chart.setAttribute("aria-hidden","true");
    for(let k=0;k<4;k++){
      const point=document.createElementNS(ns,"circle");
      point.setAttribute("cx",k%2?6:16);
      point.setAttribute("cy",k<2?26:6);
      point.setAttribute("r",k===j?4.45:3.1);
      if(k===j)point.classList.add("chosen");
      chart.append(point);
    }
    n.append(chart);
    n.onclick=()=>{code=i===0?pair(j,code[1]):pair(code[0],j);preview();};
    return n;
  }
  function init(){
    for(const s of ["test","repeat"]){
      board[s]={};
      const size=s==="test"?480:120;
      if(data.panels[s].length!==size||data.panels[s].some((row,i)=>
          row.id!=="cuts-"+s+"-"+String(i).padStart(4,"0")||
          row.drawing.length!==16||!/^[0-3]*X[0-3]*Y[0-3]*$/.test(row.drawing)))throw Error("Different panel");
      for(const r of roles)board[s][r]={index:0,rows:Array(size).fill(null),bulk:null};
    }
    roles.forEach(v=>{$(v).onclick=()=>switchTo(split,v);});
    joints.forEach((v,i)=>{
      $("look"+v).onclick=()=>camera.tool(i+1);
      $("cut"+v).replaceChildren(...[0,1,2,3].map(j=>button(i,j)));
    });
    for(let i=0;i<16;i++){
      const n=el("button",String(i));
      n.onclick=()=>{opening=i;preview();};
      $("angles").append(n);
    }
    $("panel").onchange=e=>switchTo(e.target.value,role);
    $("entry").onchange=e=>visit(Number(e.target.value));
    $("opening").oninput=e=>{opening=Number(e.target.value);preview();};
    $("prev").onclick=()=>visit(entry-1);
    $("next").onclick=()=>visit(entry+1);
    $("apply").onclick=()=>edit(entry,answer());
    $("erase").onclick=()=>edit(entry,null);
    $("advance").onclick=nextBlank;
    $("fill").onclick=bulk;$("undo").onclick=restore;
    $("draft").onclick=saveDraft;$("submit").onclick=submit;
    $("picker").onchange=loadDraft;$("resume").onclick=()=>$("picker").click();
    $("lab").hidden=false;
    camera=window.toothCamera(data,download);
    switchTo(split,role,true);
    smallLabel.addEventListener("change",()=>record(true));
  }
  try{init();}
  catch(error){
    $("lab").hidden=true;$("problem").hidden=false;
    tell("problem","Could not load Two Cuts. Extract the entire gallery, then reopen this page.");
    console.error(error);
  }
})();
