/* Designer and inspector answer independently. This page never reads motion grades. */
(() => {
  "use strict";
  const $=k=>document.getElementById(k);
  const tell=(k,v)=>{$(k).textContent=v;};
  const el=(name,v,cls="")=>{const n=document.createElement(name);n.textContent=v;n.className=cls;return n;};
  const select=(node,yes)=>node.setAttribute("aria-pressed",String(yes));
  const tabs=["face","focusX","focusY","both","mesh"],roles=["designer","inspector"];
  const data=window.nanoBlanks, colors=["x","y"],joints=["X","Y"];
  const side=[[.11,.23,.95],[0,.55,.38]];
  const labels=["lower right","lower left","upper right","upper left"];
  const board={};
  let setup,viewer,assembly,slot,shot=false;
  let split="test",role="designer",code="00",opening=0,mode=0,entry=0;
  let anchors=[],factor=1,center,frame;
  const active=()=>board[split][role],items=()=>data.panels[split],item=()=>items()[entry];
  const designing=()=>role==="designer",answer=()=>designing()?code:opening;
  const sites=()=>joints.map(k=>item().drawing.indexOf(k));
  const complete=v=>item().drawing.replace("X",v[0]).replace("Y",v[1]);
  const pair=(a,b)=>[a,b].join("");
  const blankCount=()=>active().rows.filter(v=>v===null).length;
  const token=()=>split+"-"+role;
  const prefix=()=>item().id+"-"+(designing()?code:"inspector")+"-opening-"+opening;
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

  // Inspector previews use only the sites shared by *all* cuts. The eight
  // possible tip carbons per blank are drawn as smaller beads. Do not render
  // a hidden designer answer, or export a schematic as a finished structure.
  function commonAtoms(){
    const alternatives=Array.from("0123",d=>setup.assemble(complete(d+d)));
    const tags=r=>Array.from(r.z,(_,k)=>r.ids[k]>=0?r.ids[k]:
       r.xyz[3*k]+","+r.xyz[3*k+1]+","+r.xyz[3*k+2]);
    const sets=alternatives.slice(1).map(r=>new Set(tags(r)));
    const shared=Uint8Array.from(tags(alternatives[0]),v=>sets.every(a=>a.has(v)));
    return {...alternatives[0],shared};
  }
  function build(){
    const next=designing()?complete(code):item().drawing;
    if(next!==slot){assembly=designing()?setup.assemble(next):commonAtoms();slot=next;}
  }
  const xyz=(q,k)=>[q[3*k],q[3*k+1],q[3*k+2]];
  const mean=(q,ids)=>[0,1,2].map(j=>ids.reduce((sum,k)=>sum+q[3*k+j],0)/ids.length);
  const origin=[81.5,0,-5.75];
  function render(home=false) {
    build();
    const study=mode===1||mode===2,overview=mode<3;
    const stock=setup.pose(setup.body,opening);
    const positions=setup.pose(assembly,opening),keys=sites(),atoms=[];
    const spots=keys.map(i=>data.tips[i].flat());
    const middle=spots.map(ids=>mean(stock,ids));
    const focus=study?middle[mode-1]:origin;
    const theta=Math.atan2(focus[1],focus[0]-origin[0]);
    const c=Math.cos(theta),s=Math.sin(theta);
    const view=overview?"face":mode===3?"pair":"teeth";
    factor=study?4.7:1;
    center=overview?origin:mode===3?[50,2,-3]:[31,0,-3];
    frame=mode;
    function add(q,k,h,tint,r) {
      let [x,y,z]=xyz(q,k);
      if(study){
        x-=focus[0];y-=focus[1];z-=focus[2];
        if(x*x+y*y+z*z>19*19)return;
        // A tangential horizontal axis and axial vertical axis give a
        // consistent end view on every tooth, including opposite blanks.
        [x,y,z]=[origin[0]+factor*(-s*x+c*y),factor*z,origin[2]+factor*(c*x+s*y)];
      }
      atoms.push(x,y,z,(r||(h ? .73 : .99))*factor,...tint);
    }
    if(!overview){
      const driver=setup.driver,q=setup.pose(driver,opening);
      for(let i=0;i<driver.z.length;i++){
        const h=driver.z[i]===1;
        add(q,i,h,h?[.56,.66,.98]:[.2,.3,.6]);
      }
    }
    viewer.driverCount=atoms.length/7;
    const mark=new Map();
    keys.forEach((i,j)=>assembly.pairs[i].forEach(k=>mark.set(k,j)));
    for(let i=0;i<assembly.z.length;i++){
      if(assembly.shared&&!assembly.shared[i])continue;
      const h=assembly.z[i]===1;
      const color=mark.has(i)?side[mark.get(i)]:h?[1,.69,.35]:[.97,.29,.085];
      add(positions,i,h,color,mark.has(i)?1.1:0);
    }
    if(!designing())spots.forEach((ids,j)=>ids.forEach(k=>add(stock,k,false,side[j],.56)));
    anchors=keys.map((i,j)=>designing()?mean(positions,assembly.pairs[i]):middle[j]);
    viewer.atoms=new Float32Array(atoms);
    viewer.view=view;
    tabs.forEach((k,i)=>select($(k),mode===i));
    if(home)reset();
    viewer.pose(null);
    tell("caption",study?"Tip "+joints[mode-1]+" · looking inward":overview?"Driven gear · opening "+opening:"Nominal mesh · before seating");
    $("wheel").setAttribute("aria-label",(designing()?"Gear "+assembly.word:"Alternatives for "+item().drawing)+", "+$("caption").textContent);
  }
  function reset(){
    viewer.reset();
    const w=$("wheel").clientWidth,h=$("wheel").clientHeight;
    if(mode===0) viewer.zoom=Math.min(.87,Math.max(.67,(h-105)/Math.min(w,h)));
    if(mode===1||mode===2)viewer.zoom=1.47;
    viewer.redraw();
  }
  function position(scale){
    const host=$("wheel"),w=host.clientWidth,h=host.clientHeight;
    const pixels=scale*factor;
    const unit=[.5,1,2,5,10,20,50].filter(v=>v*pixels<Math.min(120,w*.37)).pop()||.5;
    $("toothScale").style.width=(unit*pixels)+"px";
    $("toothScale").replaceChildren(el("span",unit+" Å"));
    const a=Math.cos(viewer.tilt),b=Math.sin(viewer.tilt),u=Math.cos(viewer.turn),v=Math.sin(viewer.turn);
    const roll=frame===3 ? .36 : 0,c=Math.cos(roll),s=Math.sin(roll);
    let last=null;
    anchors.forEach((avg,i)=>{
      const node=$("sight").children[i];
      const [x,y,z]=avg.map((val,j)=>val-center[j]);
      const px=scale*((c*u+s*b*v)*x+(-s*u+c*b*v)*y+a*v*z);
      const py=-scale*(s*a*x+c*a*y-b*z);
      const length=Math.hypot(px,py);
      const angle=Math.atan2(py,px);
      const edge=frame===0?34:29;
      const ax=px+w/2,ay=py+h/2;
      let nx=ax+edge*Math.cos(angle),ny=ay+edge*Math.sin(angle);
      nx=Math.min(w-18,Math.max(18,nx));ny=Math.min(h-19,Math.max(19,ny));
      if(ny<76&&Math.abs(nx-w/2)<178)ny=76;
      if(ny>h-70&&nx>w-172)ny=h-70;
      if(ny>h-58&&nx<146)ny=h-58;
      if(last&&Math.hypot(nx-last[0],ny-last[1])<30)nx+=(nx<w/2?1:-1)*33;
      node.hidden=frame!==0||ax<0||ax>w||ay<0||ay>h||length<1;
      if(!node.hidden){
        node.style.left=nx+"px";node.style.top=ny+"px";
        node.style.setProperty("--angle",Math.atan2(ay-ny,ax-nx)+"rad");
        node.style.setProperty("--len",Math.max(0,Math.hypot(nx-ax,ny-ay)-5)+"px");
        last=[nx,ny];
      }
    });
    if(shot){shot=false;picture();}
  }

  function picture(){
    const canvas=viewer.canvas,w=canvas.width,h=canvas.height;
    const size=Math.max(18,Math.round(.026*w)),pad=Math.round(size*1.2),out=document.createElement("canvas");
    out.width=w;out.height=h+Math.round(size*6.7);
    const ctx=out.getContext("2d");
    ctx.fillStyle="#eff0eb";ctx.fillRect(0,0,out.width,out.height);
    ctx.drawImage(canvas,0,0);
    ctx.fillStyle="#142129";ctx.font="bold "+size+"px sans-serif";
    ctx.fillText("Two Cuts   /   "+item().id+"   /   "+$("caption").textContent,pad,h+size*1.35,w-2*pad);
    ctx.font=size+"px monospace";
    ctx.fillText((designing()?assembly.word+"   ·   "+code:"Unfinished   ·   "+item().drawing)+"   /   Opening "+opening,pad,h+size*2.85,w-2*pad);
    ctx.font=Math.floor(size*.84)+"px sans-serif";
    ctx.fillText(designing()?"Nominal geometry before seating   ·   115,570.736 Da":"Possible pairs at both blanks   ·   Schematic only",pad,h+size*4.21,w-2*pad);
    ctx.fillText("Tom Moore (MIT)   ·   Edits by Nick Titterton (CC BY 4.0)",pad,h+size*5.63,w-2*pad);
    const name=prefix()+".png";
    out.toBlob(blob=>{
      $("png").disabled=false;
      if(blob)download(name,"image/png",blob);
      else tell("notice","Image unavailable. Try resetting the view.");
    });
  }
  function exportGeometry(kind){
    if(designing())download(prefix()+"."+kind,kind==="json"?"application/json":"text/plain",
      setup.geometry(assembly,opening,item(),code,kind));
  }
  function tool(i){
    mode=i;render(true);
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
    record();render(home);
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
    mode=designing()?0:3;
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
    setup=window.carveWheel(data);
    for(const s of ["test","repeat"]){
      board[s]={};
      const size=s==="test"?480:120;
      if(data.panels[s].length!==size||data.panels[s].some((row,i)=>
          row.id!=="cuts-"+s+"-"+String(i).padStart(4,"0")||
          row.drawing.length!==16||!/^[0-3]*X[0-3]*Y[0-3]*$/.test(row.drawing)))throw Error("Different panel");
      for(const r of roles)board[s][r]={index:0,rows:Array(size).fill(null),bulk:null};
    }
    roles.forEach(v=>{$(v).onclick=()=>switchTo(split,v);});
    tabs.forEach((v,i)=>{$(v).onclick=()=>tool(i);});
    joints.forEach((v,i)=>{
      $("look"+v).onclick=()=>tool(i+1);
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
    $("png").onclick=()=>{shot=true;$("png").disabled=true;viewer.redraw();};
    for(const kind of ["xyz","json"])$(kind).onclick=()=>exportGeometry(kind);
    $("reset").onclick=reset;
    $("out").onclick=()=>viewer.magnify(-1);
    $("in").onclick=()=>viewer.magnify(1);
    $("wheel").addEventListener("keydown",e=>{
      if(!e.ctrlKey&&!e.metaKey&&!e.altKey&&(e.key==="Home"||e.key==="0")){
        e.preventDefault();e.stopImmediatePropagation();reset();
      }
    });
    $("lab").hidden=false;
    viewer=new window.nanoView.Viewer($("wheel"),position);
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
