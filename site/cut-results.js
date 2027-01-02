/* Measured review for Two Cuts. Files and exports stay in this browser. */
(() => {
  "use strict";
  const $=k=>document.getElementById(k),C=window.cutCredit;
  const tell=(id,v)=>{$(id).textContent=v;};
  const make=(tag,label,cls="")=>{const n=document.createElement(tag);n.textContent=label;n.className=cls;return n;};
  const press=(button,on)=>button.setAttribute("aria-pressed",String(on));
  const label=(n,text)=>n.setAttribute("aria-label",text);
  const num=(v,d=4)=>v.toFixed(d);
  const score=v=>num(v/C.unit);
  const byOpening=v=>num(v/C.block);
  const signed=v=>(v>0?"+":v<0?"−":"")+num(Math.abs(v),6);
  const read=(id,choices,preferred)=>{
    $(id).replaceChildren(...choices.map(([val,text])=>new Option(text,val)));
    $(id).value=preferred;
  };
  const methods=["league","supervised","fixed"],controls=["base","zero","constant","position","local","oracle"];
  const titles={league:"Self-play",supervised:"Supervised",fixed:"Fixed opponent",base:"Frozen GPT-OSS",
    zero:"Always 00",constant:"Training favorite",position:"Position rule",local:"Local rule",oracle:"Hindsight",mine:"My entry"};
  const seeds=[27010171,27010172,27010173];
  const options=(obj,designer)=>{
    const list=methods.concat(designer?controls:[]).map(k=>[k,titles[k]]);
    if(obj.mine)list.unshift(["mine",designer?"My cuts":"My openings"]);
    methods.forEach(k=>seeds.forEach((s,i)=>list.push([k+"-"+s,titles[k]+" · seed "+(i+1)])));
    return list;
  };
  const cache={};
  let panel,camera,index=0,opening=0,code="00",mode=0,uploading=false,uploadRole;
  let A,B,current,selection=[],gaps=[];
  const group=()=>panel.groups[index],draft=()=>group().draft;
  const status=(s,error=false)=>{tell("message",s);$("message").classList.toggle("error",error);};
  const prompt=()=>status("Load a complete answer file for this panel. Your files stay in this tab.");
  const lookup=()=>panel.inspectors[$("opponent").value];
  const plot=(record,id)=>{
    tell(id+"Score",num(record.mean,6));
    tell(id+"Starts",num(record.starts,2));
    tell(id+"Best",record.best);
    tell(id+"Loss",num(record.inspection.regret,5));
  };

  function download(name,kind,value){
    const blob=typeof value==="string"?new Blob([value],{type:kind}):value;
    const a=document.createElement("a");
    a.download=name;a.href=URL.createObjectURL(blob);
    document.body.append(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(a.href),15000);
  }
  function csv(name,rows){
    // Only internal method IDs, numeric values and validated submissions appear.
    const text=rows.map(row=>row.join(",")).join("\r\n")+"\r\n";
    download(name+".csv","text/csv;charset=utf-8",text);
  }
  function panelExport(){
    const a=$("playerA").value,b=$("playerB").value,ins=$("opponent").value;
    const stats=q=>[q.code[0],q.code[1],q.gear.total,q.gear.robust,q.rank,q.served,q.gain,q.peak];
    const keys=k=>["X","Y","credit","robust","rank","opening_credit","loss_found","max_loss"].map(field=>k+"_"+field);
    csv("two-cuts-"+panel.key+"-panel",[
      ["id","drawing","designer_a","designer_b","inspector","opening",...keys("a"),...keys("b"),"best_credit","score_divisor","opening_divisor"],
      ...panel.groups.map((g,i)=>[g.draft.id,g.draft.drawing,a,b,ins,lookup()[i],
        ...stats(A.rows[i]),...stats(B.rows[i]),g.best,C.unit,C.block])
    ]);
  }
  function startExport(){
    const gear=current.gear;
    csv(draft().id+"-"+code+"-starts",[
      ["id","drawing","X","Y","start","opening","motor","motion",
        ...C.loads.map(v=>"pass_"+v+"_pN_nm"),"all_five","supply_u_eV","work_u_eV","uniform_u_eV","credit","divisor"],
      ...Array.from({length:128},(_,i)=>[draft().id,draft().drawing,code[0],code[1],i,i>>3,
        C.fields[(i>>2)&1],C.motion[i&3],...C.loads.map((_,k)=>(gear.pass[i]>>k)&1),
        +(gear.pass[i]===31),...(gear.energy(i)??["","",""]),gear.credit[i],C.scale])
    ]);
  }

  function selectors(a,b,o){
    const choices=options(panel.players,true);
    read("playerA",choices,a);read("playerB",choices,b);
    read("opponent",options(panel.inspectors,false),o);
    $("forget").hidden=!(panel.players.mine||panel.inspectors.mine);
  }

  function course(key){
    if(uploading||panel?.key===key)return;
    const old=["playerA","playerB","opponent"].map(k=>$(k).value);
    panel=cache[key]??=C.panel(key,window.nanoBlanks,window.cutTrials);
    for(const s of ["test","repeat"])press($(s),key===s);
    index=0;mode=0;
    $("filter").value="all";
    const keep=(k,r,f)=>k&&Object.hasOwn(r,k)?k:f;
    selectors(keep(old[0],panel.players,"league"),keep(old[1],panel.players,"supervised"),keep(old[2],panel.inspectors,"league"));
    prompt();compare(true);
  }

  async function upload(){
    const file=$("upload").files[0];$("upload").value="";
    if(!file||uploading)return;
    uploading=true;
    const controls=["test","repeat","readDesign","readChallenge","forget"];
    controls.forEach(k=>{$(k).disabled=true;});
    try{
      if(file.size>4*1024*1024)throw Error("Choose a JSONL file up to 4 MiB.");
      const answers=C.submission(new Uint8Array(await file.arrayBuffer()),panel.drafts,uploadRole);
      const a=$("playerA").value,b=$("playerB").value,o=$("opponent").value;
      if(uploadRole){
        panel.inspectors.mine=answers;
        selectors(a,b,"mine");
      }else{
        panel.players.mine=answers;
        selectors("mine",b==="mine"?"league":a==="mine"?b:a,o);
      }
      $("filter").value="all";compare();
      status(panel.n+" "+(uploadRole?"openings loaded as inspector.":"cut pairs loaded as A.")+" Only this tab holds the answers.");
    }catch(e){status(e.message||"Cannot read this answer file.",true);}
    finally{uploading=false;controls.forEach(k=>{$(k).disabled=false;});}
  }
  function clear(){
    for(const cached of Object.values(cache)){
      delete cached.players.mine;delete cached.inspectors.mine;
    }
    selectors("league","supervised","league");$("filter").value="all";compare();
    status("Removed your entries from both panels.");
  }

  function compare(home=false){
    const play=id=>C.match(panel.groups,panel.players[$(id).value],lookup());
    A=play("playerA");B=play("playerB");plot(A,"A");plot(B,"B");
    gaps=A.rows.map((q,j)=>q.gear.total-B.rows[j].gear.total);
    const w=gaps.filter(v=>v>0).length,l=gaps.filter(v=>v<0).length,d=gaps.length-w-l;
    tell("difference",signed((A.credit-B.credit)/(panel.n*C.unit)));
    tell("matchVerdict","A wins "+w+"  ·  "+d+" tied  ·  B wins "+l);
    ["wins","draws","losses"].forEach((id,j)=>{$(id).style.width=[w,d,l][j]*100/panel.n+"%";});
    filter(false,home);
  }
  function filter(first,home=false){
    const kind=$("filter").value;
    const different=i=>A.rows[i].code!==B.rows[i].code;
    const pick=({same:i=>!different(i),different,better:i=>gaps[i]>0,worse:i=>gaps[i]<0})[kind]??(()=>true);
    selection=gaps.map((_,i)=>i).filter(pick);
    if(kind==="plus")selection.sort((i,j)=>gaps[j]-gaps[i]);
    if(kind==="minus")selection.sort((i,j)=>gaps[i]-gaps[j]);
    if(kind==="risk")selection.sort((i,j)=>A.rows[j].gain-A.rows[i].gain);
    const n=selection.length;
    $("worktop").hidden=!n;$("none").hidden=!!n;$("jump").disabled=!n;
    $("prev").disabled=$("next").disabled=!n;
    const now=first||!selection.includes(index)?selection[0]:index;
    read("jump",selection.map(j=>[j,"Drawing "+(j+1)]),now);
    if(n)visit(now,home);
    else{$("siblings").replaceChildren();tell("showing","0 matches");}
  }
  function visit(i,home=false){
    const pos=selection.indexOf(i);
    if(pos<0)return;
    index=i;$("jump").value=i;
    $("prev").disabled=pos===0;$("next").disabled=pos===selection.length-1;
    tell("showing",(pos+1)+" / "+selection.length);
    $("siblings").replaceChildren();
    if(group().others.length>1){
      $("siblings").append(make("span","Same blanks"));
      for(const j of group().others){
        const n=make("button",j+1);
        n.onclick=()=>{index=j;$("filter").value="all";filter(false);};
        press(n,i===j);label(n,"Drawing "+(j+1)+" with the same blank sites. Show all drawings.");
        $("siblings").append(n);
      }
    }
    code=A.rows[i].code;opening=lookup()[i];render(home);
  }

  const count=mask=>C.loads.reduce((n,_,k)=>n+((mask>>k)&1),0);
  const direction=j=>j&1?"←":"→";
  const motor=j=>j<4?"Speed":"Torque";
  const start=j=>j&2?"rest":"roll";
  const describe=j=>motor(j)+" "+(j&2?"from rest":"rolling")+" "+(j&1?"reverse":"forward");
  const matrixLabel=j=>make("span",motor(j)+" · "+start(j)+" "+direction(j));
  const stepButton=(button,cell,last,cols,prefix)=>{
    button.onkeydown=e=>{
      if(e.shiftKey||e.ctrlKey||e.altKey||e.metaKey)return;
      const shift={ArrowLeft:-1,ArrowRight:1,ArrowUp:-cols,ArrowDown:cols}[e.key];
      if(shift===undefined)return;
      e.preventDefault();
      const to=cell+shift;
      if(to>=0&&to<=last)$(prefix+to).focus();
    };
  };
  function layout(){
    $("cuts").append(make("span","X↓ Y→","mapAxis"));
    for(let j=0;j<4;j++)$("cuts").append(make("span","Y"+j,"axis y"));
    for(let i=0;i<16;i++){
      if(!(i&3))$("cuts").append(make("span","X"+(i>>2),"axis x"));
      const b=make("button","","tile");
      b.id="cut"+i;
      b.onclick=()=>select(C.codes[i]);
      stepButton(b,i,15,4,"cut");
      $("cuts").append(b);
    }
    for(let h=0;h<2;h++){
      const sub=make("div","","band");
      const head=make("div","","groupKey");
      head.append(make("span","Opening"),...Array.from({length:8},(_,m)=>matrixLabel(m)),make("span","All five"));
      sub.append(head);
      for(let j=h*8;j<h*8+8;j++){
        const b=make("button","","openingColumn");
        b.id="start"+j;
        b.onclick=()=>orient(j);
        stepButton(b,j,15,8,"start");
        sub.append(b);
      }
      $("starts").append(sub);
    }
    const title=make("div","","loadRow loadHeader");
    title.append(make("span","Start"),...C.loads.map(v=>make("span",v)),make("span","Score"));
    $("loads").append(title);
    for(let m=0;m<8;m++){
      const row=make("button","","loadRow");
      row.id="launch"+m;
      row.onclick=()=>{mode=m;chooseStart();};
      stepButton(row,m,7,1,"launch");$("loads").append(row);
    }
  }
  function renderCells(){
    const key=$("metric").value;
    const text=g=>key==="open"?byOpening(g.columns[opening]):key==="success"?String(g.robust):score(g.total);
    const values=group().gears.map(g=>key==="open"?g.columns[opening]:key==="success"?g.robust:g.total);
    const lo=Math.min(...values),hi=Math.max(...values);
    C.codes.forEach((v,i)=>{
      const g=group().gears[i],n=$("cut"+i),mark=make("span","","marks");
      const ratio=(values[i]-lo)/(hi-lo||1);
      n.style.setProperty("--tone",String(.035+.245*ratio));
      const players=[];
      for(const [name,row] of [["A",A],["B",B]]){
        if(row.rows[index].code===v){
          mark.append(make("span",name,"badge "+name));players.push(name);
        }
      }
      const desc=["X"+v[0]+" Y"+v[1],...players,"score "+num(g.total/C.unit,6),g.robust+" successful starts",
        "opening "+opening+" score "+byOpening(g.columns[opening])].join(", ");
      n.title=desc;label(n,desc);press(n,v===code);
      const markCode=make("span",v,"cellCode");markCode.append(mark);
      n.replaceChildren(markCode,make("strong",text(g)));
      n.classList.toggle("maximum",hi>lo&&values[i]===hi);
    });
    for(const [name,row] of [["A",A],["B",B]]){
      const q=row.rows[index];
      tell("value"+name,q.code+" · "+score(q.gear.total));
      press($("pick"+name),q.code===code);
    }
    tell("best","Best "+C.codes[group().top]+(group().ties>1?" · "+group().ties+" tied":""));
    press($("best"),current.diff===0);
    const g=current.gear;
    tell("chosen","Cuts "+code+"  ·  "+num(g.total/C.unit,6)+" score  ·  "+g.robust+" of 128 starts  ·  rank "+current.rank+" of 16");
  }

  function renderStarts(){
    const g=current.gear;
    for(let j=0;j<16;j++){
      const b=$("start"+j),hidden=lookup()[index]===j,items=[];
      const head=make("strong",j);head.classList.toggle("target",hidden);
      const details=["Opening "+j,hidden?"inspector’s choice":"",g.coverage[j]+" of 8 successful"];
      for(let m=0;m<8;m++){
        const v=count(g.pass[8*j+m]);
        const span=make("span",v===5?"✓":v,"tally t"+v);
        span.title=describe(m)+" · "+v+" / 5";
        details.push(span.title);items.push(span);
      }
      b.replaceChildren(head,...items,make("b",g.coverage[j]+"/8"));
      press(b,j===opening);label(b,details.filter(Boolean).join(", "));
    }
    const weak=current.loss.indexOf(current.peak);
    tell("inspect","Inspector chose "+lookup()[index]);
    tell("expose","Largest loss at "+weak);
    $("expose").onclick=()=>orient(weak);
    tell("lossHere","Opening "+opening+"  ·  loss "+byOpening(current.gain)+"  ·  worst "+byOpening(current.peak));
    const winner=group().gears.findIndex(v=>v.columns[opening]===group().high[opening]);
    const pos=window.nanoBlanks.positions[opening];
    tell("selectedOpening","Opening "+opening+" · cuts "+code);
    tell("poseLabel","Driver "+pos.driver+" · follower register "+pos.clock);
    tell("loadText",g.coverage[opening]+" of 8 starts passed every brake. These cuts score "+
      byOpening(current.served)+" here. "+(current.gain===0?"No cut pair scores higher here.":
      "Cuts "+C.codes[winner]+" reach "+byOpening(group().high[opening])+"."));
    $("rerun").hidden=!current.gain;
    tell("rerun","View cuts "+C.codes[winner]+" here");
    $("rerun").onclick=()=>select(C.codes[winner]);
    for(let m=0;m<8;m++){
      const b=$("launch"+m),i=8*opening+m,flags=g.pass[i];
      const marks=C.loads.map((_,k)=>flags&(1<<k)?make("span","✓","pass"):make("span","×","fail"));
      const v=num(g.credit[i]/C.scale,4);
      b.replaceChildren(matrixLabel(m),...marks,make("span",v));
      label(b,describe(m)+", "+C.loads.map((load,k)=>load+((flags&(1<<k))?" pass":" fail")).join(", ")+", score "+v);
    }
    chooseStart();
  }

  function chooseStart(){
    for(let m=0;m<8;m++)press($("launch"+m),mode===m);
    const i=8*opening+mode,gear=current.gear,values=gear.energy(i);
    const desc="Start "+i+" · "+describe(mode)+". ";
    const misses=C.loads.filter((_,k)=>!(gear.pass[i]&(1<<k)));
    tell("energy",desc+(values?
      ["Input","Brake work","Uniform work"].map((k,j)=>k+" "+num(values[j]/C.scale,6)+" eV").join(" · ")+
      ". Credit "+num(gear.credit[i]/C.scale,6)+".":
      "Failed at "+misses.join(", ")+" pN nm. This start earned zero. Energy sums are recorded only after five passes."));
  }

  function render(home=false){
    current=C.choice(group(),code,opening);
    camera.show(draft(),code,opening,home);
    tell("drawingId",draft().id);
    const symbols=Array.from(draft().drawing,(letter,i)=>{
      const mark="XY".includes(letter);
      return make("span",current.gear.word[i],mark?letter.toLowerCase():"");
    });
    $("carving").replaceChildren(...symbols);
    label($("carving"),"Completed wheel "+current.gear.word);
    renderCells();renderStarts();
  }
  function select(v){code=v;render();}
  function orient(j){opening=j;render();}
  function init(){
    $("results").hidden=false;
    camera=window.toothCamera(window.nanoBlanks,download);
    layout();
    for(const s of ["test","repeat"])$(s).onclick=()=>course(s);
    for(const k of ["playerA","playerB","opponent"])$(k).onchange=()=>compare();
    $("upload").onchange=upload;
    $("readDesign").onclick=()=>{uploadRole=false;$("upload").click();};
    $("readChallenge").onclick=()=>{uploadRole=true;$("upload").click();};
    $("forget").onclick=clear;
    $("prev").onclick=()=>visit(selection[selection.indexOf(index)-1]);
    $("next").onclick=()=>visit(selection[selection.indexOf(index)+1]);
    $("jump").onchange=e=>visit(Number(e.target.value));
    $("filter").onchange=()=>filter(true);
    $("restore").onclick=()=>{$("filter").value="all";filter(true);};
    $("pickA").onclick=()=>select(A.rows[index].code);
    $("pickB").onclick=()=>select(B.rows[index].code);
    $("best").onclick=()=>select(C.codes[group().top]);
    $("metric").onchange=renderCells;
    $("inspect").onclick=()=>orient(lookup()[index]);
    $("scoresCsv").onclick=panelExport;$("trialsCsv").onclick=startExport;
    course("test");
  }
  try{init();}
  catch(error){
    $("results").hidden=true;$("problem").hidden=false;
    tell("problem","Could not load the measured panel. Extract the entire gallery and reopen this page.");
    console.error(error);
  }
})();
