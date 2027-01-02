/* Work through one recorded match, entirely in this tab. */
(()=>{
  "use strict";
  const $=k=>document.getElementById(k);
  const tell=(id,v)=>{$(id).textContent=v;};
  const {codes,loads,scale,fields,motion}=window.cutCredit;
  const indices=codes.map((_,i)=>i);
  const node=(tag,value,cls="")=>{
    const n=document.createElement(tag);
    n.className=cls;n.textContent=value;
    return n;
  };
  const flag=(b,t)=>b.setAttribute("aria-pressed",String(t));
  const score=(n,digits=6)=>n.toFixed(digits);
  const prob=(role,i)=>score(100*model[role].probabilities[i]/model.scale,2)+"%";
  const grades=k=>run.choices[k][mode].grade;
  const panel=()=>run.panels[mode];
  const rank=k=>1+codes.filter(j=>grades(j).credit>grades(k).credit).length;
  const best=()=>panel().summary.best[0];
  const solution=()=>run.proposal.answer;
  const caption=i=>(i<4?"Speed":"Torque")+" "+(i&2?"from rest":"in motion")+" "+(i&1?"reverse":"forward");
  let run,record,model,code,mode,opening,viewer,raw,pending=0,selected=0;
  function download(name,kind,value){
    const blob=typeof value==="string"?new Blob([value],{type:kind}):value;
    const a=document.createElement("a");
    a.download=name;a.href=URL.createObjectURL(blob);
    document.body.append(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(a.href),15000);
  }

  function arrows(buttons,n){
    buttons.forEach((b,i)=>b.onkeydown=e=>{
      const cols=n||getComputedStyle(b.parentNode).gridTemplateColumns.split(" ").length;
      const offset={ArrowRight:1,ArrowLeft:-1,ArrowUp:-cols,ArrowDown:cols}[e.key];
      if(!offset||e.ctrlKey||e.metaKey||e.altKey)return;
      e.preventDefault();
      const next=buttons[(i+buttons.length+offset)%buttons.length];
      next.focus();next.click();
    });
  }
  const cells=codes.map((k,i)=>{
    const b=node("button","");b.id="pair-"+k;
    b.append(node("strong",k),node("span",""));
    b.onclick=()=>choose(k);
    return b;
  });
  const openings=indices.map(i=>{
    const b=node("button","");b.id="opening-"+i;
    b.append(node("span",""),node("small",""),node("span",i));
    b.onclick=()=>setOpening(i);
    return b;
  });
  function matrix(){
    const metric=$("value").value;
    const unit=panel().summary.opening_divisor;
    const measure=(k,i)=>metric==="opening"?grades(k).openings[opening]/unit:
      metric==="prob"?model.designer.probabilities[i]/model.scale:grades(k)[metric];
    const vals=codes.map(measure),low=Math.min(...vals),high=Math.max(...vals);
    const short=metric==="score"?"work credit":metric==="opening"?"mean at opening "+opening:
      metric==="prob"?"designer probability":"starts passed";
    codes.forEach((k,i)=>{
      const b=cells[i];
      const v=metric==="prob"?prob("designer",i):metric==="robust"?String(vals[i]):score(vals[i],4);
      b.lastChild.textContent=v;
      b.setAttribute("aria-label","Pair "+k+", "+short+" "+v);
      b.title=k+" · "+short+" "+v+" · rank "+rank(k);
      flag(b,k===code);
      b.style.setProperty("--heat",String(high===low?0:(vals[i]-low)/(high-low)));
    });
    const grade=grades(code),diff=grades(best()).score-grade.score;
    const names=panel().summary.best;
    tell("original",(model?"GPT-OSS ":"Proposal ")+solution());
    tell("winner",names.length===1?"Best "+best():"Best "+best()+" · "+names.length+" tied");
    tell("decision","Pair "+code+" · rank "+rank(code)+" of 16 · "+grade.robust+" / 128 starts · "+score(grade.score)+" credit");
    let why=diff?"Pair "+best()+" earns "+score(diff)+" more on average.":names.length===1?"This pair earns the highest average credit.":"This pair ties for the highest average credit.";
    if(model)why+=" The designer gave "+code+" a "+prob("designer",codes.indexOf(code))+" probability.";
    tell("difference",why);
  }

  function room(i){
    const {summary}=panel();
    return (summary.alternatives[i].best-grades(code).openings[i])/summary.opening_divisor;
  }
  function opportunities(){
    const {summary}=panel(),at=run.proposal.opening;
    const values=indices.map(room);
    const high=Math.max(...values),j=values.indexOf(high);
    const ties=values.filter(v=>v===high).length;
    openings.forEach((b,i)=>{
      const label="Opening "+i+", possible gain "+score(values[i]);
      b.setAttribute("aria-label",label);b.title=label;
      b.style.setProperty("--gain",high?String(values[i]/high):"0");
      b.children[1].textContent=score(values[i],3);
      b.classList.toggle("picked",i===at);
      flag(b,i===opening);
    });
    $("reply").hidden=at===null;
    if(at!==null){
      tell("reply",(model?"Inspector ":"Submitted ")+at);
      $("reply").onclick=()=>setOpening(at);
    }
    tell("room",high?"Largest at "+j+(ties>1?" · "+ties+" tied":"")+" (+"+score(high,4)+")":"No opening gains");
    $("room").disabled=high===0;
    $("room").onclick=()=>setOpening(j);
    let text=at===null?"No opening was submitted.":
      (model?"The inspector chose "+at+" with "+prob("inspector",at)+" probability.":"The submitted opening was "+at+".")+
      " For the original pair "+solution()+", that leaves "+score(summary.challenge.gain/summary.opening_divisor)+" to gain there.";
    tell("challenge",text);
    const alt=summary.alternatives[opening].answers;
    const another=alt[0],canGain=values[opening]>0;
    tell("at","Opening "+opening+" · pair "+code);
    const current=grades(code).openings[opening]/summary.opening_divisor;
    const gap=grades(another).score-grades(code).score;
    tell("gain","Mean credit here is "+score(current)+". "+(canGain?"Pair "+another+" adds "+score(values[opening])+" at this opening.":"No other pair improves this opening."));
    $("better").hidden=!canGain;
    $("better").onclick=()=>choose(another);
    tell("better","Try "+another);
    tell("tradeoff",canGain?"Across all 128 starts, "+another+" scores "+(gap===0?"the same.":score(Math.abs(gap))+(gap>0?" more.":" less.")):
      alt.length===1?"Only this pair reaches that score here.":alt.length+" pairs share this score here.");
  }
  function rows(){
    const {steps}=panel();
    const starts=run.choices[code][mode].starts.slice(opening*8,opening*8+8);
    const grid=$("measurements"),head=node("div","","reading headerRow");
    head.append(node("span","Start"),node("span","fs"));
    loads.forEach((v,i)=>{
      const cell=node("span","");
      cell.append(node("span",v,"long"),node("span","ABCDE"[i],"short"));
      head.append(cell);
    });
    head.append(node("span","Credit"));
    grid.replaceChildren(head);
    const items=[];
    starts.forEach((s,j)=>{
      const b=node("button","","reading trial");
      const kind=node("span","","kind");
      kind.append(node("strong",j<4?"Speed":"Torque"),node("span",(j&2?"Rest":"Roll")+(j&1?" ←":" →")));
      b.append(kind);
      const group=node("span","","levels");
      const labels=[];
      steps.forEach((name,t)=>{
        const v=s.readings[t],part=node("span","","level");
        part.append(node("span",name.slice(0,-2)));
        v.passed.forEach(pass=>part.append(node("span",pass?"✓":"×",pass?"yes":"no")));
        labels.push(name+" "+v.passed.map((p,i)=>loads[i]+" "+(p?"pass":"fail")).join(", "));
        group.append(part);
      });
      const mean=score(s.credit/(steps.length*scale),4);
      b.setAttribute("aria-label",caption(j)+", "+labels.join(". ")+". Credit "+mean);
      b.append(group,node("strong",mean));
      items.push(b);grid.append(b);
      b.onclick=()=>{
        selected=j;
        items.forEach((elem,k)=>flag(elem,k===j));
        const details=s.readings.map((v,t)=>{
          const lead=steps[t].replace("fs"," fs")+" · ";
          if(!v.ok)return lead+"failed at "+loads.filter((_,k)=>!v.passed[k]).join(", ")+" pN nm.";
          return lead+score(v.uniform/scale,4)+" eV uniform work / "+score(v.input/scale,4)+" eV input.";
        });
        tell("energy",caption(j)+" · "+details.join(" "));
      };
    });
    arrows(items,1);
    items[selected].click();
    tell("method","Brakes A–E in pN nm, left to right · "+loads.join(" · ")+". Roll starts in motion. Arrows show forward (→) and reverse (←).");
  }
  function update(home=false){
    const pos=window.nanoBlanks.positions[opening];
    tell("word",run.choices[code].wheel+" · "+code);
    tell("mount","Opening "+opening+" · driver "+pos.driver+" · follower register "+pos.clock);
    flag($("screen"),mode==="screen");flag($("fine"),mode==="fine");
    matrix();opportunities();rows();
    viewer.show({id:model?"brake-example":"local-brakes",drawing:run.proposal.drawing},code,opening,home);
  }
  function choose(k){code=k;update();}
  function setOpening(j){opening=j;update();}
  function csv(){
    const header=["drawing","pair","wheel","opening","start","motor","motion","step_fs",
      ...loads.map(v=>"load_"+v+"_pN_nm"),"all_five","input_u_eV","work_u_eV","uniform_u_eV","credit_millionths",
      "all_steps","combined_credit_numerator","combined_credit_denominator"];
    const lines=[header.join(",")];
    const {steps}=panel();
    codes.forEach(k=>{
      const choice=run.choices[k];
      choice[mode].starts.forEach((start,i)=>{
        start.readings.forEach((row,t)=>{
          lines.push([run.proposal.drawing,k,choice.wheel,i>>3,i,fields[(i>>2)&1],motion[i&3],steps[t].slice(0,-2),
            ...row.passed.map(Number),Number(row.ok),row.input??"",row.work??"",row.uniform??"",row.credit,
            Number(start.ok),start.credit,steps.length*scale].join(","));
        });
      });
    });
    download("cuts-"+run.proposal.drawing+"-"+mode+".csv","text/csv",lines.join("\n")+"\n");
  }

  function display(doc,player,source=null){
    const checked=window.brakeRecord.read(doc);
    if(player&&(player.drawing!==checked.proposal.drawing||player.designer.answer!==checked.proposal.answer||
       player.inspector.opening!==checked.proposal.opening))throw Error("Different example answer.");
    run=checked;record=doc;raw=source;model=player;code=solution();mode=doc.fine?"fine":"screen";
    opening=run.proposal.opening??0;selected=0;
    const {drawing}=run.proposal;
    $("strip").replaceChildren(...Array.from(drawing,v=>node("span",v,"XY".includes(v)?v.toLowerCase():"")));
    $("strip").setAttribute("aria-label","Drawing "+drawing);
    tell("tipSites","X at site "+drawing.indexOf("X")+" · Y at site "+drawing.indexOf("Y"));
    tell("source",(model?"GPT-OSS-120B · Self-play":"Local file · Unverified source")+" · "+doc.launches.toLocaleString("en-US")+" launches per pass");
    $("value").value="score";
    $("value").querySelector('[value="prob"]').disabled=!model;
    $("fine").disabled=!doc.fine;
    $("lab").hidden=false;
    if(!viewer)viewer=window.toothCamera(window.nanoBlanks,download,"Five brakes");
    update(true);
  }

  async function open(file){
    if(!file)return;
    const request=++pending;
    let message="Open the unmodified run JSON from play_brakes.py. Your last drawing is still here.";
    try{
      if(file.size>300000||!file.size){message="Choose a file between 1 and 300,000 bytes.";throw Error();}
      const text=new TextDecoder("utf-8",{fatal:true}).decode(await file.arrayBuffer());
      const doc=JSON.parse(text);
      // Duplicate object keys disappear in JSON.parse. Count keys in both forms,
      // ignoring string content, before checking the shape and sums.
      const keys=t=>(t.replace(/"(?:[^"\\]|\\.)*"/g,"").match(/:/g)||[]).length;
      if(keys(text)!==keys(JSON.stringify(doc)))throw Error();
      const encode=v=>JSON.stringify(v,(_,x)=>x&&typeof x==="object"&&!Array.isArray(x)?
        Object.fromEntries(Object.keys(x).sort().map(k=>[k,x[k]])):x);
      if(window.crypto?.subtle){
        const bytes=new TextEncoder().encode(encode(doc.records));
        const stamp=await crypto.subtle.digest("SHA-256",bytes);
        if(Array.from(new Uint8Array(stamp),v=>v.toString(16).padStart(2,"0")).join("")!==doc.digest)throw Error();
      }
      if(request!==pending)return;
      display(doc,null,text);
      tell("fileStatus","Local file open · "+doc.proposal.drawing+". Scores recomputed. Source unverified.");
    }catch{
      if(request===pending)tell("fileStatus",message);
    }
  }

  try{
    $("matrix").replaceChildren(...cells);
    $("opportunities").replaceChildren(...openings);
    arrows(cells,4);arrows(openings,0);
    $("original").onclick=()=>choose(solution());
    $("winner").onclick=()=>choose(best());
    $("value").onchange=matrix;
    for(const key of ["screen","fine"])$(key).onclick=()=>{mode=key;update();};
    $("csv").onclick=csv;
    $("evidence").onclick=()=>download("brakes-"+run.proposal.drawing+".json","application/json",raw??JSON.stringify(record));
    $("open").onclick=()=>$("local").click();
    $("local").onchange=()=>{
      const file=$("local").files[0];
      $("local").value="";open(file);
    };
    const example=()=>display(window.brakeExample.report,window.brakeExample.answer);
    $("restore").onclick=()=>{pending++;example();tell("fileStatus","Restored the built-in example.");};
    example();
  }catch(error){
    $("lab").hidden=true;
    $("problem").hidden=false;
    tell("problem","The gear data could not be checked. Extract the whole gallery and reopen this page.");
    console.error(error);
  }
})();
