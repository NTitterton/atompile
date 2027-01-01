/* Spend one 128-launch sweep on one or more edits. The viewer only reveals paid outcomes. */
(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const say = (id,value) => { $(id).textContent=value; };
  const el = (tag,words="",cls="") => {
    const a=document.createElement(tag);
    a.textContent=words;a.className=cls;
    return a;
  };
  const press=(id,on)=>$(id).setAttribute("aria-pressed",String(on));
  function check(v){if(!v)throw Error("Inconsistent repair log");}
  const data=window.nanoSweeps, stock=window.nanoBlanks, views=["pair","face","tip"];
  const source="https://github.com/NTitterton/atompile/blob/main/docs/repair-budget.md";
  const titles={
    league:"Self-play",ridge:"Ridge","league-ridge":"Self-play + ridge",
    "league-adjacent":"Self-play + adjacent","margin-league":"Margin + self-play",
    adjacent:"Adjacent",margin:"Margin",fixed:"Fixed",supervised:"Supervised",
    neighbors:"Neighbors",base:"Base"
  };
  const glyphs={old:"·",miss:"×",held:"✓",lost:"−",new:"+",same:"×"};
  const states={old:"Working",miss:"Failed",held:"Kept",lost:"Lost",new:"Gained",same:"Still fails"};
  const letters=["Speed +","Speed −","Speed +","Speed −","Torque +","Torque −","Torque +","Torque −"];
  const decode=x=>Uint8Array.from(atob(x),c=>c.charCodeAt(0));
  const bit=(b,i)=>Boolean((b[i>>3]>>(i&7))&1);
  const nums=Array.from({length:128},(_,i)=>i);
  const candidates=Array.from({length:48},(_,i)=>i);
  const count=v=>v.toLocaleString("en-US");
  const label=(n,t)=>n+" "+t+(n===1?"":"s");
  const tooth=m=>Math.floor(m/3);
  const alternatives=(w,j)=>"0123".replace(w[j],"");
  function edit(w,m){
    const j=tooth(m);
    return w.slice(0,j)+alternatives(w,j)[m%3]+w.slice(j+1);
  }
  function open(id){
    const [word,original,reserve,outputs]=data.drafts[id];
    const initial=decode(original),safe=decode(reserve),results=decode(outputs);
    check(/^[0123]{16}$/.test(word)&&initial.length===16&&safe.length===16&&results.length===48*16);
    const live=nums.filter(i=>bit(initial,i)).length;
    return {id,word,initial,safe,results,live,steps:id<32?decode(data.fine[id]):null};
  }
  function nameStart(i){
    const [pos,mode,state]=data.starts[i];
    const [speed,direction]=state.split("_");
    return "Start "+i+" · Opening "+pos+" · "+mode+" · "+(speed==="cold"?"rest":"moving")+" · "+direction;
  }
  function unpack(id,key){
    const steps=[];
    let m=-1;
    for(const code of decode(data.tracks[key].turns[id])){
      if(code>=128){m=code-128;check(m>=0&&m<48);}
      else {check(m>=0&&steps.length<128);steps.push([m,code]);}
    }
    return steps;
  }
  function attempt(m){
    return {m,start:0,tests:new Map(),kept:0,gains:[],missed:0,proof:false,reject:"",length:0};
  }
  function play(gear,tape,stop){
    const attempts=[],visited=new Set();
    let row=null;
    check(stop<=tape.length&&stop<=128);
    for(let i=0;i<stop;i++){
      const [m,s]=tape[i];
      check(Number.isInteger(m)&&m>=0&&m<48&&Number.isInteger(s)&&s>=0&&s<128);
      if(!row||row.m!==m){
        check((!row||row.reject)&&!visited.has(m));
        visited.add(m);row=attempt(m);row.start=i+1;attempts.push(row);
      }
      const prior=bit(gear.initial,s),pass=bit(gear.results,128*m+s);
      check(!row.reject&&!row.proof&&!row.tests.has(s)&&(prior||!row.gains.length));
      row.tests.set(s,{kind:prior?(pass?"held":"lost"):(pass?"new":"same"),call:i+1});
      row.length++;
      if(prior){
        if(pass)row.kept++;
        else row.reject="Lost start "+s;
      } else if(pass)row.gains.push(s);
      else if(++row.missed===128-gear.live)row.reject="No gain possible";
      row.proof=Boolean(!row.reject&&row.kept===gear.live&&row.gains.length);
    }
    return {attempts,row,visited,solved:Boolean(row&&row.proof),spent:stop};
  }
  function compare(a,b){
    const lost=[],gained=[];
    for(const i of nums){
      if(bit(a,i)!==bit(b,i))(bit(a,i)?lost:gained).push(i);
    }
    return {lost,gained};
  }
  function detail(g,m){
    const pair=compare(g.initial,g.results.subarray(16*m,16*m+16)),rows=[pair];
    if(g.steps) for(let i=0;i<2;i++){
      const original=i*16,after=original+(m+1)*32;
      rows.push(compare(g.steps.subarray(original,original+16),g.steps.subarray(after,after+16)));
    }
    return rows;
  }
  let gear,key="league",tape=[],turn=0,human=false,manual=[],move=0,focus=0;
  let match,active,before=false,camera=0,rig,viewer,cache=null,lastView="",personalResult="";
  function short(m){
    const j=tooth(m);
    return "Tooth "+j+" · "+gear.word[j]+" → "+edit(gear.word,m)[j];
  }
  function selectTeam(team,atEnd=true){
    key=team;
    $("team").value=key;
    tape=unpack(gear.id,key);
    turn=atEnd?tape.length:0;
    human=false;
    focus=turn?tape[turn-1][1]:0;
    before=false;
    draw();
  }
  function setDraft(n,end=true){
    n=(n+2048)%2048;
    gear=open(n);
    $("draft").value=n;
    cache=new Map();
    move=0;manual=[];focus=0;storedMove=storedStart=0;before=false;personalResult="";
    tape=unpack(n,key);
    turn=end?tape.length:0;
    if(!human&&turn)focus=tape[turn-1][1];
    say("notice","");
    draw();
  }
  function seek(i){
    if(human)return;
    turn=Math.min(tape.length,Math.max(0,i));
    focus=turn?tape[turn-1][1]:0;
    draw();
  }
  function current(){
    match=play(gear,human?manual:tape,human?manual.length:turn);
    if(!human)move=match.row?match.row.m:tape.length?tape[0][0]:0;
    active=match.row&&match.row.m===move?match.row:attempt(move);
  }
  function live(){
    return human&&!match.solved&&match.spent<128&&gear.live<128&&!active.reject;
  }
  function valid(i){
    return live()&&!active.tests.has(i)&&(bit(gear.initial,i)||!active.gains.length);
  }
  function choose(m){
    if(!human||move===m||match.visited.has(m)||match.solved||match.spent===128||active.length&&!active.reject)return;
    move=m;before=false;personalResult="";draw();
  }
  function pay(mode){
    if(!live())return;
    const old=manual.length,j=move;
    for(const s of mode==="one"?[focus]:nums){
      if(!valid(s)||(mode==="old"&&!bit(gear.initial,s))||(mode==="gain"&&bit(gear.initial,s)))continue;
      manual.push([j,s]);focus=s;current();
      if(match.solved||active.reject||match.spent===128||mode==="gain"&&active.gains.length)break;
    }
    if(manual.length===old)return;
    personalResult="Used "+label(manual.length-old,"call")+". ";
    draw();
  }
  let storedMove=0,storedStart=0;
  const movesAvailable=()=>candidates.filter(i=>!match.visited.has(i)||i===move);
  function selectors(){
    const locked=!!(active.length&&!active.reject)||match.solved||match.spent===128||gear.live===128;
    const j=tooth(move),word=gear.word,options=movesAvailable();
    const t=$("tooth"),c=$("cut");
    if(!t.options.length)for(let i=0;i<16;i++)t.add(new Option(String(i),String(i)));
    for(let i=0;i<16;i++)t.options[i].disabled=!options.some(m=>tooth(m)===i);
    t.value=String(j);
    if(c.dataset.word!==word||c.dataset.tooth!==String(j)){
      c.dataset.word=word;c.dataset.tooth=String(j);c.replaceChildren();
      [...alternatives(word,j)].forEach((x,i)=>c.add(new Option(word[j]+" → "+x,String(3*j+i))));
    }
    for(const opt of c.options)opt.disabled=!options.includes(+opt.value);
    c.value=String(move);
    t.disabled=c.disabled=locked;
    $("spend").disabled=!valid(focus);
    $("saveOld").disabled=!nums.some(i=>valid(i)&&bit(gear.initial,i));
    $("findGain").disabled=!nums.some(i=>valid(i)&&!bit(gear.initial,i));
    const left=128-match.spent;
    let hint="Batch tests go in start order. They stop at the first loss or gain.";
    if(!left)hint="You spent all 128 calls. Start over or try another gear.";
    else if(match.solved)hint="You can replay another team on this draft or try another gear.";
    else if(gear.live===128)hint="Already working on every start. Try another draft.";
    else if(active.reject)hint="Choose another cut to continue with "+label(left,"call")+".";
    else if(active.length)hint="Finish this attempt before switching edits. Each new test costs one call.";
    say("manualNote",personalResult+hint);
  }
  const cells=[];
  function makeGrid(){
    const area=$("grid");
    area.append(el("span","", "corner"));
    area.append(el("span","","second repeat"));
    for(let j=0;j<16;j++)area.append(el("span",String(j),"axis"+(j>=8?" second":"")));
    for(let i=0;i<8;i++){
      const label=el("div",letters[i],"motor");
      label.append(el("span",i%4<2?"Moving":"Rest"));
      const repeat=label.cloneNode(true);
      repeat.classList.add("second","repeat");
      area.append(label,repeat);
      for(let j=0;j<16;j++){
        const id=j*8+i,button=el("button");
        cells[id]=button;
        button.dataset.start=String(id);
        if(j>=8)button.dataset.second='';
        button.onclick=()=>pick(id);
        button.onkeydown=e=>{
          if(e.altKey||e.ctrlKey||e.metaKey)return;
          const step={ArrowUp:-1,ArrowDown:1,ArrowRight:8,ArrowLeft:-8}[e.key];
          if(step===undefined)return;
          e.preventDefault();
          const where=Math.abs(step)===1?j*8+(i+step+8)%8:(id+step+128)%128;
          pick(where);cells[where].focus({preventScroll:true});
        };
        area.append(button);
      }
    }
  }
  function kind(i){
    const entry=active.tests.get(i);
    return entry?entry.kind:bit(gear.initial,i)?"old":"miss";
  }
  function map(){
    for(const i of nums){
      const b=cells[i],s=kind(i),entry=active.tests.get(i),flag=i===focus;
      if(b.className!==s){b.className=s;b.textContent=glyphs[s];}
      b.tabIndex=flag?0:-1;
      b.setAttribute("aria-pressed",String(flag));
      const txt=nameStart(i)+" · "+states[s]+(entry?" on call "+entry.call:" before editing");
      b.title=txt;b.setAttribute("aria-label",txt);
    }
    const r=active.tests.get(focus);
    say("selection",nameStart(focus));
    const state=bit(gear.safe,focus)?"Pass with reserve":bit(gear.initial,focus)?"Pass":"Fail";
    say("seen",state+(r?" → "+(r.kind==="held"||r.kind==="new"?"Pass":"Fail")+" · Call "+r.call:" · Untested edit"));
    $("seen").className=r?r.kind:"";
  }
  function pick(i){
    focus=i;map();
    if(human){storedStart=i;selectors();}
    render();
  }
  function progress(){
    const {row,solved,spent}=match;
    const full=spent===128||!human&&turn===tape.length;
    const kept=active.kept+" of "+gear.live+" working starts checked";
    const gain=active.gains.length?"Recovered start "+active.gains[0]:"No gain yet";
    const team=human?"You":titles[key];
    let title="Try a repair",detail=gear.live+" original passes. Prove that the edit keeps them all and adds one.";
    if(gear.live===128){title="Every start works";detail="This draft has no failed start to recover.";}
    else if(solved){title="Repair verified";detail=team+" kept all "+gear.live+" working starts and recovered start "+row.gains[0]+".";}
    else if(full){
      title=spent===128?"Out of calls":"No verified edit";
      detail=(row&&row.reject?row.reject+". ":"")+"The original stays. No repair was proved in "+label(spent,"call")+".";
    } else if(active.reject){
      title="Edit rejected";detail=active.reject+". "+(human?"Try a different tooth or cut.":"This edit gets no more calls.");
    } else if(active.length){
      title=active.gains.length?"Protect the passes":"Testing edit "+move;
      detail=kept+". "+gain+".";
    } else if(spent){
      title="Try another edit";detail="The last edit failed. "+label(128-spent,"call")+" left to prove a repair.";
    } else if(!human)title="Ready to replay";
    say("summary",title);say("verdict",detail);say("cost",spent+" / 128 calls");
    $("summary").className=solved?"ok":full||active.reject?"reject":"";
    $("manual").hidden=$("playing").hidden=$("practice").hidden=!human;
    $("teamLabel").hidden=$("playback").hidden=human;
    press("solo",human);press("replay",!human);
    if(human){
      storedMove=move;storedStart=focus;selectors();
    } else{
      $("time").max=tape.length;$("time").value=turn;
      $("time").disabled=!tape.length;
      $("time").style.setProperty("--progress",(turn/Math.max(1,tape.length)*100)+"%");
      $("time").setAttribute("aria-valuetext",label(turn,"call")+" out of "+tape.length);
      $("begin").disabled=$("less").disabled=!turn;
      $("end").disabled=$("more").disabled=turn===tape.length;
    }
    for(const b of $("scores").querySelectorAll("button"))b.setAttribute("aria-pressed",String(!human&&b.dataset.team===key));
  }
  function assemble(word){
    if(!cache.has(word)){
      if(cache.size>=6)cache.delete(cache.keys().next().value);
      cache.set(word,rig.assemble(word));
    }
    return cache.get(word);
  }
  function render(reset=false){
    const opening=Math.floor(focus/8),tooth=Math.floor(move/3);
    const word=before?gear.word:edit(gear.word,move);
    const markKey=[word,tooth,camera,opening,before].join("|");
    if(!reset&&markKey===lastView)return;
    lastView=markKey;
    const part=assemble(word),driver=rig.driver,atoms=[];
    const only=camera===1||camera===2,study=camera===2;
    const factor=study?4.7:1;
    const pos=rig.pose(part,opening),source=rig.pose(rig.body,opening);
    const ids=stock.tips[tooth].flat();
    // Keep the camera center fixed relative to the uncut tooth when comparing cuts.
    const center=[0,1,2].map(k=>ids.reduce((s,i)=>s+source[i*3+k],0)/ids.length);
    const t=Math.atan2(center[1],center[0]-81.5),c=Math.cos(t),s=Math.sin(t);
    function add(q,i,h,color,special=0){
      let x=q[3*i],y=q[3*i+1],z=q[3*i+2];
      if(study){
        x-=center[0];y-=center[1];z-=center[2];
        if(x*x+y*y+z*z>19*19)return;
        [x,y,z]=[81.5+factor*(-s*x+c*y),z*factor,-5.75+factor*(c*x+s*y)];
      }
      atoms.push(x,y,z,(special||(h ? .73 : .99))*factor,...color);
    }
    if(!only){
      const q=rig.pose(driver,opening);
      for(let i=0;i<driver.z.length;i++){
        const h=driver.z[i]===1;
        add(q,i,h,h?[.52,.67,1]:[.14,.29,.84]);
      }
    }
    viewer.driverCount=atoms.length/7;
    const mark=new Int8Array(part.z.length).fill(-1);
    part.pairs.forEach((pair,j)=>pair.forEach(i=>{mark[i]=j;}));
    for(let i=0;i<part.z.length;i++){
      const h=part.z[i]===1,j=mark[i];
      const active=j===tooth;
      const tint=active?[.01,.59,.42]:h?[1,.68,.39]:[.91,.265,.075];
      add(pos,i,h,tint,active?1.1:0);
    }
    viewer.atoms=new Float32Array(atoms);
    viewer.view=only?"face":"pair";
    views.forEach((id,i)=>press(id,i===camera));
    if(reset)home();
    viewer.pose(null);
    const note=study?"Tooth "+tooth+" · cut "+part.word[tooth]:camera===1?"Driven wheel":"Pair";
    say("caption",(before?"Original":"Edited")+" · "+note+" · opening "+opening);
    press("before",before);press("after",!before);
    $("wheel").setAttribute("aria-label",$("caption").textContent+", before seating");
  }
  function home(){
    viewer.reset();
    if(camera===0)viewer.zoom=.93;
    if(camera===1)viewer.zoom=Math.max(.67,Math.min(.89,1-106/$("wheel").clientHeight));
    if(camera===2)viewer.zoom=1.42;
    viewer.redraw();
  }

  function pattern(){
    const j=tooth(move),a=gear.word,b=edit(a,move);
    say("editName","Edit "+move);say("toothName",short(move));
    const area=$("word");
    area.replaceChildren(el("span","Original"));
    for(let r=0;r<16;r++)area.append(el("b",a[r],r===j?"changed":""));
    area.append(el("span","Edited"));
    for(let r=0;r<16;r++)area.append(el("b",b[r],r===j?"changed":""));
    const orig=stock.tips[j][a[j]],next=stock.tips[j][b[j]];
    say("delta","The green pair changes from carbon sites "+orig.join(" and ")+" to "+next.join(" and ")+". Both assemblies have 13,880 atoms.");
  }
  function receipt(){
    const row=match.row,h=$("checkpoint");
    h.replaceChildren();
    if(!match.solved){
      h.textContent=gear.live===128?"No launch is left to recover.":active.length&&!active.reject?
        (gear.live-active.kept)+" old passes remain to check on this edit. "+(active.gains.length?"A gain is recorded.":"A gain is also required."):
        "A single lost start rejects the edit even if it gains others.";
      return;
    }
    const paid=row.gains[0],panels=detail(gear,row.m);
    h.append(el("b","After the proof"));
    const full=panels[0].gained;
    h.append(el("span","Paid calls proved a gain at start "+paid+". The full 20 fs screen gained "+full.join(", ")+" and lost none."));
    if(panels.length===3){
      const verdict=panels.slice(1).every(x=>x.gained.includes(paid)&&!x.lost.length);
      h.append(el("b",verdict?"The same proof holds at both shorter steps.":"The same proof did not survive both shorter steps."));
      panels.slice(1).forEach((x,i)=>{
        h.append(el("span",(i?"1.25 fs":"5 fs")+" · Gained "+(x.gained.join(", ")||"none")+" · Lost "+(x.lost.join(", ")||"none")));
      });
    }else h.append(el("span","Finer-step checks cover drafts 0 through 31."));
  }
  function history(){
    const area=$("history");
    area.replaceChildren();
    say("explain",human?"Each line shows what your paid tests have established.":"Jump to the last call of an attempt. A lost start ends it immediately.");
    if(!match.attempts.length)area.append(el("p","No calls spent yet."));
    for(const [i,x] of match.attempts.entries()){
      const item=el(human?"div":"button","","trail");
      const last=x.start+x.length-1;
      const state=x.proof?"Verified":x.reject||("Kept "+x.kept+" of "+gear.live);
      const time=x.length===1?"Call "+last:"Calls "+x.start+"–"+last;
      item.append(el("b",String(i+1).padStart(2,"0")),el("span",short(x.m)),el("span",time),el("strong",state,x.proof?"ok":x.reject?"reject":""));
      if(!human)item.onclick=()=>{seek(last);$("time").focus({preventScroll:true});};
      area.append(item);
    }
    receipt();
  }
  function draw(){
    current();progress();map();pattern();render(!lastView);history();
  }
  function save(name,type,text){
    const a=el("a"),url=URL.createObjectURL(new Blob([text],{type}));
    a.href=url;a.download=name;document.body.append(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),30000);
    say("notice","Prepared "+name);
  }
  const credit="Adapted from Tom Moore, Diamond Machine Parts (MIT). Edits by Nick Titterton (CC BY 4.0).";
  const origin="https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3";
  const license="https://creativecommons.org/licenses/by/4.0/";
  function exportLog(){
    const sourceKey=human?"manual":key;
    const trials=(human?manual:tape.slice(0,turn)).map(([m,s],i)=>({
      number:i+1,edit:m,word:edit(gear.word,m),start:s,setting:data.starts[s],
      original:bit(gear.initial,s),pass:bit(gear.results,m*128+s)
    }));
    const result={
      version:"one-sweep-1",draft:gear.id,word:gear.word,team:sourceKey,brake_pN_nm:925,step_fs:20,
      working:nums.filter(i=>bit(gear.initial,i)),reserve:nums.filter(i=>bit(gear.safe,i)),
      budget:128,calls:trials,confirmed:match.solved,
      solution:match.solved?{edit:active.m,start:active.gains[0],word:edit(gear.word,active.m)}:null,
      evidence:data.pins,method:source,credit,source:origin,license
    };
    save("repair-"+gear.id+"-"+sourceKey+"-"+match.spent+".json","application/json",JSON.stringify(result,null,2)+"\n");
  }
  let shot=false;
  function picture(){
    const canvas=viewer.canvas,w=canvas.width,h=canvas.height;
    const size=Math.max(15,Math.round(.024*w)),pad=Math.round(size*1.2),out=document.createElement("canvas");
    out.width=w;out.height=h+Math.round(size*6.7);
    const ctx=out.getContext("2d");
    ctx.fillStyle="#ecefe9";ctx.fillRect(0,0,out.width,out.height);
    ctx.drawImage(canvas,0,0);
    ctx.fillStyle="#142129";ctx.font="bold "+size+"px sans-serif";
    ctx.fillText("One more start   /   "+$("caption").textContent,pad,h+size*1.36,w-2*pad);
    ctx.font=size+"px monospace";
    ctx.fillText((before?gear.word:edit(gear.word,move))+"  ·  Draft "+gear.id+"  ·  "+(before?"Original":"Edit "+move),pad,h+size*2.86,w-2*pad);
    ctx.font=Math.floor(size*.84)+"px sans-serif";
    ctx.fillText("Before seating   ·   115,570.736 Da   ·   "+("Tooth "+tooth(move)+" in green"),pad,h+size*4.21,w-2*pad);
    ctx.fillText("Tom Moore (MIT)   ·   Edits by Nick Titterton (CC BY 4.0)",pad,h+size*5.64,w-2*pad);
    const name="repair-"+gear.id+"-"+(before?"original":"edit-"+move)+"-opening-"+Math.floor(focus/8)+"-"+views[camera]+".png";
    out.toBlob(blob=>{
      $("png").disabled=false;
      if(blob)save(name,"image/png",blob);
      else say("notice","Image unavailable. Try resetting the view.");
    });
  }
  function exportPose(){
    const word=before?gear.word:edit(gear.word,move),pos=Math.floor(focus/8);
    const name="repair-"+gear.id+"-"+(before?"original":"edit-"+move)+"-opening-"+pos;
    const lines=[13880,name+" | "+word+" | angstrom | nominal opening before seating | 4518 driver atoms first | "+credit+" "+license+" "+origin+" "+stock.cad_notice.replace(/\s+/g," ").trim()];
    for(const part of [rig.driver,assemble(word)]){
      const q=rig.pose(part,pos);
      part.z.forEach((n,i)=>lines.push([n===6?"C":"H",q[3*i],q[3*i+1],q[3*i+2]].join(" ")));
    }
    check(lines.length===13882);
    save(name+".xyz","chemical/x-xyz",lines.join("\n")+"\n");
  }
  function controls(){
    const n=data.drafts.length;
    function change(){
      const p=$("draft"),v=p.valueAsNumber;
      if(Number.isInteger(v)&&v>=0&&v<n&&v!==gear.id)setDraft(v);
      p.value=gear.id;
    }
    $("draft").onchange=change;
    $("draft").onkeydown=e=>{if(e.key==="Enter"){e.preventDefault();change();e.currentTarget.blur();}};
    $("back").onclick=()=>setDraft(gear.id-1);
    $("next").onclick=()=>setDraft(gear.id+1);
    $("example").onclick=()=>{
      key="league";$("team").value=key;
      if(gear.id===data.example)selectTeam(key);
      else{human=false;setDraft(data.example);}
    };
    $("another").onclick=()=>setDraft(gear.id+1+Math.floor(Math.random()*(n-1)));
    $("restart").onclick=()=>setDraft(gear.id);
    $("solo").onclick=()=>{
      if(human)return;
      human=true;before=false;move=storedMove;focus=storedStart;draw();
    };
    $("replay").onclick=()=>{
      if(!human)return;
      human=false;before=false;seek(turn);
    };
    $("team").onchange=e=>selectTeam(e.currentTarget.value);
    $("time").oninput=e=>seek(e.currentTarget.valueAsNumber);
    $("end").onclick=()=>seek(tape.length);
    $("begin").onclick=()=>seek(0);
    $("less").onclick=()=>seek(turn-1);
    $("more").onclick=()=>seek(turn+1);
    $("tooth").onchange=e=>{
      const id=+e.currentTarget.value;
      const next=movesAvailable().find(m=>tooth(m)===id);
      if(next!==undefined)choose(next);
    };
    $("cut").onchange=e=>choose(+e.currentTarget.value);
    $("spend").onclick=()=>pay("one");
    $("saveOld").onclick=()=>pay("old");
    $("findGain").onclick=()=>pay("gain");
    views.forEach((name,j)=>{$(name).onclick=()=>{camera=j;render(true);};});
    $("in").onclick=()=>viewer.magnify(1);
    $("out").onclick=()=>viewer.magnify(-1);
    $("home").onclick=home;
    $("before").onclick=()=>{before=true;render();};
    $("after").onclick=()=>{before=false;render();};
    $("log").onclick=exportLog;
    $("xyz").onclick=exportPose;
    $("png").onclick=()=>{$("png").disabled=true;shot=true;viewer.redraw();};
    for(const id of data.order)$("team").add(new Option(titles[id],id));
    for(const id of [...data.order].sort((a,b)=>data.tracks[b].verified-data.tracks[a].verified)){
      const stats=data.tracks[id],area=$("scores"),b=el("button");
      b.dataset.team=id;
      b.append(el("span",titles[id]),el("span",count(stats.single)),el("b",count(stats.verified)));
      b.onclick=()=>{
        selectTeam(id);
        $("team").focus({preventScroll:true});
        $("modes").scrollIntoView({block:"center"});
      };
      area.append(b);
    }
  }
  function initialize(){
    check(data.version===1&&data.drafts.length===2048&&data.starts.length===128&&data.fine.length===32);
    check(data.order.length===11&&data.order.every(k=>titles[k]&&data.tracks[k].turns.length===2048));
    check(data.order.reduce((a,k)=>a+data.tracks[k].calls,0)===2734624);
    check(data.starts.every(([o],i)=>o===Math.floor(i/8))&&data.example===421);
    const r=play(open(data.example),unpack(data.example,"league"),128);
    check(r.solved&&r.row.m===30&&r.row.gains[0]===125);
    rig=window.carveWheel(stock);
    makeGrid();controls();
    $("lab").hidden=false;
    viewer=new window.nanoView.Viewer($("wheel"),()=>{if(shot){shot=false;picture();}});
    setDraft(data.example);
  }
  try{initialize();}
  catch(error){
    $("lab").hidden=true;$("problem").hidden=false;
    say("problem","Could not check the saved tests. Keep all the gallery files together and reopen the page.");
    throw error;
  }
})();
