/* Coarse ordering and repeated fine measurements for Two Cuts. */
window.rimOrder=(()=>{
  "use strict";
  const F=window.cutSteps,C=window.cutCredit,reference="0".repeat(16);
  const check=(test,msg)=>{if(!test)throw Error("Rim survey. "+msg);};
  const metric=(r,step)=>r.stats[step].all;
  const order=step=>(a,b)=>{
    const A=metric(a,step),B=metric(b,step);
    return B.good-A.good||B.units-A.units||Number(a.word>b.word)-Number(a.word<b.word);
  };
  const count=r=>metric(r,"joint").good;
  const live=(r,j)=>r.short.pass[j]===31&&r.fine.pass[j]===31;
  function efficiency(values){
    const [w,s,u,v]=values.map(BigInt);
    // The products exceed 2^53. Only round the displayed difference.
    const delta=u*s-w*v;
    return {better:delta>0n,change:100*Number(delta)/Number(s*v)};
  }
  function load(panel,raw){
    check(panel.key==="repeat"&&panel.n===120&&raw.version===1&&raw.rows.length===1129,"Different panel.");
    const wheels=new Map(),sets=[[],[],[]];
    for(const [word,x,y,work] of raw.rows){
      check(/^[0-3]{16}$/.test(word)&&!wheels.has(word),"Bad drawing.");
      check(Array.isArray(work)&&work.length===8&&work.every(v=>Number.isSafeInteger(v)&&v>0),"Invalid energies.");
      const edits=word.replaceAll("0","").length;
      check(edits<=2,"Too many changes.");
      const row={word,edits,short:F.unpack(x),fine:F.unpack(y),work,
        ratios:[efficiency(work.slice(0,4)),efficiency(work.slice(4))]};
      wheels.set(word,row);sets[edits].push(row);
    }
    check(sets.map(a=>a.length).join()==="1,48,1080","Missing wheels.");
    for(const [i,g] of panel.groups.entries()){
      g.gears.forEach((gear,j)=>{
        const r=wheels.get(gear.word);
        check(r,"Unknown wheel.");
        if(r.stats)return; // Single edits and Uniform occur on several drawings.
        r.i=i;r.code=C.codes[j];
        r.stats={"20fs":F.totals([gear]),"5fs":F.totals([r.short]),
          "1.25fs":F.totals([r.fine]),joint:F.totals([r.short,r.fine])};
      });
    }
    const ref=wheels.get(reference);
    check([...wheels.values()].every(r=>r.stats)&&count(ref)===78,"Incomplete coverage.");
    for(const r of wheels.values()){
      r.shared=0;
      for(let j=0;j<128;j++)if(live(r,j)&&live(ref,j))r.shared++;
      r.gain=count(r)-r.shared;r.loss=count(ref)-r.shared;
      r.matched=F.steps.slice(1).every(s=>metric(r,s).good>metric(ref,s).good)&&
        r.shared>0&&r.ratios.every(q=>q.better);
    }
    for(const pack of sets.slice(1)){
      pack.sort(order("20fs")).forEach((r,i)=>{r.rank=i+1;});
      pack.slice().sort(order("joint")).forEach((r,i)=>{r.final=i+1;});
    }
    const field=sets[2],best=[];
    for(const r of field)best.push(!best.length||r.final<best.at(-1).final?r:best.at(-1));
    const nominees={};
    for(const key of ["learned","search","full","matched"]){
      const r=wheels.get(raw.labels[key]);
      check(r?.edits===2&&!r.label,"Missing finalist.");
      r.label=key;nominees[key]=r;
    }
    const eligible=[...wheels.values()].filter(r=>r.matched);
    check(eligible.length===1&&eligible[0]===nominees.matched&&best[23]===nominees.search&&
      best.at(-1)===nominees.full&&nominees.full.rank===395&&nominees.learned.rank===508,"Inconsistent nominations.");
    const overlap=field.slice(0,24).filter(r=>r.final<=24).length;
    const outside=field.slice(24).filter(r=>count(r)>count(best[23])).length;
    check(overlap===raw.overlap&&outside===raw.outside&&Object.keys(raw.limits).length===9&&
      Object.entries(raw.limits).every(([k,w])=>best[+k-1]?.word===w),"Shortlist changed.");
    return {wheels,sets,ref,field,best,nominees,overlap,outside};
  }
  function rows(study){
    const energy=["5fs","1.25fs"].flatMap(s=>["uniform","candidate"].flatMap(k=>
      ["uniform_work","input"].map(m=>k+"_"+m+"_"+s+"_u_eV")));
    return [
      ["wheel","edits","entry","rank_20fs_in_class","rank_joint_in_class","passes_20fs","passes_5fs","passes_1.25fs",
        "passes_joint","credit_20fs","credit_joint_twice","shared","gained","lost","qualified",...energy],
      ...study.sets.flat().map(r=>["w"+r.word,r.edits,r.label??(r.edits?"":"uniform"),r.rank??"",r.final??"",
        ...F.steps.map(t=>metric(r,t).good),metric(r,"20fs").units/2,metric(r,"joint").units,r.shared,r.gain,r.loss,
        +r.matched,...r.work])
    ];
  }
  const $=id=>document.getElementById(id);
  const tell=(id,v)=>{$(id).textContent=v;};
  const svg=(kind,attrs,text="")=>{
    const n=document.createElementNS("http://www.w3.org/2000/svg",kind);
    for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);
    n.textContent=text;return n;
  };
  const desc=r=>"Rank "+r.rank+" → "+r.final+" · "+count(r)+" passes";
  function chart(study,pick){
    const plot=$("rimPlot"),{field,best,ref}=study;
    let w=0,points=[],left,right,boundary,tag,mark,tile,gold,dot,trace,x,y;
    function layout(){
      if(!plot.clientWidth||!$("shortlist").open)return;
      w=plot.clientWidth;
      const h=plot.clientHeight;
      left=31;right=w-17;
      x=i=>left+(i-1)*(right-left)/1079;
      y=n=>h-34-(n-65)*(h-56)/20;
      plot.setAttribute("viewBox","0 0 "+w+" "+h);
      plot.replaceChildren($("rimTitle"),$("rimDesc"));
      const grid=(x1,y1,x2,y2,cls)=>svg("path",{d:"M"+x1+" "+y1+"L"+x2+" "+y2,class:cls});
      const text=(a,b,v,align="end")=>svg("text",{x:a,y:b,"text-anchor":align},v);
      tile=svg("rect",{x:left-4,y:9,height:h-33,class:"rimZone"});
      plot.append(tile);
      for(const n of [65,70,75,80,85]){
        plot.append(grid(left,y(n),right,y(n),"rimGrid"),text(left-7,y(n)+4,n));
      }
      for(const i of (w<470?[1,360,720,1080]:[1,180,360,540,720,900,1080])){
        plot.append(text(x(i),h-7,i,"middle"));
      }
      plot.append(grid(left,y(78),right,y(78),"rimRef"),text(left-7,y(78)+4,count(ref)));
      points=field.map(r=>[x(r.rank),y(count(r)),r]);
      trace=points.map(([a,b])=>"M"+a.toFixed(2)+" "+b.toFixed(2)+"h.01");
      plot.append(svg("path",{d:trace.join(""),class:"rimCloud"}));
      mark=svg("path",{class:"rimKept"});
      boundary=grid(0,9,0,h-24,"rimBoundary");
      const line=["M"+left+" "+y(count(best[0]))];
      for(const r of field)if(r.rank>1&&best[r.rank-1]===r&&count(best[r.rank-2])!==count(r)){
        line.push("H"+x(r.rank)+"V"+y(count(r)));
      }
      line.push("H"+right);
      const path=svg("path",{d:line.join(""),class:"rimRecord"});
      tag=svg("circle",{r:7,class:"rimFocus"});
      gold=svg("rect",{x:-4,y:-4,width:8,height:8,class:"rimLead"});
      dot=svg("circle",{r:4,class:"rimHover"});
      plot.append(mark,boundary,path,gold,tag,dot);
      hover(null);
    }
    function show(limit,selected){
      if(!$("shortlist").open||!plot.clientWidth)return;
      if(plot.clientWidth!==w)layout();
      const crest=best[limit-1];
      tile.setAttribute("width",x(limit)-left+4);
      boundary.setAttribute("transform","translate("+x(limit)+" 0)");
      mark.setAttribute("d",trace.slice(0,limit).join(""));
      gold.setAttribute("transform","translate("+x(crest.rank)+" "+y(count(crest))+") rotate(45)");
      tag.setAttribute("visibility",selected.edits===2?"visible":"hidden");
      if(selected.edits===2)tag.setAttribute("transform","translate("+x(selected.rank)+" "+y(count(selected))+")");
    }
    function nearest(ev){
      const box=plot.getBoundingClientRect();
      let d=17*17,r=null;
      for(const [a,b,item] of points){
        const next=(ev.clientX-box.left-a)**2+(ev.clientY-box.top-b)**2;
        if(next<d){d=next;r=item;}
      }
      return r;
    }
    function hover(r){
      if(!dot)return;
      dot.setAttribute("visibility",r?"visible":"hidden");
      if(r)dot.setAttribute("transform","translate("+x(r.rank)+" "+y(count(r))+")");
      tell("rimPointer",r?desc(r):"Pick a dot or enter a rank below.");
    }
    plot.onpointermove=e=>hover(nearest(e));
    plot.onpointerleave=()=>hover(null);
    plot.onclick=e=>{const r=nearest(e);if(r){pick(r);hover(null);}};
    return show;
  }
  function mount(study,pick,save){
    const {field,best,nominees}=study,limit=$("rimLimit"),rank=$("rimRank");
    const draw=chart(study,pick);
    const names={learned:"Learned",search:"Original search",matched:"Matched work",full:"Full search"};
    const panel=$("shortlist");
    let selected=study.ref;
    function measure(){
      const k=Number(limit.value),leader=best[k-1],n=count(leader);
      tell("rimSize",k.toLocaleString("en-US"));
      tell("rimRecord",n+" / 128");
      tell("rimLeader","Inspect #"+leader.rank);
      tell("rimLegend",n===85?"Best in the full survey.":(85-n)+" fewer than the full survey.");
      for(const b of document.querySelectorAll("[data-rim-size]"))b.setAttribute("aria-pressed",String(k===Number(b.dataset.rimSize)));
      draw(k,selected);
    }
    function select(r){
      selected=r;
      const {word,edits,label,ratios,shared,gain,loss}=r;
      tell("rimName",names[label]??["Uniform","One change","Two changes"][edits]);
      tell("rimWord",word);
      tell("rimRanks",edits?"#"+r.rank+" → #"+r.final:"Unranked");
      tell("rimClass",["Reference gear","of 48 single changes","of 1,080 double changes"][edits]);
      tell("rimBefore",metric(r,"20fs").good);tell("rimAfter",count(r));
      tell("rimFive",metric(r,"5fs").good);tell("rimFine",metric(r,"1.25fs").good);
      tell("rimGain",edits?gain+" gained · "+loss+" lost vs Uniform":"Uniform is the reference.");
      const delta=({change:v})=>(v>0?"+":v<0?"−":"")+Math.abs(v).toFixed(5);
      tell("rimEffect",edits?"On "+shared+" shared starts, the fraction of input converted to uniform work changed by "+
        delta(ratios[0])+" and "+delta(ratios[1])+" percentage points at 5 and 1.25 fs.":"Uniform passed all five brakes on 78 of the same starts at both finer settings.");
      rank.value=edits===2?r.rank:"";
      for(const b of document.querySelectorAll("[data-rim-entry]"))b.setAttribute("aria-pressed",String(label===b.dataset.rimEntry));
      measure();
    }
    const choose=()=>{if(rank.reportValidity())pick(field[rank.valueAsNumber-1]);};
    rank.onkeydown=e=>{if(e.key==="Enter"){e.preventDefault();choose();}};
    $("rimGo").onclick=choose;
    $("rimLeader").onclick=()=>pick(best[limit.value-1]);
    for(const b of document.querySelectorAll("[data-rim-size]")){
      b.onclick=()=>{limit.value=b.dataset.rimSize;measure();};
    }
    for(const b of document.querySelectorAll("[data-rim-entry]"))b.onclick=()=>pick(nominees[b.dataset.rimEntry]);
    $("rimCsv").onclick=()=>save("two-cuts-shortlist",rows(study));
    $("rimInspect").onclick=()=>{
      pick(selected);
      $("jump").focus({preventScroll:true});$("bench").scrollIntoView({block:"start"});
    };
    panel.ontoggle=measure;limit.oninput=measure;
    new ResizeObserver(measure).observe($("rimPlot"));
    function open(k){
      panel.open=true;
      limit.value=k;
      pick(field[k-1]);
      measure();
      panel.scrollIntoView({block:"start"});
    }
    return {select,open};
  }
  return {load,mount,rows,efficiency};
})();
