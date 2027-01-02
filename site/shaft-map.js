/* All outcomes, flags and measurements come from the published simulation records. */
(() => {
  "use strict";
  const board=window.nanoShaftMap;
  const $=id=>document.getElementById(id);
  const element=(kind,label,style)=>{
    const item=document.createElement(kind);
    if(label!=null)item.textContent=label;
    if(style)item.className=style;
    return item;
  };
  const names=["Parent","Split"], periods=["First","Second","Third"];
  const config=[
    ["80.25 Å","Closer"],["80.50 Å","Center"],["80.75 Å","Farther"],["80.50 Å","Full torque"]
  ];
  const legend={
    both:["✓","Both pass"],gain:["+","Split only"],loss:["−","Parent only"],none:["×","Both miss"]
  };
  const metrics=[
    {unit:"% of target",factor:100,places:3,domain:[85,100],line:90,code:"settled",rule:"90–110% of target in the last half"},
    {unit:"peak nN",factor:1,places:2,domain:[0,12.5],line:8,code:"support",rule:"At most 8 nN"},
    {unit:"distance ÷ pair width",factor:1,places:4,domain:[.64,.74],line:.68,code:"clearance",rule:"At least 0.68 times the pair width"},
    {unit:"brake work in eV",factor:1,places:3,domain:[0,42],line:null,code:null,rule:"Measured even if the launch misses"}
  ];
  const faults={settled:"late speed",support:"support force",clearance:"clearance",ratio:"gear ratio",
    throughput:"mean speed",phase:"phase",energy:"energy balance",supply:"motor supply",completed:"continuation"};
  if(!board||board.version!==1||board.cases.length!==32||board.wheels[1]!==window.nanoSplitGrades.selected){
    throw new Error("This copy of the shaft comparison is incomplete.");
  }
  const cases=board.cases, n=board.steps.length;
  const direction=item=>item.sign==="cold_reverse"?"Reverse":"Forward";
  const words=step=>step.replace("fs"," fs");
  const panel=$("mountRule");
  const rules=[{text:n===3?"All three steps":"Both steps",indices:board.steps.map((_,i)=>i)}];
  if(n===3)rules.push({text:"5 and 1.25 fs",indices:[0,1]},{text:"1.25 and 0.625 fs",indices:[1,2]});
  board.steps.forEach((t,i)=>rules.push({text:words(t)+" only",indices:[i]}));
  rules.forEach((v,i)=>panel.add(new Option(v.text,String(i))));
  const qualify=(arm,i,indices)=>indices.every(k=>arm[i][k][0]);
  const accepts=(item,i,grid)=>item.conditions.slice(0,3).every(arm=>qualify(arm,i,grid));
  const result=(item,grid)=>[0,1].map(i=>accepts(item,i,grid));
  const hits=pair=>pair[1]?(pair[0]?"both":"gain"):(pair[0]?"loss":"none");
  const views=[],arms=[],switches=[];
  let active=16,chosen=2;
  for(const [id,[glyph,explain]] of Object.entries(legend)){
    const item=element("span"),icon=element("b",glyph);
    icon.dataset.hit=id; icon.setAttribute("aria-hidden","true");
    item.append(icon,explain); $("mountLegend").append(item);
  }
  cases.forEach((item,j)=>{
    if(item.opening!==j%16||direction(item)!==(j>=16?"Reverse":"Forward"))throw new Error("Changed launch order");
    const owner=$("mountKeys");
    if(!item.opening){
      owner.append(element("div",direction(item)+" · Opening","shaftDirection"));
      const line=element("div",null,"shaftCells");
      line.setAttribute("role","group"); line.setAttribute("aria-label",direction(item)+" starts");
      owner.append(line);
    }
    const button=element("button",item.opening);
    button.type="button";button.append(element("span"));
    button.onclick=()=>pick(j,chosen);
    button.onkeydown=event=>{
      const delta={ArrowLeft:-1,ArrowRight:1,ArrowUp:-8,ArrowDown:8}[event.key];
      if(!delta)return;
      event.preventDefault();
      const i=(j+delta+32)%32;
      views[i].focus();views[i].click();
    };
    views.push(button);owner.lastElementChild.append(button);
    item.conditions.forEach((arm,a)=>arm.forEach((list,i)=>{
      if(list.some(r=>r[0]!==list[0][0])&&!switches.some(([x,y])=>x===j&&y===a))switches.push([j,a,i]);
    }));
  });
  config.forEach(([distance,profile],a)=>{
    const button=element("button",distance);
    button.type="button";button.append(element("span",profile));
    button.onclick=()=>pick(active,a);
    arms.push(button);$("mountArms").append(button);
  });

  function map(){
    const grid=rules[Number(panel.value)].indices;
    const count=[0,0];
    let gain=0,loss=0;
    cases.forEach((item,j)=>{
      const pair=result(item,grid),key=hits(pair);
      pair.forEach((ok,i)=>{if(ok)count[i]++;});
      if(key==="gain")gain++;
      if(key==="loss")loss++;
      const button=views[j],word=direction(item)+" "+item.opening+" · "+legend[key][1];
      button.dataset.hit=key;button.title=word;
      button.setAttribute("aria-label",word);
      button.lastElementChild.textContent=legend[key][0];
    });
    const expected=grid.length===n?board.combined:(grid.join()==="0,1"?board.earlier:null);
    if(expected&&count.some((v,i)=>expected[i]!==v))throw new Error("Changed start counts");
    $("mountTally").replaceChildren(element("strong",count[1]+" of 32")," for the split wheel and ",element("strong",count[0]+" of 32")," for the parent.");
    $("mountDiff").textContent="The split wheel gained "+gain+" and lost "+loss+
      ". Choose a number for the interval measurements at each spacing.";
    $("mountNext").hidden=!switches.length;
  }

  function pick(j,arm){
    active=j;chosen=arm;
    views.forEach((node,x)=>node.setAttribute("aria-pressed",String(active===x)));
    arms.forEach((node,k)=>node.setAttribute("aria-pressed",String(arm===k)));
    inspect();
  }

  function inspect(){
    const item=cases[active], list=item.conditions[chosen];
    const k=Number($("mountMetric").value), metric=metrics[k];
    $("mountCase").textContent="Opening "+item.opening+" · "+direction(item).toLowerCase();
    const available=list[0].length;
    const labels=list.map((seq,i)=>{
      const good=seq.filter(r=>r[0]).length;
      return names[i]+" "+good+"/"+available;
    });
    $("mountLabel").textContent=config[chosen][0]+(chosen===3?" · Full torque":" · Feedback")+
      ". Steps passed by each wheel. "+labels.join(", ")+".";
    $("mountScale").textContent=metric.rule;
    const table=element("table"),head=element("thead"),row=element("tr");
    const entries=list.flat(1).flatMap(a=>a[2]).map(v=>v[k]*metric.factor);
    const digits=k===2?2:0;
    const low=Math.min(metric.domain[0],...entries),high=Math.max(metric.domain[1],...entries);
    const pct=x=>100*(x-low)/(high-low)+"%";
    const legend="Each interval lasts 672 ps. "+metric.unit.charAt(0).toUpperCase()+metric.unit.slice(1)+
      " · "+low.toFixed(digits)+"–"+high.toFixed(k===1?1:digits)+(metric.line==null?".":". Marks show the limit.");
    table.append(element("caption",legend));
    for(const title of ["Wheel",...periods,"Start"]){
      const h=element("th",title);h.scope="col";row.append(h);
    }
    head.append(row);table.append(head);
    const reasons=new Map();
    list.forEach((sequence,i)=>{
      const group=element("tbody");
      for(const [index,r] of sequence.entries()){
        const [passed,,windows]=r;
        const line=element("tr"),label=element("th");
        label.scope="row";
        if(!index)line.dataset.new="";
        line.dataset.wheel=names[i];line.dataset.step=board.steps[index];
        label.append(element("span",names[i],"shaftName"),element("span",words(board.steps[index]),"shaftStep"));
        line.append(label);
        for(let h=0;h<3;h++){
          const interval=windows[h];
          if(!interval){line.append(element("td","—"));continue;}
          for(const code of interval[4]){
            const name=names[i]+" · "+words(board.steps[index]);
            if(!reasons.has(code))reasons.set(code,new Set());
            reasons.get(code).add(name);
          }
          const value=interval[k]*metric.factor;
          const cell=element("td"),bar=element("span",null,"shaftRail");
          const violated=metric.code&&interval[4].includes(metric.code);
          if(violated)cell.dataset.pass="false";
          cell.title=String(value)+" "+metric.unit;
          cell.setAttribute("aria-label",periods[h]+" "+value.toFixed(metric.places)+" "+metric.unit+(violated?", limit missed":""));
          bar.setAttribute("aria-hidden","true");
          if(metric.line!=null){
            const tick=element("em");tick.style.setProperty("--mark",pct(metric.line));bar.append(tick);
          }
          const dot=element("i");dot.style.setProperty("--mark",pct(value));bar.append(dot);
          cell.append(element("span",value.toFixed(metric.places),"shaftNumber"),bar);line.append(cell);
        }
        const verdict=element("td",passed?"Pass":"Miss");
        verdict.dataset.pass=String(passed);line.append(verdict);group.append(line);
      }
      table.append(group);
    });
    $("mountChart").replaceChildren(table);
    const out=$("mountInfo");out.replaceChildren();
    for(const [code,who] of reasons){
      const cap=faults[code]||code;
      out.append(element("strong",cap.charAt(0).toUpperCase()+cap.slice(1)+" missed. ","shaftFault"),[...who].join(", ")+". ");
    }
    if(!reasons.size)out.append("Both wheels cleared every limit on the measured steps. ");
    out.append(chosen===3?"The full-torque control was measured at 5 and 1.25 fs only.":"The table shows each step separately. The map uses the selected rule.");
  }

  panel.onchange=map;$("mountMetric").onchange=inspect;
  $("mountNext").onclick=()=>{
    const current=switches.findIndex(([j,a])=>active===j&&chosen===a);
    const [j,a]=switches[(current+1)%switches.length];
    $("mountMetric").value="0";pick(j,a);
  };
  $("mountSave").onclick=()=>{
    const lines=["drawing,opening,direction,span_A,profile,step_fs,interval,late_speed_fraction,peak_nN,min_r_over_sigma,brake_work_eV,failures,start_pass,credit_eV"];
    cases.forEach(item=>item.conditions.forEach((arm,a)=>arm.forEach((steps,i)=>{
      steps.forEach(([passed,credit,v],g)=>v.forEach(([speed,load,ratio,work,reasons],t)=>{
        lines.push([board.wheels[i],item.opening,item.sign,config[a][0].split(" ")[0],a===3?"step":"every2",board.steps[g].slice(0,-2),t+1,speed,load,ratio,work,reasons.join("|"),Number(passed),credit].join(","));
      }));
    })));
    if(lines.length!==board.intervals+1)throw new Error("Changed reading count");
    const a=element("a");a.href=URL.createObjectURL(new Blob([lines.join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"}));
    a.download="split-wheel-intervals.csv";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1800);
    $("mountStatus").textContent=board.intervals+" intervals exported.";
  };
  map();pick(active,chosen);
})();
