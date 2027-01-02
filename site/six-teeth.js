/* Six Teeth. All displayed scores come from the measured wheels on this page. */
(() => {
  "use strict";
  const $=k=>document.getElementById(k);
  const tell=(k,v)=>{$(k).textContent=v;};
  const make=(tag,v="",cls="")=>{const node=document.createElement(tag);node.textContent=v;node.className=cls;return node;};
  const press=(node,b)=>node.setAttribute("aria-pressed",String(b));
  const name=(node,v)=>node.setAttribute("aria-label",v);
  const help=(node,v)=>{name(node,v);node.title=v;};
  const signed=(v,n=0)=>(v<0?"−":v>0?"+":"")+Math.abs(v).toFixed(n);
  const fmt=(v,n=5)=>v.toFixed(n);
  const noun=(n,a,b=a+"s")=>n+" "+(n===1?a:b);
  const columns=["kept","gain","loss","fail"];
  const shown={kept:"Kept",gain:"Gained",loss:"Lost",fail:"Neither"};
  const describe=i=>(i&4?"Torque":"Speed")+" · "+(i&2?"rest":"rolling")+" · "+(i&1?"reverse":"forward");
  const short=w=>w.slice(0,4)+" "+w.slice(4,8)+" "+w.slice(8,12)+" "+w.slice(12);
  let data,camera,group,key="league",bits=0,opening=0,motor=0,order=0,focus=0,mode="robust",original=false;
  const active=()=>data.scores[group.wheels[bits]];
  const goal=()=>data.scores[group.full];
  const setting=()=>data.scores[original?group.full:group.wheels[bits]];
  const context=()=>[key,bits,opening,motor,focus,order].join("-");
  const jump=(id,control)=>{
    $(id).scrollIntoView({block:"start"});
    if(control)$(control).focus({preventScroll:true});
  };
  const updateLink=()=>{$("permalink").setAttribute("href","#gear-"+context());};
  const pair=()=>[group.sites[focus],group.sites[(focus+1)%group.sites.length]];
  const category=(a,b)=>a?(b?"kept":"gain"):(b?"loss":"fail");
  const outcome=i=>category(active().records[i].ok,goal().records[i].ok);
  const classes=(id,value)=>{$(id).className=value>0?"up":value<0?"down":"";};
  const option=(id,text,value)=>$(id).append(new Option(text,String(value)));
  function download(name,kind,value){
    const blob=typeof value==="string"?new Blob([value],{type:kind}):value;
    const a=document.createElement("a");
    a.download=name;a.href=URL.createObjectURL(blob);
    document.body.append(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(a.href),15000);
  }
  function csv(name,rows){
    // Only internal method IDs, numeric values and measured drawings appear.
    const text=rows.map(row=>row.join(",")).join("\r\n")+"\r\n";
    download(name+".csv","text/csv;charset=utf-8",text);
  }


  function arrows(button,i,items,prefix){
    button.onkeydown=e=>{
      if(e.shiftKey||e.altKey||e.metaKey||e.ctrlKey)return;
      const next={Home:0,End:items-1,ArrowLeft:i-1,ArrowRight:i+1}[e.key];
      if(next===undefined)return;
      e.preventDefault();
      if(next>=0&&next<items)$(prefix+next).focus();
    };
  }
  function gear(home=false,view=null){
    const drawing=Array.from(setting().w),[x,y]=pair(),code=drawing[x]+drawing[y];
    drawing[x]="X";drawing[y]="Y";
    const id="six-"+key+"-"+(original?group.end:bits)+"-sites-"+x+"-"+y;
    camera.show({id,drawing:drawing.join("")},code,opening,home,view);
    press($("showNow"),!original);press($("showFull"),original);
    tell("notice",(original?"Finalist":"Yours")+" · "+short(setting().w)+" · X at "+x+" / Y at "+y);
    updateLink();
  }
  function grades(){
    const a=active(),b=goal(),changes=group.step(group.end,bits);
    tell("keptCount",a.size+" of "+group.sites.length+" edits");
    tell("passTotal",a.robust+" / 128");
    tell("credit",fmt(a.score,6));
    tell("difference",signed(changes.robust)+" vs finalist");
    tell("gap",signed(changes.credit/data.unit,6)+" vs finalist");
    classes("difference",changes.robust);classes("gap",changes.credit);
    const count=changes.loss,kept=!count,credit=changes.credit>=0,full=bits===group.end;
    const text=full?"This is the finalist. Try switching off one edit.":
      kept&&credit?"Simpler. All "+b.robust+" successful starts survive and the score holds.":
      kept?"All successful starts survive. The score fell.":
      noun(count,"previous pass","previous passes")+" lost. "+(credit?"The score holds.":"The score also fell.");
    tell("reason",text);
    $("reason").className=full?"":kept&&credit?"up":"down";
    $("restore").disabled=full;
    for(const [j,site] of group.sites.entries()){
      const b=$("toggle"+j),on=Boolean(bits&(1<<j));
      b.lastChild.textContent=on?"Cut "+group.full[site]:"Cut 0";
      press(b,on);
      help(b,"Site "+site+", cut "+a.w[site]+". "+(on?"Restore cut 0":"Apply cut "+group.full[site]));
      b.className=j===focus?"current":"";
    }
    press($("best"),group.result.best===a.w);
    press($("uniform"),bits===0);
    press($("simple"),group.result.chosen===a.w);
  }
  function map(){
    const counts={kept:0,gain:0,loss:0,fail:0};
    for(let j=0;j<16;j++){
      const b=$("column"+j);
      const cells=Array.from({length:8},(_,m)=>outcome(j*8+m));
      const n=k=>cells.filter(v=>v===k).length;
      for(const [m,k] of cells.entries()){
        counts[k]++;
        const v=b.children[m];v.className="flag "+k;
        v.textContent=({kept:"",gain:"+",loss:"−",fail:""})[k];
        v.title=describe(m)+" · "+shown[k];
      }
      press(b,j===opening);
      help(b,"Opening "+j+". "+columns.map(k=>shown[k]+" "+n(k)).join(", ")+".");
    }
    $("key").replaceChildren(...columns.map(k=>{
      const label=make("span");label.append(make("i","","flag "+k),shown[k]+" "+counts[k]);return label;
    }));
  }
  function detail(){
    const idx=opening*8+motor,k=outcome(idx),a=active(),b=goal(),left=a.records[idx],right=b.records[idx];
    $("position").value=String(opening);$("motor").value=String(motor);
    tell("startTitle","Start "+idx+" · "+describe(motor));
    const box=$("loads");
    const row=(label,values,mark="")=>{
      const line=make("div","",mark);
      line.append(make("span",label),...values);box.append(line);
    };
    box.replaceChildren();
    row("Brake",data.loads.map(v=>make("span",v)),"top");
    for(const [tag,record] of [["Yours",left],["Finalist",right]]){
      for(const [i,r] of record.readings.entries()){
        row(tag+" · "+data.steps[i].replace("fs"," fs"),r.passed.map((ok,j)=>{
          const cell=make("span",ok?"✓":"×",ok?"ok":"miss");
          help(cell,(ok?"Pass":"Failure")+" at "+data.loads[j]+" pN nm");
          return cell;
        }));
      }
    }
    const words={kept:"Both gears pass this start",fail:"Neither gear passes",gain:"A new start passes",loss:"A successful start is lost"};
    tell("startStatus",words[k]);
    const total=r=>fmt(r.credit/2000000,6);
    tell("sameState","Your credit is "+total(left)+" for this start. The finalist earns "+total(right)+".");
    const earned=r=>r.readings.map(z=>z.ok?fmt(z.uniform/1000000,4)+" of "+fmt(z.input/1000000,4)+" eV":"no credit").join(" and ");
    tell("energy","Your useful work relative to input at 5 and 1.25 fs is "+earned(left)+", respectively.");
  }
  function start(j,k){
    opening=j;motor=k;
    map();detail();gear();
  }
  function contributions(){
    const {sites,nonadditive,overall}=group.result,work=mode==="credit";
    const show=(v,avg=false)=>work?signed(v/data.unit,6):signed(v,avg?2:0);
    press($("showStarts"),!work);press($("showScore"),work);
    const max=Math.max(1,...sites.flatMap(s=>s.ranges[mode].map(Math.abs)));
    tell("barTitle","Mean over "+noun(group.paths.length,"order"));
    for(const [j,record] of sites.entries()){
      const v=record.sums[mode]/record.orders,[low,high]=record.ranges[mode];
      const row=$("bar"+j),chart=row.children[1];
      const x=val=>50+48*val/max;
      const shape=(a,b,cls)=>{
        const mark=make("i","",cls);
        mark.style.left=x(a)+"%";mark.style.width=(x(b)-x(a))+"%";return mark;
      };
      chart.replaceChildren(shape(low,high,"bounds"),shape(Math.min(0,v),Math.max(0,v),v<0?"neg":"pos"));
      row.lastChild.textContent=show(v,true);
      help(row,"Site "+record.site+". Mean "+show(v,true)+". Range "+show(low)+" to "+show(high)+".");
      press(row,j===focus);
    }
    const item=sites[focus],mean=item.sums[mode]/item.orders;
    tell("effectTitle","Adding the edit at site "+item.site);
    const facts=[["First edit",show(item.alone[mode])],["Last edit",show(item.last[mode])],
      ["Mean",show(mean,true)],["Range",item.ranges[mode].map(v=>show(v)).join(" to ")]];
    $("cases").replaceChildren(...facts.map(([k,v])=>{
      const line=make("div");line.append(make("span",k),make("strong",v));return line;
    }));
    const alone=overall[mode]-nonadditive[mode];
    tell("residue","Made separately, the edits add up to "+show(alone)+(work?" in work score":" starts")+
      ". Together they give "+show(overall[mode])+".");
  }
  function route(){
    const current=group.paths[order],r=group.result.paths;
    const boxes=$("trail");
    $("sequence").value=String(order);
    $("previous").disabled=order===0;
    $("next").disabled=order+1===group.paths.length;
    tell("orderLabel",String(order+1)+" / "+group.paths.length);
    boxes.replaceChildren();
    const row=(values,b=null)=>{
      const block=make(b===null?"div":"button","","stepRow");
      if(b!==null){
        block.onclick=()=>{
          const j=current.order[Math.max(0,b-1)];
          choose(current.sequence[b],group.sites.indexOf(j),true);
        };
        const word=group.wheels[current.sequence[b]];
        block.id="stage"+b;
        name(block,values[0]+", "+word+", "+values[1]+" passing, "+values[2]+" lost, score "+values[3]);
        press(block,current.sequence[b]===bits);
      }
      block.append(...values.map((v,k)=>make("span",v,b&&k===2&&Number(v)>0?"down":"")));
      boxes.append(block);
    };
    row(["Action","Pass","Lost","Score"]);
    current.sequence.forEach((code,i)=>{
      const grade=data.scores[group.wheels[code]];
      row([i?"Add "+current.order[i-1]:"Uniform",grade.robust,i?current.moves[i-1].loss:"–",fmt(grade.score,6)],i);
    });
    tell("steady",r.matched.count+" of "+r.orders+" orders "+(r.matched.count===1?"keeps":"keep")+" every pass without lowering the score");
    const first=current.moves.findIndex(v=>v.loss||v.credit<0);
    let message="Every move in this order keeps the earlier passes and at least maintains the work score.";
    if(first>=0){
      const m=current.moves[first];
      message="The first setback comes at site "+current.order[first]+". ";
      if(m.loss)message+="The edit loses "+noun(m.loss,"start")+" and adds "+m.gain+". ";
      if(m.credit<0)message+="The work score drops by "+fmt(-m.credit/data.unit,6)+".";
    }
    tell("walk",message.trim());
    tell("walkDetails","If a new start may replace a lost one, "+r.counts.count+" of "+r.orders+
      " orders "+(r.counts.count===1?"keeps":"keep")+" the count and score level or higher throughout.");
    const example=r.matched.example||r.counts.example;
    $("example").hidden=!example;
    if(example){
      $("example").firstChild.textContent=r.matched.example?"Try a pass-preserving order ":"Try an order that keeps the count ";
      $("example").onclick=()=>{order=group.paths.findIndex(p=>p.order.every((s,i)=>example[i]===s));route();};
    }
    updateLink();
  }
  function choose(code,site=focus,toTop=false){
    bits=code;focus=site;original=false;
    grades();map();gear();detail();contributions();
    group.paths[order].sequence.forEach((mask,i)=>press($("stage"+i),mask===bits));
    if(toTop)jump("edit","toggle"+site);
  }
  function entries(){
    const r=group.result;
    const enough=r.matched.length>0;
    const all=group.wheels.length,qualify=r.count_only.length;
    tell("coverage",all+" possible wheels");
    $("simple").disabled=!enough;
    $("simple").title=enough?"Keep every successful start and at least match the score":"No simpler gear meets both requirements";
    tell("answer",enough?noun(r.matched.length,"simpler wheel")+" out of "+(all-1)+" alternatives "+
      (r.matched.length===1?"meets":"meet")+" both requirements. The simplest has "+noun(data.scores[r.chosen].size,"edit")+".":
      "None of the "+(all-1)+" simpler alternatives keeps all "+goal().robust+" passes and matches or beats the finalist’s score.");
    tell("weak",noun(qualify,"alternative")+" "+(qualify===1?"matches":"match")+
      " or "+(qualify===1?"beats":"beat")+" the finalist on count and score. "+(qualify-r.matched.length)+
      (qualify-r.matched.length===1?" trades":" trade")+" at least one previous success for a new one.");
    $("teeth").style.setProperty("--steps",group.sites.length);
    $("teeth").replaceChildren();$("bars").replaceChildren();
    for(const [i,j] of group.sites.entries()){
      const b=make("button");b.id="toggle"+i;
      b.append(make("strong",String(j)),make("span"));
      arrows(b,i,group.sites.length,"toggle");
      b.onclick=()=>choose(bits^(1<<i),i);
      $("teeth").append(b);
      const bar=make("button");bar.id="bar"+i;
      bar.append(make("span","Site "+j),make("span","","effectLine"),make("span"));
      bar.onclick=()=>{focus=i;grades();contributions();gear();};
      $("bars").append(bar);
    }
    const menu=$("sequence");
    menu.replaceChildren();
    const items=document.createDocumentFragment();
    group.paths.forEach((p,i)=>items.append(new Option(p.order.join(" › "),String(i))));
    menu.append(items);
  }
  function loadFamily(k,params=null,home=true){
    key=k;group=data.families[key];$("family").value=key;
    [bits,opening,motor,focus,order]=params||[group.end,0,0,0,0];
    original=false;
    entries();route();grades();map();detail();contributions();gear(home,0);
  }
  function fromLink(){
    const match=location.hash.match(/^#gear-([a-z]+)-(\d{1,2})-(\d{1,2})-(\d)-(\d)-(\d{1,3})$/);
    if(!match||!data.names.includes(match[1]))return false;
    const g=data.families[match[1]],args=match.slice(2).map(Number);
    if(args.some((v,i)=>v>=[g.end+1,16,8,g.sites.length,g.paths.length][i]))return false;
    loadFamily(match[1],args);
    return true;
  }
  function dumpWheels(){
    const rows=[["role","subset","wheel","edits","passed","work_credit","score_divisor","gain","loss",
      "fewest","matched","count_only_test","passes_5fs","passes_1.25fs"]];
    for(const role of data.names){
      const g=data.families[role],r=g.result;
      g.wheels.forEach((word,i)=>{
        const v=data.scores[word],d=g.step(g.end,i);
        rows.push([role,i,"rim-"+word,v.size,v.robust,v.credit,data.unit,d.gain,d.loss,
          Number(r.chosen===word),Number(r.matched.includes(word)),Number(r.count_only.includes(word)),
          ...data.steps.map(step=>v.single[step].robust)]);
      });
    }
    csv("six-teeth-wheels",rows);
  }
  function dumpStarts(){
    const rows=[["role","gear","wheel","start","opening","motor","motion","step",...data.loads.map(v=>"pass_"+v),
      "input_microeV","work_microeV","useful_microeV","step_credit","joint_pass","joint_credit"]];
    for(const [label,gear] of [["selected",active()],["full",goal()]]){
      gear.records.forEach((record,j)=>record.readings.forEach((r,i)=>{
        rows.push([key,label,"rim-"+gear.w,j,j>>3,j&4?"torque":"speed",window.cutCredit.motion[j&3],
          data.steps[i],...r.passed.map(Number),r.input??"",r.work??"",r.uniform??"",r.credit,Number(record.ok),record.credit]);
      }));
    }
    csv("six-teeth-"+key+"-"+bits+"-starts",rows);
  }
  function dumpPaths(){
    const rows=[["role","order_index","move","site","wheel","gain","loss","change_in_passes","change_in_credit",
      "score_divisor","path_retains_count_and_credit","path_retains_starts_and_credit"]];
    group.paths.forEach((path,i)=>{
      path.moves.forEach((m,j)=>rows.push([key,i,j+1,path.order[j],"rim-"+group.wheels[path.sequence[j+1]],
        m.gain,m.loss,m.robust,m.credit,data.unit,Number(path.counts),Number(path.matched)]));
    });
    csv("six-teeth-"+key+"-orders",rows);
  }
  function init(){
    data=window.toothEffects(window.toothRecords);
    $("workshop").hidden=false;
    camera=window.toothCamera(window.nanoBlanks,download,"Six Teeth");
    for(const k of data.names)option("family",data.labels[k],k);
    for(let j=0;j<16;j++){
      option("position",j,j);
      const b=make("button");
      b.id="column"+j;
      for(let i=0;i<8;i++)b.append(make("span"));
      b.append(make("span",String(j)));
      b.onclick=()=>start(j,motor);
      arrows(b,j,16,"column");$("map").append(b);
    }
    for(let m=0;m<8;m++)option("motor",describe(m),m);
    $("family").onchange=()=>loadFamily($("family").value);
    $("showNow").onclick=()=>{original=false;gear();};
    $("showFull").onclick=()=>{original=true;gear();};
    $("restore").onclick=()=>choose(group.end);
    $("uniform").onclick=()=>choose(0);
    $("simple").onclick=()=>choose(group.wheels.indexOf(group.result.chosen));
    $("best").onclick=()=>choose(group.wheels.indexOf(group.result.best));
    $("motor").onchange=()=>start(opening,Number($("motor").value));
    $("position").onchange=()=>start(Number($("position").value),motor);
    $("inspect").onclick=()=>{original=false;gear(true,3);jump("wheel","wheel");};
    $("showScore").onclick=()=>{mode="credit";contributions();};
    $("showStarts").onclick=()=>{mode="robust";contributions();};
    $("without").onclick=()=>choose(group.end^(1<<focus),focus,true);
    $("previous").onclick=()=>{order--;route();};
    $("next").onclick=()=>{order++;route();};
    $("sequence").onchange=()=>{order=Number($("sequence").value);route();};
    $("allCsv").onclick=dumpWheels;
    $("launchCsv").onclick=dumpStarts;
    $("pathCsv").onclick=dumpPaths;
    window.addEventListener("hashchange",()=>{if(fromLink())jump("edit");});
    if(!fromLink())loadFamily("league");
  }
  try{init();}
  catch(error){
    $("workshop").hidden=true;$("problem").hidden=false;
    tell("problem","Could not verify the measured wheels. Extract the full gallery and open this page again.");
    console.error(error);
  }
})();
