/* Offline eight-move viewer. The traces, atom recipe and scores stay local. */
(() => {
  "use strict";
  const $=k=>document.getElementById(k);
  const tell=(k,v)=>{$(k).textContent=v;};
  const make=(tag,v="",cls="")=>{const n=document.createElement(tag);n.textContent=v;n.className=cls;return n;};
  const named=(node,text)=>node.setAttribute("aria-label",text);
  const press=(button,on)=>button.setAttribute("aria-pressed",String(on));
  const fmt=(v,n=4)=>v.toFixed(n);
  const signed=(v,n=4)=>(v>0?"+":v<0?"−":"")+fmt(Math.abs(v),n);
  const badge=s=>make("span",s.toUpperCase(),"badge "+s);
  const points=(q,divisor)=>q.valid?fmt(q.credit/divisor):"Failed";
  const rate=(value,divisor)=>fmt(value/divisor,6);
  const definition={
    league:"Self-play continued training against changing inspectors.",
    fixed:"Fixed opponent continued training against the original supervised inspector.",
    supervised:"Supervised learned from measured answers in the practice set.",
    base:"Frozen GPT-OSS uses the original model with no fitted adapter.",
    simultaneous:"Independent moves uses the self-play player with the initial wheel for every decision.",
    local:"Local rule scores the three-tooth patterns around the completed rim.",
    position:"Position rule picks by site numbers alone.",
    constant:"Always 00 installs the best constant pair from the practice set."
  };
  let data,camera,match;
  let index=0,step=1,view="a",opening=0;
  const role=x=>$(x).value;
  const name=x=>data.labels[role(x)];
  const path=x=>data.boards[role(x)][index];
  const at=(x,t)=>path(x)[t];
  const active=x=>at(x,step);
  const last=x=>at(x,8);
  const start=()=>at("a",0);
  const traceId=i=>String(i).padStart(3,"0");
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

  function exportWheel(){
    const rows=[["index","policy","step","drawing","question","x_site","y_site","x_cut","y_cut",
      "balanced","changed_at_move","coarse_credit","coarse_divisor","coarse_passes","fine_credit","fine_divisor","joint_passes","joint_mask_hex"]];
    for(const key of data.arms){
      for(const [j,r] of data.boards[key][index].entries()){
        rows.push([index,key,j,"rim-"+r.word,r.question||"",...(r.positions||["",""]),...(r.reply||["",""]),
          +r.quick.valid,r.changed||0,r.quick.credit,data.coarse,r.quick.count,
          j===0||j===8?r.fine.credit:"",j===0||j===8?data.joint:"",j===0||j===8?r.fine.count:"",
          j===0||j===8?"mask-"+r.fine.mask:""]);
      }
    }
    csv("wheel-"+traceId(index)+"-eight-moves",rows);
  }
  function exportAll(){
    const rows=[["index","policy","initial","terminal","balanced","joint_passes","joint_credit","divisor","score","joint_mask_hex"]];
    for(const i of data.cycles){
      const origin=data.boards.league[i][0];
      for(const key of ["initial",...data.arms]){
        const r=key==="initial"?origin:data.boards[key][i][8];
        rows.push([i,key,"rim-"+origin.word,"rim-"+r.word,+r.fine.valid,r.fine.count,r.fine.credit,
          data.joint,r.fine.credit/data.joint,"mask-"+r.fine.mask]);
      }
    }
    csv("eight-moves-final",rows);
  }
  function bindKeys(node,k,last,selector,cols=1){
    node.onkeydown=e=>{
      if(e.altKey||e.metaKey||e.ctrlKey||e.shiftKey)return;
      const next={ArrowLeft:k-1,ArrowRight:k+1,ArrowUp:k-cols,ArrowDown:k+cols,Home:0,End:last}[e.key];
      if(next===undefined)return;
      e.preventDefault();
      const other=$(selector+Math.max(0,Math.min(last,next)));
      other.focus();other.click();
    };
  }
  function gear(home=false){
    const side=view==="start"?"a":view;
    const k=view==="start"?0:step;
    const row=at(side,k),nameKey=k?role(side):"initial";
    const positions=data.order(index,Math.max(0,step-1));
    const cut=positions.map(i=>row.word[i]).join(""),ch=Array.from(row.word);
    ch[positions[0]]="X";ch[positions[1]]="Y";
    const id="rim-"+traceId(index)+"-"+nameKey+"-"+k;
    camera.show({id,drawing:ch.join("")},cut,opening,home);
    for(const [key,button] of [["a","showA"],["b","showB"],["start","showBefore"]])press($(button),view===key);
    const label=k?name(side)+" · Move "+k:"Initial wheel";
    tell("notice",label+" · "+row.word+(!row.quick.valid?" · Failed balance":""));
  }
  function ribbon(side,sites){
    const row=active(side),btn=$("belt"+side.toUpperCase());
    const digits=Array.from(row.word,(v,i)=>{
      const n=make("span",v);
      if(sites.includes(i))n.classList.add(sites[0]===i?"toothX":"toothY");
      if(v!==start().word[i])n.classList.add("altered");
      return n;
    });
    btn.replaceChildren(badge(side),...digits);
    named(btn,"View "+name(side)+", "+row.word);
    press(btn,view===side);
  }
  function svg(parent,tag,attrs){
    const v=document.createElementNS("http://www.w3.org/2000/svg",tag);
    for(const k in attrs)v.setAttribute(k,attrs[k]);
    parent.append(v);return v;
  }
  function drawChart(){
    const host=$("plot");
    const W=host.clientWidth,H=host.clientHeight;
    if(W<15||H<20)return;
    host.replaceChildren();
    const graph=svg(host,"svg",{viewBox:[0,0,W,H].join(" "),width:W,height:H});
    const values=["a","b"].map(s=>path(s).map(f=>f.quick.credit/data.coarse));
    const low=Math.max(0,Math.floor((Math.min(...values.flat())-.008)*40)/40);
    const high=Math.min(1,Math.ceil((Math.max(...values.flat())+.008)*40)/40);
    const x=i=>43+(W-58)*i/8,y=v=>10+(H-22)*(high-v)/(high-low);
    for(const rate of [low,(low+high)/2,high]){
      svg(graph,"line",{x1:x(0),x2:x(8),y1:y(rate),y2:y(rate),stroke:"#d7dbd9"});
      svg(graph,"text",{x:0,y:y(rate)+3.8,fill:"#526166","font-size":11}).textContent=fmt(rate,3);
    }
    svg(graph,"line",{x1:x(step),x2:x(step),y1:4,y2:H-4,stroke:"#636966","stroke-dasharray":"3 3"});
    [1,0].forEach(k=>{
      const line=values[k],color=k?"#aa3c1d":"#243ecd";
      svg(graph,"polyline",{points:line.map((v,i)=>[x(i),y(v)].join(",")).join(" "),fill:"none",
          stroke:color,"stroke-width":2.2,"stroke-linejoin":"round","stroke-dasharray":k?"6 3":"none"});
      line.forEach((v,i)=>{
        const r=(i===step?5:3)+(k?1:0);
        const p={fill:i===step?color:"#f9f9f4",stroke:color,"stroke-width":1.65};
        if(!k)svg(graph,"circle",{...p,cx:x(i),cy:y(v),r});
        else svg(graph,"rect",{...p,x:x(i)-r,y:y(v)-r,width:r*2,height:r*2});
      });
    });
  }
  function edits(home=false){
    tell("move",step?"Move "+step+" of 8":"Starting wheel");
    $("prev").disabled=step===0;$("next").disabled=step===8;
    const [x,y]=data.order(index,Math.max(0,step-1));
    const say=side=>side.toUpperCase()+" "+active(side).old+" → "+active(side).reply;
    tell("explain",step?"Sites "+x+" and "+y+"    ·    "+say("a")+"    ·    "+say("b"):
      "Both players start here. Sites "+x+" and "+y+" come first.");
    $("readout").replaceChildren();
    for(const side of ["a","b"]){
      ribbon(side,[x,y]);
      const z=active(side).quick;
      const box=make("div");
      box.append(badge(side),make("strong",points(z,data.coarse)),
                 make("span",z.valid?z.count+"/128":"Balance"));
      $("readout").append(box);
    }
    for(let i=0;i<=8;i++){
      for(const id of ["turn","axis"]){
        const b=$(id+i);
        press(b,step===i);
        b.classList.toggle("past",i<step);
        const info=s=>s.toUpperCase()+" "+points(at(s,i).quick,data.coarse);
        b.title=(i?"Move "+i:"Start")+" · "+info("a")+" · "+info("b");
        named(b,b.title);
      }
    }
    drawChart();gear(home);
  }
  function chooseStep(k){step=k;if(k&&view==="start")view="a";edits();}
  function classFor(j,m){
    const status=k=>data.success(last(k).fine.mask,8*j+m);
    return status("a")?(status("b")?"both":"a"):(status("b")?"b":"none");
  }
  function ordinal(j){
    return Array.from({length:8},(_,m)=>classFor(j,m));
  }
  const descriptors={both:"Both",a:"A only",b:"B only",none:"Neither"};
  function openingText(j){
    const v=ordinal(j),has=k=>v.filter(x=>x===k||x==="both").length;
    return "Opening "+j+" · A passed "+has("a")+" of 8 · B passed "+has("b")+" of 8";
  }
  function aim(j,refresh=true){
    opening=j;
    for(let i=0;i<16;i++)press($("at"+i),j===i);
    tell("selected",openingText(j));
    if(refresh){view=view==="start"?"a":view;step=8;edits();}
  }
  function finish(){
    const one=last("a").fine,two=last("b").fine;
    const text=one.credit===two.credit?"Same joint score.":(one.credit>two.credit?"A":"B")+
      " leads by "+fmt(Math.abs(one.credit-two.credit)/data.joint,5)+".";
    tell("outcome","Wheel "+traceId(index)+" · "+text);
    const board=$("board");
    board.replaceChildren();
    const columns=(cls,label,score,passes,changed)=>{
      const row=make("div","",cls);
      const left=make("span");
      if(cls==="a"||cls==="b")left.append(badge(cls));
      left.append(make("span",label));
      row.append(left,...[score,passes,changed].map(x=>make("span",x)));
      board.append(row);
    };
    columns("head","Designer","Score","Passes","Edits");
    const initial=start().word;
    for(const key of ["a","b","initial"]){
      const orig=key==="initial",item=orig?start():last(key);
      const changed=Array.from(item.word,(c,i)=>+(initial[i]!==c)).reduce((x,y)=>x+y,0);
      columns(key,orig?"Initial":name(key),points(item.fine,data.joint),item.fine.count+"/128",changed);
    }
    const colors={both:0,a:0,b:0,none:0};
    for(let j=0;j<16;j++){
      const button=$("at"+j),cells=ordinal(j);
      button.title=openingText(j);named(button,button.title);
      button.replaceChildren(make("span",String(j)),...cells.map((status,m)=>{
        colors[status]++;
        const cell=make("i","","kind "+status);
        const model=m<4?"Speed":"Torque";
        const state=["Moving forward","Moving in reverse","From rest forward","From rest in reverse"][m%4];
        cell.title=model+" · "+state+" · "+descriptors[status];
        return cell;
      }));
    }
    $("legend").replaceChildren(...Object.entries(colors).map(([key,count])=>{
      const entry=make("span",descriptors[key]+" "+count);
      entry.prepend(make("i","","kind "+key));
      return entry;
    }));
    aim(opening,false);
  }
  const detail=i=>"Wheel "+traceId(i)+" · A minus B "+signed(match.gaps[i]/data.joint,5);
  function navigate(k,home=false){
    const old=index;
    index=k;$("jump").value=String(k);
    $("back").disabled=!k;$("forward").disabled=k===119;
    press($("cell"+old),false);press($("cell"+index),true);
    $("cell"+old).tabIndex=-1;$("cell"+index).tabIndex=0;
    tell("mapCaption",detail(index)+" · Partition "+(1+Math.floor(index/8))+", start "+(index%8+1));
    edits(home);finish();
  }
  function go(index,final=false){
    if(final)step=8;
    navigate(index);
    const bar=document.querySelector(".controlStrip");
    bar.scrollIntoView({block:"start"});
    $("jump").focus({preventScroll:true});
  }
  function compare(home=false){
    const a=role("a"),b=role("b");
    match=data.compare(a,b);
    tell("summary","A wins "+match.wins+" · B wins "+match.losses+" · "+match.ties+" tied");
    tell("gap",signed(match.credit/(data.n*data.joint),6));
    const den=Math.max(1,...match.gaps.map(Math.abs));
    for(let i=0;i<120;i++){
      const btn=$("cell"+i);
      const gap=match.gaps[i];
      const alpha=.18+.78*Math.abs(gap)/den;
      btn.className=!gap?"neutral":gap>0?"gain":"loss";
      btn.style.setProperty("--strength",alpha);
      btn.title=detail(i);named(btn,btn.title);
    }
    const picks=[...data.arms,"initial"].sort((a,b)=>data.standings[b][0]-data.standings[a][0]);
    const ranking=$("ranking");
    ranking.replaceChildren();
    const head=make("div","","head");
    head.append(...["Designer","Score","Starts","Rims"].map(x=>make("span",x)));
    ranking.append(head);
    for(const key of picks){
      const row=make(key==="initial"?"div":"button");
      const [credit,count,unique,invalid]=data.standings[key];
      const tag=make("span",data.labels[key]);
      if(key===a||key===b)tag.prepend(badge(key===a?"a":"b"));
      row.append(tag,make("span",rate(credit,data.n*data.joint)),make("span",fmt(count/data.n,2)),make("span",String(unique)));
      row.title=data.labels[key]+" · "+invalid+" balance failures";
      if(key!=="initial"){
        named(row,"Show "+data.labels[key]+" as A · score "+rate(credit,data.n*data.joint));
        row.onclick=()=>{swap("a",key);view="a";go(index,true);};
      }
      ranking.append(row);
    }
    const list=$("shortcuts");
    list.replaceChildren();
    const add=(title,choice,focus)=>{
      const b=make("button",title);
      b.onclick=()=>{view=focus;go(choice,true);};
      list.append(b);
    };
    const positive=Math.max(...match.gaps),negative=Math.min(...match.gaps);
    if(positive>0)add("Largest A gain",match.gaps.indexOf(positive),"a");
    if(negative<0)add("Largest B gain",match.gaps.indexOf(negative),"b");
    const changed=data.cycles.find(i=>data.boards[a][i][8].word!==data.boards[b][i][8].word);
    if(changed!==undefined)add("First different rim",changed,"a");
    tell("definitions",definition[a]+" "+definition[b]);
    navigate(index,home);
  }
  let pair={a:"league",b:"local"};
  function swap(who,key){
    const peer=who==="a"?"b":"a";
    if(pair[peer]===key)pair[peer]=pair[who];
    pair[who]=key;
    for(const x of ["a","b"])$(x).value=pair[x];
    compare();
  }
  function init(){
    const raw=window.eightRecords;
    data=window.eightFrames(raw);
    if(raw.fixture){
      document.querySelector(".eyebrow").textContent="Synthetic fixture · layout test only";
    }
    $("workshop").hidden=false;
    camera=window.toothCamera(window.nanoBlanks,download,"Eight Moves");
    const main=data.primary;
    const [low,high]=main.integer_limits.map(v=>signed(v/(data.joint*120),6));
    tell("primary","Self-play minus the local rule averaged "+signed(main.credit/(data.joint*120),6)+
      ". Across 20,000 paired resamples the middle 95% ranged from "+low+" to "+high+
      ". Self-play "+(main.success?"met":"missed")+" the registered test for a win.");
    const nom=["league","local"].map(k=>data.labels[k]+(data.nominated[k].length?
      " selected wheel "+traceId(data.nominated[k][0]):" had no balanced finalist"));
    tell("shortlist",nom.join(". ")+". These selections used the final measurements. The blind score counts all 120 attempts.");
    $("jump").replaceChildren(...data.cycles.map(i=>new Option("Wheel "+traceId(i),i)));
    $("jump").onchange=e=>navigate(Number(e.target.value));$("back").onclick=()=>navigate(index-1);
    $("forward").onclick=()=>navigate(index+1);
    for(const x of ["a","b"]){
      $(x).replaceChildren(...data.arms.map(k=>new Option(data.labels[k],k)));
      $(x).value=pair[x];$(x).onchange=e=>swap(x,e.target.value);
      const show=()=>{view=x;gear();for(const s of ["a","b"])press($("belt"+s.toUpperCase()),x===s);};
      $("show"+x.toUpperCase()).onclick=show;$("belt"+x.toUpperCase()).onclick=show;
    }
    $("showBefore").onclick=()=>{view="start";gear();press($("beltA"),false);press($("beltB"),false);};
    $("toGear").onclick=()=>{aim(opening);camera.tool(3);$("wheel").scrollIntoView({block:"center"});$("wheel").focus({preventScroll:true});};
    $("trace").onclick=exportWheel;$("sheet").onclick=exportAll;
    $("prev").onclick=()=>chooseStep(step-1);$("next").onclick=()=>chooseStep(step+1);
    for(let i=0;i<=8;i++){
      for(const [id,host] of [["turn","timeline"],["axis","graphSteps"]]){
        const b=make("button",String(i));b.id=id+i;b.onclick=()=>chooseStep(i);bindKeys(b,i,8,id);
        if(id==="axis"){b.tabIndex=-1;b.style.left="calc("+(100*i/8)+"% + 43px - "+(58*i/8)+"px)";}$(host).append(b);
      }
    }
    $("plot").onclick=e=>{
      const rect=$("plot").getBoundingClientRect();
      chooseStep(Math.max(0,Math.min(8,Math.round(8*(e.clientX-rect.left-43)/(rect.width-58)))));
    };
    const jlist=Array.from({length:16},(_,j)=>j);
    $("numbers").append(make("span"),...jlist.map(n=>make("span",String(n))));
    for(const j of jlist){
      const b=make("button");b.id="at"+j;b.onclick=()=>aim(j);bindKeys(b,j,15,"at");$("openings").append(b);
    }
    for(let r=0;r<8;r++){
      for(let c=0;c<15;c++){
        const i=c*8+r;
        const btn=make("button");btn.id="cell"+i;
        btn.onclick=()=>go(i);
        btn.tabIndex=-1;
        btn.onfocus=()=>tell("mapCaption",detail(i));btn.onpointerenter=btn.onfocus;
        btn.onkeydown=e=>{
          const next={ArrowRight:i+8,ArrowLeft:i-8,ArrowDown:i+1,ArrowUp:i-1,Home:0,End:119}[e.key];
          if(next===undefined||e.altKey||e.ctrlKey||e.metaKey)return;
          e.preventDefault();
          if(next<0||next>=120||((e.key==="ArrowUp"||e.key==="ArrowDown")&&Math.floor(next/8)!==c))return;
          $("cell"+next).focus();
        };
        $("map").append(btn);
      }
    }
    $("map").onpointerleave=()=>tell("mapCaption",detail(index));
    compare(true);
    new ResizeObserver(drawChart).observe($("plot"));
  }
  try{init();}
  catch(error){
    $("workshop").hidden=true;$("problem").hidden=false;
    tell("problem","Unable to replay the moves. Extract the full gallery and open this page again.");
    console.error(error);
  }
})();
