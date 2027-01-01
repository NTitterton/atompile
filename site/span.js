/* Camera and selection state stay local. All measurements are frozen. */
(() => {
  "use strict";
  const $ = k => document.getElementById(k);
  const board=window.nanoBridges, data=window.nanoSupports, scene=window.nanoView;
  const viewIds=["whole","first","last"], levels=[24,20,16];
  const method=$("method");
  const fmt=(x,n=3)=>x==null ? "—" : x.toLocaleString("en-US",{minimumFractionDigits:n,maximumFractionDigits:n});
  const label=k=>k[0]+"–"+k[1]+" "+(k[2]==="+"?"+":"−");
  const methods=Array.from(method.options).map(o=>o.value);
  const titles=Object.fromEntries(Array.from(method.options,o=>[o.value,o.textContent]));
  const el=(t,x,cls="")=>{const n=document.createElement(t);n.textContent=x;n.className=cls;return n;};
  const pressed=(n,v)=>n.setAttribute("aria-pressed",String(v));
  const count=(r,k)=>r.tests.reduce((total,x)=>total+Number(x[k]),0);
  const pairs=[];
  for(let a=0;a<7;a++)for(let b=a+1;b<8;b++)pairs.push([a,b]);
  const home=[81.5,0,-5.75];
  let level=24, sign=0, key, model, stock, part, viewer, center=home;
  let mode=0, marks=true, spot=null, capture=false;
  const current=()=>board.ballots[String(level)];
  const path=i=>(i<6?data.cut:data.fill)[model.paths[i]];
  const pathName=i=>(i<6?"cut ":"bridge ")+model.paths[i];
  const high=(r,axis)=>r.pair_terms.reduce((k,val,j)=>Math.abs(val[axis])>Math.abs(r.pair_terms[k][axis])?j:k,0);
  const rows=k=>$(k).querySelectorAll("button");
  function tell(k,x){$(k).textContent=x;}
  function lamp(v){return v.passed?"Pass":!v.valid?"Unclear":!v.returned?"No return":v.force<20?"Low":"High";}
  function orbit() {
    const rim=new Set(part.groups[sign>>1]), z=part.z,xyz=part.xyz;
    const targets=mode===0?[]:mode===3?spot.flatMap(path):path(5+mode);
    center=targets.length?stock.centre(targets):home;
    const a=new Float32Array(7*z.length);
    for(let i=0;i<z.length;i++) {
      const j=i*7, hydrogen=z[i]===1;
      for(let c=0;c<3;c++)a[j+c]=xyz[i*3+c]+(home[c]-center[c]);
      a[j+3]=hydrogen ? .73 : .99;
      a.set(rim.has(i)?[.005,.56,.43]:part.highlight.has(i)?[.075,.2,.99]:
        hydrogen?[1,.68,.35]:[.97,.29,.085],j+4);
    }
    viewer.atoms=a;
    viewer.driverCount=0;
    viewer.pose(null);
    viewIds.forEach((k,i)=>pressed($(k),mode===i));
    pressed($("focus"),mode===3);
    $("focus").firstChild.textContent=mode===3?"See the whole wheel ":"Locate this pair ";
  }
  function lens(i) {
    mode=i;
    if(i===3) {
      const u=stock.centre(path(spot[0])),v=stock.centre(path(spot[1]));
      const d=Math.hypot(...u.map((x,j)=>x-v[j]));
      viewer.zoom=Math.max(1,Math.min(4,95/(d*1.65+16)));
      marks=true;pressed($("marks"),true);
    }else viewer.zoom=i===0?1:4;
    orbit();
  }
  function project(scale) {
    const node=$("wheel"), cnv=$("projection");
    const w=node.clientWidth,h=node.clientHeight;
    const unit=scale>10?2:10;
    tell("scale",unit===2?"2 Å":"1 nm");
    $("scale").style.setProperty("--length",scale*unit+"px");
    cnv.hidden=!marks;
    if(marks) {
      cnv.width=w*2;cnv.height=h*2;
      const ctx=cnv.getContext("2d");
      ctx.scale(2,2);
      const u=Math.cos(viewer.turn),v=Math.sin(viewer.turn),a=Math.cos(viewer.tilt),b=Math.sin(viewer.tilt);
      const style=getComputedStyle(node);
      const blue=style.getPropertyValue("--blue-deep"),paper=style.getPropertyValue("--paper"),ink=style.getPropertyValue("--ink");
      for(let j=0;j<8;j++) {
        const add=j>=6, focus=mode===3&&spot.includes(j);
        if(mode===3&&!focus)continue;
        for(const k of path(j)) {
          const point=stock.position(k);
          const x=point[0]-center[0],y=point[1]-center[1],z=point[2]-center[2];
          const cx=w/2+scale*(u*x+b*v*y+a*v*z),cy=h/2-scale*(a*y-b*z);
          const r=Math.max(2.15,scale*(add?1.1:.78));
          ctx.beginPath();ctx.arc(cx,cy,r,0,Math.PI*2);
          ctx.fillStyle=add?blue:paper;ctx.fill();
          ctx.lineWidth=add?1.6:1.35;ctx.strokeStyle=add?paper:ink;ctx.stroke();
        }
      }
    }
    if (capture) {capture=false;picture();}
  }

  function picture() {
    const src=viewer.canvas,out=document.createElement("canvas"), overlay=$("projection");
    const styles=getComputedStyle($("wheel"));
    const w=out.width=src.width,h=src.height,margin=Math.round(w*.032);
    const size=Math.max(14,Math.round(w/47));
    out.height=h+size*7;
    const ctx=out.getContext("2d");
    ctx.fillStyle=styles.getPropertyValue("--wash");ctx.fillRect(0,0,w,out.height);
    ctx.drawImage(src,0,0);
    if(marks)ctx.drawImage(overlay,0,0,w,h);
    ctx.fillStyle=styles.getPropertyValue("--ink");
    ctx.font="bold "+size+"px sans-serif";
    ctx.fillText("Two Bridges   /   "+key+"   /   "+fmt(model.mass_mDa/1000)+" Da",margin,h+1.45*size,w-2*margin);
    ctx.font=size+"px sans-serif";
    ctx.fillText(titles[method.value]+"   ·   Load "+label(board.signs[sign])+"   ·   "+count(model,"passed")+"/8 passed",margin,h+2.95*size,w-2*margin);
    ctx.font=(.78*size)+"px sans-serif";
    ctx.fillText("H16 reference pose   /   S8 driver included in pair mass",margin,h+4.42*size,w-2*margin);
    ctx.fillText("Tom Moore (MIT)   ·   Edits by Nick Titterton (CC BY 4.0)",margin,h+5.65*size,w-2*margin);
    const name=key+"-"+board.signs[sign]+".png";
    out.toBlob(blob=>{
      $("png").disabled=false;
      if(!blob){tell("exported","Image unavailable. Try resetting the view.");return;}
      const link=document.createElement("a");
      link.download=name;
      link.href=URL.createObjectURL(blob);
      document.body.append(link);link.click();link.remove();
      setTimeout(()=>URL.revokeObjectURL(link.href),15000);
      tell("exported","Created "+name);
    },"image/png");
  }
  function save(kind) {
    if(kind==="png"){
      capture=true;
      $("png").disabled=true;
      viewer.redraw();
      return;
    }
    const voters=methods.filter(k=>current()[k]===key);
    stock.save(key,kind,part,{
      cut:model.paths.slice(0,6),restore:model.paths.slice(6),mass_mDa:model.mass_mDa,methods:voters,
      center_change_angstrom:model.drift_A,follower_sha256:model.sha256,sources:board.sources,
      geometry_sources:data.sources,carbon_sha256:model.carbon_sha256,
      measurements:{
        pose:"Undeformed reference geometry. Tests use separately relaxed wheels.",
        signs:board.signs,torque_pN_nm:board.torque,loaded_carbons_h16:data.rim,
        rest:model.zero,parent_mdeg:board.parent,single_mdeg:model.single,pair_mdeg:model.pair,
        units:"Angles in millidegrees along the applied load. Torque in pN nm.",
        tests:model.tests,unit_scale:board.scale,
        term_order:"Eight paths in cut then restoration order. Pair terms follow lexicographic pairs of those paths.",
        compliance_single:model.single_terms,compliance_pair:model.pair_terms
      }
    });
    tell("exported","Created "+key+"."+kind);
  }

  function inspect(i) {
    sign=i;
    const t=model.tests[sign],axis=sign>>1,tag=label(board.signs[sign]),index=high(model,axis);
    spot=pairs[index];
    rows("directions").forEach((b,j)=>pressed(b,sign===j));
    const applied=!t.valid?"Unresolved load.":("Twist "+fmt(t.force,5)+" mdeg. "+(t.returned?"The wheel returned.":"The return test failed."));
    tell("directionText",tag+" · "+applied+" "+count(model,"returned")+" returns in "+count(model,"valid")+" resolved tests.");
    tell("chosen","Load "+tag+" · strongest interaction");
    const impact=model.pair_terms[index][axis]*100/board.scale;
    const who=pathName(spot[0])+" and "+pathName(spot[1]);
    const amount=Math.abs(impact)<.0005?"less than 0.001":fmt(Math.abs(impact));
    tell("explain","Combining "+who+(impact===0?
      " has no measurable effect beyond adding their two estimates.":
      " makes the predicted twist "+(impact>0?"larger":"smaller")+" by "+amount+"% of the parent twist, compared with adding their separate effects."));
    $("estimates").replaceChildren();
    for(const [term,v] of [["Parent wheel",board.parent[i]],["Single edits",model.single[i]],
      ["With pair interactions",model.pair[i]],["Full spring model",t.spring],["Atomic force test",t.force]]) {
      $("estimates").append(el("dt",term),el("dd",fmt(v,4)));
    }
    if(mode===3)lens(3);
    else orbit();
  }
  function scores() {
    const trials=model.tests, hits=count(model,"passed"), other=Object.values(current());
    tell("outcome",hits+" of 8 passed");
    $("outcome").className=hits===8?"clear":"";
    const d=$("directions");
    d.replaceChildren();
    for(const [i,test] of trials.entries()) {
      const b=el("button","","reading");
      b.append(el("span",label(board.signs[i])),el("span",fmt(test.spring)),
        el("span",fmt(test.force)),el("span",lamp(test),test.passed?"hit":"miss"));
      b.addEventListener("click",()=>inspect(i));d.append(b);
    }
    const body=$("players");body.replaceChildren();
    for(const k of methods) {
      const name=current()[k],r=board.entries[name],won=count(r,"passed"),active=method.value===k;
      const row=el("tr","",active?"chosen":""),cell=el("th",""),btn=el("button",titles[k]);
      cell.scope="row";
      pressed(btn,active);
      btn.onclick=()=>{
        method.value=k;select(level);
        method.focus({preventScroll:true});
        $("lab").scrollIntoView({block:"start"});
      };
      cell.append(btn);row.append(cell,el("td",name),el("td",count(r,"valid")+"/8"),
        el("td",count(r,"returned")+"/8"),el("td",won+"/8",won===8?"hit":""));
      body.append(row);
    }
    const distinct=new Set(other);
    const n=Array.from(distinct,k=>board.entries[k]).filter(r=>count(r,"passed")===8).length;
    const answer=distinct.size===1?"All ten selections agree on one drawing.":"Ten proposals give "+distinct.size+" distinct wheels.";
    tell("votes",answer+" "+(n===0?"None passed all eight loads.":n===1?"One wheel passed all eight loads.":n+" wheels passed all eight loads."));
  }
  function select(mass) {
    level=mass;
    key=current()[method.value];
    model=board.entries[key];
    const cut=model.paths.slice(0,6),fill=model.paths.slice(6);
    part=stock.reconstruct(cut,fill,level);
    if(model.level!==mass || part.z.length!==model.atoms || part.bonds.length!==2*model.bonds)
      throw Error("Unexpected wheel data");
    rows("mass").forEach((b,i)=>pressed(b,levels[i]===level));
    tell("wheelName",key);
    if(board.sources.synthetic)document.querySelector(".eyebrow").textContent="Test data · synthetic results";
    tell("recipe","Remove paths "+cut.slice(0,-1).join(", ")+" and "+cut[5]+". Restore paths "+fill.join(" and ")+". This saves "+level+" carbon and eight hydrogen atoms relative to Move 42.");
    tell("body",fmt(part.z.length,0)+" atoms in the wheel and "+fmt(stock.driver.z.length,0)+" in the driver. The center of mass shifts "+fmt(model.drift_A,5)+" Å in the wheel plane.");
    tell("exported","");
    for(let j=0;j<2;j++){
      const b=$(viewIds[j+1]);
      b.textContent="Bridge "+fill[j];
      b.setAttribute("aria-label","Inspect restored path "+fill[j]);
    }
    scores();
    if(mode===3)mode=0;
    if(mode===0)viewer.zoom=1;
    inspect(sign);
  }
  function start() {
    if(!board||board.version!==1||board.torque!==1070||board.driver!==data.driver_sha256||
        board.signs.join()!=="04+,04-,15+,15-,26+,26-,37+,37-"||
        levels.some(k=>!board.ballots[k]||methods.some(n=>!board.entries[board.ballots[k][n]])))
      throw Error("Different archive");
    stock=window.nanoCarbon(data,scene,board.extra);
    viewer=new scene.Viewer($("wheel"),project);
    viewer.view="face";viewer.reset();
    for(const m of levels) {
      const k=board.ballots[m].league;
      const b=el("button",fmt(board.entries[k].mass_mDa/1000));
      b.onclick=()=>select(m);
      $("mass").append(b);
    }
    method.onchange=()=>select(level);
    viewIds.forEach((k,i)=>$(k).onclick=()=>lens(i));
    $("focus").onclick=()=>{
      lens(mode===3?0:3);
      $("wheel").focus({preventScroll:true});
      $("wheel").scrollIntoView({block:"center"});
    };
    $("in").onclick=()=>viewer.magnify(1);
    $("out").onclick=()=>viewer.magnify(-1);
    $("home").onclick=()=>{lens(0);viewer.reset();};
    $("wheel").addEventListener("keydown",e=>{
      if((e.key==="Home"||e.key==="0")&&!e.metaKey&&!e.ctrlKey&&!e.altKey)lens(0);
    });
    $("marks").onclick=()=>{
      marks=!marks;pressed($("marks"),marks);
      if(!marks)$("projection").hidden=true;
      else viewer.redraw();
    };
    for(const k of ["png","json","xyz"])$(k).onclick=()=>save(k);
    const pick=location.hash.slice(1);
    if(Object.hasOwn(board.entries,pick)){
      level=board.entries[pick].level;
      method.value=methods.find(k=>current()[k]===pick);
    }
    select(level);
    $("lab").hidden=false;
  }
  try{start();}catch(e){
    console.error(e);
    tell("problem","Couldn’t open these drawings. Check that the complete gallery is available.");
    $("problem").hidden=false;
  }
})();
