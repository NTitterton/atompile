/* Replay one route through a frozen search tree, in the same pose as the cut gallery. */
(() => {
  "use strict";
  const $=k=>document.getElementById(k);
  const board=window.nanoLineages, data=window.nanoSupports, scene=window.nanoView;
  const home=[81.5,0,-5.75], viewIds=["whole","first","last"];
  const methods={field:"Field winner",shuffle:"Shuffle winner",margin:"Best margin",base:"GPT-OSS",supervised:"Supervised",fixed:"Fixed opponent",league:"Self-play"};
  const searches={field:"Field",shuffle:"Shuffled"};
  const el=(t,x,cls="")=>{const n=document.createElement(t);n.textContent=x;n.className=cls;return n;};
  const tell=(k,x)=>{$(k).textContent=x;};
  const pressed=(node,v)=>node.setAttribute("aria-pressed",String(v));
  const fmt=(x,n=3)=>x==null?"—":x.toLocaleString("en-US",{minimumFractionDigits:n,maximumFractionDigits:n});
  const signed=(x,n=3)=>x==null?"—":(x>0?"+":"")+fmt(x,n);
  const sign=k=>k[0]+"–"+k[1]+" "+(k[2]==="+"?"+":"−");
  const count=r=>r.tests.filter(x=>x.passed).length;
  const status=t=>t.passed?"Pass":!t.valid?"Unclear":!t.returned?"No return":t.force<20?"Low":"High";
  const slash=k=>k.split("-").slice(1).join(" / ");
  let accumulated,stock,viewer,part,center=home,marks=true,capture=false,mode=0;
  let root,arm,rows,route,step,key,row,model,measured,gone,targets=[];
  const parent=()=>board.roots[root];
  const node=(a,i)=>i===0?{id:parent().id,depth:0,cut:[],fill:[]}:parent().arms[a][i-1];
  const metric=r=>board.shapes[r.id].margin;
  const codes=(a,i)=>Object.keys(methods).filter(k=>node(a,i).id===node(...parent().tickets[k][0]).id);
  const angle=j=>model.k_A2?board.reference[j]*(board.k_A2[j>>1]/model.k_A2[j>>1]):null;
  const baseName=()=>root.replace(/^four-/,"")+"-"+arm;
  function orbit() {
    const {z,xyz}=part;
    const focus=mode===0?[]:mode===1?part.removed:part.restored;
    center=focus.length?stock.centre(focus):home;
    const a=new Float32Array(7*z.length);
    for(let i=0;i<z.length;i++) {
      const j=i*7, hydrogen=z[i]===1;
      for(let c=0;c<3;c++)a[j+c]=xyz[i*3+c]+(home[c]-center[c]);
      a[j+3]=hydrogen ? .73 : .99;
      a.set(marks&&part.highlight.has(i)?[.075,.2,.99]:hydrogen?[1,.68,.35]:[.97,.29,.085],j+4);
    }
    viewer.atoms=a;viewer.driverCount=0;viewer.pose(null);
    viewIds.forEach((id,i)=>{
      $(id).disabled=Boolean(i&&!step);
      pressed($(id),i===mode);
    });
    $("marks").disabled=!step;
  }
  function lens(i) {
    mode=step?i:0;
    viewer.zoom=mode===0?1:4;
    orbit();
  }
  function project(scale) {
    const node=$("wheel"), cnv=$("projection");
    const w=node.clientWidth,h=node.clientHeight;
    const unit=scale>10?2:10;
    tell("scale",unit===2?"2 Å":"1 nm");
    $("scale").style.setProperty("--length",scale*unit+"px");
    marks=$("marks").value!=="none"&&Boolean(step);
    cnv.hidden=!marks;
    if(marks) {
      cnv.width=w*2;cnv.height=h*2;
      const ctx=cnv.getContext("2d");
      ctx.scale(2,2);
      const u=Math.cos(viewer.turn),v=Math.sin(viewer.turn),a=Math.cos(viewer.tilt),b=Math.sin(viewer.tilt);
      const style=getComputedStyle(node);
      const blue=style.getPropertyValue("--blue-deep"),paper=style.getPropertyValue("--paper"),ink=style.getPropertyValue("--ink");
      for(let j=0;j<2;j++) {
        const add=j===1;
        const source=$("marks").value==="since"?accumulated:part;
        for(const k of add?source.restored:source.removed) {
          const point=stock.position(k);
          const x=point[0]-center[0],y=point[1]-center[1],z=point[2]-center[2];
          const cx=w/2+scale*(u*x+b*v*y+a*v*z),cy=h/2-scale*(a*y-b*z);
          const r=Math.max(2.5,scale*(add?1.17:.88));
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
    ctx.fillText("Evolving Paths   /   "+key+"   /   "+fmt(board.mass_mDa/1000)+" Da",margin,h+1.45*size,w-2*margin);
    ctx.font=size+"px sans-serif";
    ctx.fillText($("where").textContent+"   /   "+$("delta").textContent+"   /   "+$("pass").textContent,margin,h+2.95*size,w-2*margin);
    ctx.font=(.78*size)+"px sans-serif";
    ctx.fillText("H16 reference pose   /   "+(marks?$("marks").selectedOptions[0].text+"   /   Hollow = cut, blue = fill":"No edit markers"),margin,h+4.42*size,w-2*margin);
    ctx.fillText("Tom Moore (MIT)   ·   Edits by Nick Titterton (CC BY 4.0)",margin,h+5.65*size,w-2*margin);
    const name=key+".png";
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
    stock.save(key,kind,part,{
      mass_mDa:board.mass_mDa,carbon_sha256:row.id,follower_sha256:model.sha,
      center_change_angstrom:model.drift,carbon_sites_outside_original_paths:model.novel,
      site_numbering:"Zero-based original H16 mask 963 follower before edits. Removed and restored fields describe the current step.",
      absent_carbon_sites:gone,start:root,start_carbon_sha256:parent().id,
      initial_paths:parent().paths,arm,visit:route[step],step,
      route:route.slice(1,step+1).map(i=>{
        const x=node(arm,i);
        return {slot:i,generation:x.depth,turn:x.turn,parent:node(arm,x.parent).id,carbon_sha256:x.id,
                remove:x.cut,fill:x.fill,margin_mdeg:metric(x)==null?null:metric(x)/board.scale};
      }),
      sources:board.sources,geometry_sources:data.sources,selected_by:codes(arm,route[step]),
      measurements:{
        signs:board.signs,torque_pN_nm:board.torque,loaded_carbons_h16:data.rim,
        margin_mdeg:model.margin==null?null:model.margin/board.scale,
        stiffness_A2:model.k_A2,spring_mdeg:board.signs.map((_,j)=>angle(j)),
        name:measured?.name??null,tests:measured?.tests??null,
        units:"Angles in millidegrees along the applied load. Torque in pN nm."
      }
    });
    tell("exported","Created "+key+"."+kind);
  }

  function graph() {
    const canvas=$("graph"),w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h)return;
    canvas.width=2*w;canvas.height=2*h;
    const ctx=canvas.getContext("2d");ctx.scale(2,2);
    const color=k=>getComputedStyle(canvas).getPropertyValue("--"+k);
    const list=[node(arm,0),...rows],index=list.map(metric);
    const valid=index.filter(v=>v!=null).map(v=>v/board.scale);
    const first=Math.floor(Math.min(0,...valid)),last=Math.ceil(Math.max(0,...valid));
    const X=42,U=w-14,Y=13,B=h-30;
    const span=Math.max(1,last-first),n=list.at(-1).depth;
    const x=i=>X+list[i].depth*(U-X)/n;
    const y=i=>B-(B-Y)*(index[i]/board.scale-first)/span;
    ctx.font="12px sans-serif";ctx.textBaseline="middle";ctx.textAlign="right";
    for(const v of new Set([last,0,first])) {
      const z=B-(B-Y)*(v-first)/span;
      ctx.fillStyle=color("soft");ctx.fillText(signed(v,0),X-9,z);
      ctx.fillStyle=color(v?"rule":"ink");ctx.fillRect(X,z,U-X,1);
    }
    ctx.textAlign="center";ctx.fillStyle=color("soft");
    for(let j=0;j<=n;j++) if(j===0 || j===n || w>=370 || (!(j%2)&&n-j>1))ctx.fillText(j,X+j*(U-X)/n,h-13);
    ctx.fillStyle=color("soft");ctx.globalAlpha=.40;
    targets=[];
    for(let i=0;i<list.length;i++){
      if(index[i]==null)continue;
      targets.push([x(i),y(i),i]);
      ctx.beginPath();ctx.arc(x(i),y(i),2.4,0,2*Math.PI);ctx.fill();
    }
    ctx.globalAlpha=1;ctx.strokeStyle=color("blue-deep");ctx.lineWidth=2;
    ctx.beginPath();
    route.forEach((i,k)=>{if(index[i]!=null)ctx[k===0?"moveTo":"lineTo"](x(i),y(i));});ctx.stroke();
    route.forEach((i,j)=>{
      if(index[i]==null)return;
      ctx.fillStyle=color(j===step?"accent":"blue-deep");
      ctx.beginPath();ctx.arc(x(i),y(i),j===step?6:3.6,0,2*Math.PI);ctx.fill();
      ctx.strokeStyle=color("paper");ctx.lineWidth=j===step?2:1;ctx.stroke();
    });
    const unresolved=index.filter(v=>v==null).length;
    const margin=model.margin===null?"No spring solution":signed(model.margin/board.scale)+" mdeg";
    const note=unresolved?" Omitted "+unresolved+(unresolved===1?" failed solve.":" failed solves."):"";
    const description=margin+" at step "+step+". All eight spring estimates fit the band at zero or above."+note;
    tell("reading",description);
    canvas.setAttribute("aria-label","Spring margin by step from 0 to "+n+" for "+rows.length+" visits. "+description);
  }

  function trials() {
    const table=$("directions");table.replaceChildren();
    let message="This wheel has no force test. Its spring estimates alone cannot establish a pass.";
    if(!model.k_A2)message="The spring calculation failed for this visit. The design remains in the search history.";
    if(measured)message=(step?"The selected wheel":"The starting wheel")+" passed "+count(measured)+" of 8 directions. "+(step?"":"These readings come from Four Cuts.");
    tell("observation",message);
    tell("pass",measured?count(measured)+"/8 force tests passed":"No force test");
    tell("limits",measured?"Unclear means the calculation did not establish a valid load. A failed release also counts as a miss. Grades use unrounded values.":"A dash means unavailable. Each spring estimate uses the same reference wheel and may differ from a force test.");
    const markers=codes(arm,route[step]);
    tell("controls",markers.length?"Selected by "+markers.map(v=>methods[v]).join(", ")+".":step&&measured?"Also selected on another route.":"");
    board.signs.forEach((s,j)=>{
      const tr=el("tr",""),t=measured?.tests[j],th=el("th",sign(s));th.scope="row";
      tr.append(th,el("td",fmt(angle(j))),el("td",fmt(t?.force)),el("td",t?status(t):"—",t?(t.passed?"hit":"miss"):""));
      table.append(tr);
    });
  }
  function choices() {
    const body=$("players"),proposals=new Set();
    body.replaceChildren();
    for(const [k,name] of Object.entries(methods)) {
      const visits=parent().tickets[k];
      const [a,i]=visits.find(([which])=>which===arm)||visits[0];
      const r=node(a,i),trial=board.measured[r.id];
      proposals.add(r.id);
      const tr=el("tr","",r.id===row.id?"chosen":"");
      const th=el("th",""),b=el("button",name);th.scope="row";
      b.setAttribute("aria-pressed",String(r.id===row.id));
      b.onclick=()=>{
        branch(root,a,i);
        $("seek").focus({preventScroll:true});
        $("wheel").scrollIntoView({block:"start"});
      };
      const label=visits.length>1?"Both":searches[a];
      th.append(b);
      tr.append(th,el("td",trial.name),el("td",label),el("td",r.depth),el("td",count(trial)+"/8"));
      body.append(tr);
    }
    const n=proposals.size,passed=Array.from(proposals).filter(k=>count(board.measured[k])===8).length;
    tell("tally","From this start, seven methods picked "+(n===1?"the same wheel.":n+" distinct wheels.")+" "+(passed===0?"None passed all eight tests.":passed===1?"One wheel passed all eight tests.":passed+" wheels passed all eight tests."));
  }

  function show(index) {
    step=index;
    row=node(arm,route[step]);
    model=board.shapes[row.id];
    measured=board.measured[row.id];
    key=baseName()+"-"+String(route[step]).padStart(3,"0");
    const initial=new Set([...data.old,...parent().paths.flatMap(k=>data.cut[k])]);
    const absent=new Set(initial);
    for(const i of route.slice(1,step+1)) {
      const move=node(arm,i);
      for(const site of move.fill)if(!absent.delete(site))throw Error("Restored a present carbon");
      for(const site of move.cut){
        if(absent.has(site))throw Error("Cut an absent site");
        absent.add(site);
      }
    }
    gone=Array.from(absent).sort((a,b)=>a-b);
    part=stock.lineage(gone,row.cut,row.fill);
    if(part.z.length!==data.atoms||part.bonds.length!==2*model.bonds)throw Error("Wrong structure");
    accumulated={removed:gone.filter(k=>!initial.has(k)),restored:Array.from(initial).filter(k=>!absent.has(k))};
    const diff=accumulated.removed.length*2;
    marks=$("marks").value!=="none"&&Boolean(step);
    $("seek").value=step;
    $("seek").setAttribute("aria-valuetext","Step "+step+" of "+(route.length-1));
    $("back").disabled=step===0;
    $("next").disabled=step===route.length-1;
    tell("where","Step "+step+" of "+(route.length-1));
    tell("wheelName",step?searches[arm]+" · G"+row.depth+" · #"+(row.turn+1):"Starting wheel");
    tell("edit",step?"Moved "+row.cut.length+" carbons. "+diff+" sites differ from the start, including "+model.novel+" outside the original paths.":"The starting wheel has four paths cut from Move 42. Step forward to see the first exchange.");
    const gain=model.margin==null?null:(model.margin-metric(node(arm,0)))/board.scale;
    tell("delta",gain==null?"Unresolved":signed(gain)+" mdeg from start");
    tell("recipe",step?"Removed sites "+row.cut.join(", ")+". Restored sites "+row.fill.join(", ")+".":"Initial cuts "+parent().paths.join(", ")+".");
    tell("body",fmt(part.z.length,0)+" atoms in the wheel. Pair mass "+fmt(board.mass_mDa/1000)+" Da. Center shift "+fmt(model.drift,5)+" Å.");
    tell("exported","");
    graph();trials();choices();
    if(!step&&mode)lens(0);
    else orbit();
  }

  function endpoint(i) {
    if(!Number.isInteger(i)||i<1||i>rows.length)throw Error("Unknown visit");
    route=[i];
    let j=i;
    while(j>0){
      const prior=node(arm,j).parent;
      if(!(Number.isInteger(prior)&&prior>=0&&prior<j&&node(arm,prior).depth+1===node(arm,j).depth))
        throw Error("Broken parent reference");
      route.unshift(prior);
      j=prior;
    }
    $("target").value=i;
    $("seek").max=route.length-1;
    show(route.length-1);
  }
  function branch(start,which,to) {
    root=start;arm=which;
    $("root").value=root;
    $("arm").value=arm;
    rows=parent().arms[arm];
    const target=$("target");
    target.replaceChildren();
    const pick=parent().tickets[arm][0][1];
    let group;
    rows.forEach((r,j)=>{
      if(!r.turn){
        group=el("optgroup","");
        group.label="Generation "+r.depth+" · mdeg";
        target.append(group);
      }
      const score=metric(r);
      const text="G"+r.depth+" #"+(r.turn+1)+"  ·  "+(score==null?"Unresolved":signed(score/board.scale));
      const option=el("option",(j+1===pick?"★ ":"")+text);
      option.value=j+1;
      group.append(option);
    });
    endpoint(to||pick);
  }
  function start() {
    if(!board||board.version!==1||board.torque!==1070||board.driver!==data.driver_sha256||
      board.mass_mDa!==data.mass_mDa||board.signs.join()!=="04+,04-,15+,15-,26+,26-,37+,37-"||
      Object.keys(board.roots).length!==4)throw Error("Different archive");
    if(board.sources.synthetic)document.querySelector(".eyebrow").textContent="Test data · synthetic results";
    stock=window.nanoCarbon(data,scene,board.extra);
    viewer=new scene.Viewer($("wheel"),project);
    viewer.view="face";viewer.reset();
    for(const name of Object.keys(board.roots)) {
      const option=el("option",slash(name));
      option.value=name;
      $("root").append(option);
    }
    $("root").onchange=()=>branch($("root").value,arm);
    $("arm").onchange=()=>branch(root,$("arm").value);
    $("target").onchange=()=>endpoint(Number($("target").value));
    $("seek").oninput=()=>show(Number($("seek").value));
    $("back").onclick=()=>show(step-1);
    $("next").onclick=()=>show(step+1);
    $("graph").onclick=e=>{
      const rect=$("graph").getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top;
      const distance=([a,b])=>Math.hypot(x-a,y-b);
      const closest=targets.slice().sort((u,v)=>distance(u)-distance(v))[0];
      if(!closest||distance(closest)>16)return;
      if(route.includes(closest[2]))show(route.indexOf(closest[2]));
      else endpoint(closest[2]);
    };
    viewIds.forEach((k,i)=>$(k).onclick=()=>lens(i));
    $("in").onclick=()=>viewer.magnify(1);
    $("out").onclick=()=>viewer.magnify(-1);
    $("home").onclick=()=>{lens(0);viewer.reset();};
    $("wheel").addEventListener("keydown",e=>{
      if((e.key==="Home"||e.key==="0")&&!e.metaKey&&!e.ctrlKey&&!e.altKey)lens(0);
    });
    $("marks").onchange=()=>{marks=$("marks").value!=="none"&&Boolean(step);orbit();};
    for(const k of ["png","json","xyz"])$(k).onclick=()=>save(k);
    $("lab").hidden=false;
    const match=location.hash.match(/^#(\d\d-\d\d-\d\d-\d\d)-(field|shuffle)-(\d{1,3})$/);
    if(match&&Object.hasOwn(board.roots,"four-"+match[1])&&+match[3]<=board.roots["four-"+match[1]].arms[match[2]].length){
      branch("four-"+match[1],match[2],+match[3]);
      if(+match[3]===0)show(0);
    }else branch(Object.keys(board.roots)[0],"field");
    new ResizeObserver(graph).observe($("graph"));
  }
  try{start();}catch(e){
    console.error(e);
    $("lab").hidden=true;
    tell("problem","Couldn’t open the routes. Check that the complete gallery is available.");
    $("problem").hidden=false;
  }
})();
