/* Nominal gear geometry for Two Cuts. This module has no access to grades. */
window.toothCamera = function(data,download,exercise) {
  "use strict";
  const $=k=>document.getElementById(k);
  const tell=(k,v)=>{$(k).textContent=v;};
  const el=(name,v,cls="")=>{const n=document.createElement(name);n.textContent=v;n.className=cls;return n;};
  const select=(node,yes)=>node.setAttribute("aria-pressed",String(yes));
  const tabs=["face","focusX","focusY","both","mesh"],joints=["X","Y"];
  const side=[[.11,.23,.95],[0,.55,.38]];
  const setup=window.carveWheel(data);
  let viewer,assembly,slot,shot=false;
  let anchors=[],factor=1,center,frame;
  let drawing,opening=0,mode=0,code;
  const item=()=>drawing,designing=()=>code!==null;
  const sites=()=>joints.map(k=>item().drawing.indexOf(k));
  const complete=v=>item().drawing.replace("X",v[0]).replace("Y",v[1]);
  const prefix=()=>item().id+"-"+(designing()?code:"inspector")+"-opening-"+opening;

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
    ctx.fillText((exercise||"Two Cuts")+"   /   "+item().id+"   /   "+$("caption").textContent,pad,h+size*1.35,w-2*pad);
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

  function show(row,value,start,home=false,view=null){
    drawing=row;code=value;opening=start;
    if(view!==null)mode=view;
    render(home);
  }

  tabs.forEach((v,i)=>{$(v).onclick=()=>tool(i);});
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
  viewer=new window.nanoView.Viewer($("wheel"),position);
  return {show,tool};
};
