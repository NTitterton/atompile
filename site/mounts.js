// This page owns a separate set of five local-frame parts. Give the gallery
// renderer its usual index map, then place only the active pair at release.
(() => {
  "use strict";
  const data = window.nanoFixtures;
  const $ = id => document.getElementById(id);
  const text = (id, value) => { $(id).textContent = value; };
  const number = (x, n=0) => x==null ? "—" : x.toLocaleString("en-US", {
    minimumFractionDigits:n, maximumFractionDigits:n
  }).replace("-","−");
  const unit = (x, suffix, n=2) => x==null ? "—" : number(x,n)+" "+suffix;
  const gear = new Map(), drawings = {}, poses = {};
  let viewer, local, active = 3, rig, pos = 0, sign = 0;
  const sides = ["Forward","Reverse"];
  const edits = [
    "Original S8 and H16 in the test fixture.",
    "Trimmed teeth and a solid body.",
    "The same trimmed teeth with regular openings.",
    "The same trimmed teeth with irregular cuts and a six-carbon exchange."
  ];
  const faults = {
    completed:"motion stopped early", ratio:"gear ratio", throughput:"mean speed",
    settled:"second-half speed", support:"shaft force above 8 nN", clearance:"teeth too close",
    phase:"phase beyond 0.30 pitch", energy:"energy balance", supply:"supply above 80 eV",
    setup_support:"initial shaft force", setup_clearance:"initial clearance",
    setup_phase:"initial phase", collision:"collision at release", unseated:"no seated position"
  };
  function problem(error) {
    console.error(error);
    text("problem","The placement records could not be read. Open the page from the complete gallery.");
    $("problem").hidden = false;
    $("experiment-body").hidden = true;
  }

  function elements(type, label, parent) {
    const node = document.createElement(type);
    node.textContent = label;
    parent.append(node);
    return node;
  }
  function button(label, action, parent) {
    const node = elements("button",label,parent);
    node.type = "button";
    node.addEventListener("click",action);
    return node;
  }
  function meta() {
    if (!data || data.version!=="gallery-mounts-1" || data.parts.length!==5 ||
        data.rigs.length!==39 || data.drawings.length!==4) throw Error("Missing fixtures");
    let offset = 0, z="", xyz="";
    for (const part of data.parts) {
      const atoms = atob(part.z);
      const coordinates = atob(part.xyz);
      if (coordinates.length!==atoms.length*24) throw Error("Incomplete rotor");
      let indices="";
      for (let j=offset; j<offset+atoms.length; ++j) indices += String.fromCharCode(j&255,j>>8);
      const entry = {start:offset,atoms:atoms.length,indices:btoa(indices),bonds:part.bonds};
      if (offset) drawings[part.key]={follower:entry};
      gear.set(part.key, entry);
      offset += atoms.length;
      z += atoms;
      xyz += coordinates;
    }
    if (offset!==48397 || gear.size!==5 || !gear.has("S8")) throw Error("Different atom counts");
    for (let i=0; i<4; ++i) {
      const wheel = data.drawings[i];
      if (!gear.has(wheel.key) || wheel.groups.length!==39 ||
          !wheel.groups.every(g => g.length===8 && g.every((r,j) =>
            r.position===j*2 && r.starts.length===2 && r.starts.every(s =>
              s.passed===(s.faults.length===0) && s.faults.every(f=>Object.hasOwn(faults,f)))))) {
        throw Error("Missing launches");
      }
    }
    window.nanoGallery = {designs:drawings, driver:gear.get("S8"),z:btoa(z),xyz:btoa(xyz),pose:poses};
    window.nanoRepairs = {designs:{},base:offset,z:"",xyz:""};
    rig = data.drawings[active].selected;
  }
  function place(key,angle,x,z) {
    const {start,atoms} = gear.get(key);
    const target=window.nanoView.xyz;
    const c=Math.cos(angle),s=Math.sin(angle);
    for (let i=3*start; i<3*(start+atoms); i+=3) {
      target[i]   = x + c*local[i] - s*local[i+1];
      target[i+1] =     s*local[i] + c*local[i+1];
      target[i+2] = z + local[i+2];
    }
  }
  function thumbnail(key,parent) {
    const canvas=document.createElement("canvas");
    canvas.setAttribute("aria-hidden","true");
    canvas.width=canvas.height=216;
    parent.append(canvas);
    const g=canvas.getContext("2d");
    const {start,atoms}=gear.get(key);
    const order=Array.from({length:atoms},(_,j)=>start+j)
      .sort((i,j)=>local[3*i+2]-local[3*j+2]);
    for (const i of order) {
      const h=window.nanoView.z[i]===1;
      const depth=Math.max(-16,Math.min(16,local[i*3+2]));
      g.fillStyle="hsl("+(h?23:14)+" 82% "+((h?61:41)+depth*1.05)+"%)";
      g.beginPath();
      g.arc(108+1.86*local[3*i],108-1.86*local[3*i+1],h?1.48:2.06,0,2*Math.PI);
      g.fill();
    }
  }
  function ruler(px,zoom,atoms) {
    const length=[50,20,10,5,2,1,.5].find(v=>px*v<=89)||.5;
    text("ruler",length/10+" nm");
    $("ruler").style.width=length*px+"px";
    text("atoms",number(atoms)+" atoms");
  }
  function select(wheel,mode) {
    const row=wheel.groups[rig][pos];
    const [span,axial]=data.rigs[rig];
    poses.span_A=span;
    poses.axial_A=axial;
    place("S8",row.driver,0,0);
    const nominal = Math.PI+(Math.PI/8)*(.5+(21-row.position)%16);
    place(wheel.key,row.output??nominal,span,axial);
    viewer.select(wheel.key,mode);
    for (const b of document.querySelectorAll("[data-view]")) {
      b.setAttribute("aria-pressed",String(b.dataset.view===viewer.view));
    }
    $("empty").hidden=row.output!==null;
    $("xyz").disabled=row.output===null;
    $("scene").setAttribute("aria-label",wheel.label+", position "+row.position+
        (row.output===null?", nominal pose, failed to seat":", at release"));
  }
  const count = group => group.reduce((n,row)=>n+row.starts.filter(v=>v.passed).length,0);
  const mean = group => group.reduce((n,row)=>n+row.starts[0].credit+row.starts[1].credit,0)/16;

  function switches() {
    const table = document.querySelector("#across tbody");
    data.drawings.forEach((wheel,i)=>{
      const change = ()=>{ active=i; refresh(); };
      const btn=button("",change,$("lineup"));
      thumbnail(wheel.key,btn);
      const line=elements("span",wheel.label,btn);
      elements("small",number(wheel.mass/1e6,2)+" kDa",line);
      const row=table.insertRow(), key=elements("th","",row);
      key.scope="row";
      button(wheel.label,change,key);
      row.insertCell().textContent=number(wheel.mass/1e6,2);
      row.insertCell();
      row.insertCell();
    });
    for (let d=0; d<2; ++d) {
      elements("span",sides[d],$("choices"));
      for (let i=0; i<8; ++i) {
        button(String(i*2),()=>{ pos=i; sign=d; refresh(); },$("choices"));
      }
    }
    for (const b of document.querySelectorAll("[data-view]")) {
      b.addEventListener("click",()=>select(data.drawings[active],b.dataset.view));
    }
    for (const b of document.querySelectorAll("[data-zone]")) {
      b.addEventListener("click",()=>{ rig-=rig%3; rig+=Number(b.dataset.zone); refresh(); });
    }
    $("span").addEventListener("input",()=>{ rig=Number($("span").value)*3+rig%3; refresh(); });
    $("original").onclick=()=>{ rig=data.original; refresh(); };
    $("selected").onclick=()=>{ rig=data.drawings[active].selected; refresh(); };
    $("closer").onclick=()=>viewer.magnify(1);
    $("wider").onclick=()=>viewer.magnify(-1);
    $("recenter").onclick=()=>viewer.reset();
    $("xyz").onclick=xyz;
    $("save-grid").onclick=full;
  }
  function refresh() {
    const wheel=data.drawings[active];
    const group=wheel.groups[rig];
    const [s,z]=data.rigs[rig];
    const spot=data.rigs[wheel.selected];
    $("span").value=String(Math.floor(rig/3));
    text("distance",unit(s,"Å",1));
    $("span").setAttribute("aria-valuetext",number(s,1)+" angstroms");
    for(const b of document.querySelectorAll("[data-zone]")) {
      b.setAttribute("aria-pressed",String(Number(b.dataset.zone)===rig%3));
    }
    const best=number(spot[0],1)+" and "+unit(spot[1],"Å");
    text("use",(rig===wheel.selected?"Selected for ":"Use ")+wheel.label+
      (rig===wheel.selected?" · ":"’s choice · ")+best);
    $("selected").disabled=rig===wheel.selected;
    $("original").disabled=rig===data.original;
    const score=count(group);
    text("score",score+" / 16 pass");
    text("plate",unit(s,"Å",1)+" apart · "+unit(z,"Å")+" along the axis");
    const rows=document.querySelector("#across tbody").rows;
    data.drawings.forEach((w,i)=>{
      const h=w.groups[rig];
      $("lineup").children[i].setAttribute("aria-pressed",String(i===active));
      rows[i].classList.toggle("chosen",i===active);
      rows[i].querySelector("button").setAttribute("aria-pressed",String(i===active));
      rows[i].cells[2].textContent=count(h);
      rows[i].cells[3].textContent=number(mean(h),2);
    });
    document.querySelectorAll("#choices button").forEach((b,i)=>{
      const p=i%8,d=i>>3;
      const good=group[p].starts[d].passed;
      b.className=good?"mark ok":"mark no";
      b.setAttribute("aria-pressed",String(p===pos && d===sign));
      b.setAttribute("aria-label",sides[d]+", position "+p*2+(good?", passes":", fails"));
    });
    const item=group[pos].starts[sign];
    const label=sides[sign]+" · Position "+pos*2;
    text("pick",label);
    text("case",wheel.label+" · "+label);
    text("judgement",item.passed?"Passed":({unseated:"Could not seat",slipped:"Slipped",
        collision:"Collision"})[item.status]||"Failed");
    $("verdict").className=item.passed?"good":"bad";
    const why=item.faults.map(v=>faults[v]).join(", ");
    text("reason",item.passed?"All limits held for one interval. "+unit(item.credit,"eV")+
           " credited.":why[0].toUpperCase()+why.slice(1)+". No work credited.");
    text("caption",wheel.label+" · "+unit(wheel.mass/1e6,"kDa",3));
    text("change",edits[active]);
    const fields=[
      ["Time integrated",unit(item.ps,"ps",3)],
      ["Brake work",unit(item.work,"eV",3)],
      ["Credited work",unit(item.credit,"eV",3)],
      ["Output speed · target 80–120%",item.speed==null?"—":number(item.speed*100,1)+"%"],
      ["Second half · target 90–110%",item.late==null?"—":number(item.late*100,1)+"%"],
      ["Peak shaft force · limit 8 nN",unit(item.peak,"nN",3)],
      ["Minimum clearance · floor 0.68",number(item.clearance,4)],
      ["Peak phase · limit 0.30 pitch",number(item.phase,4)]];
    $("readings").replaceChildren();
    for (const [key,value] of fields) {
      const div=elements("div","",$("readings"));
      elements("dt",key,div);
      elements("dd",value,div);
    }
    select(wheel,viewer.view);
  }

  function save(s,name,type) {
    const a=document.createElement("a"),blob=new Blob([s],{type});
    a.href=URL.createObjectURL(blob); a.download=name; a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),15000);
  }
  function xyz() {
    const wheel=data.drawings[active];
    if (wheel.groups[rig][pos].output===null) return;
    const [s,h]=data.rigs[rig];
    const v=window.nanoView;
    const left=gear.get("S8"),right=gear.get(wheel.key);
    const lines=[left.atoms+right.atoms,
      "S8 + "+wheel.label+" at release, angstrom, spacing "+s+", axial "+h+", position "+pos*2+
      ". Adapted from Tom Moore, Diamond Machine Parts (MIT). See NOTICE.md and third_party/. "+
      "Shaft Trials "+data.source];
    for(const part of [left,right]) {
      for(let j=part.start;j<part.start+part.atoms;++j) {
        lines.push([v.z[j]===6?"C":"H",...v.xyz.subarray(3*j,3*j+3)].join(" "));
      }
    }
    save(lines.join("\n")+"\n",wheel.key+"-mount-"+rig+"-position-"+pos*2+".xyz","chemical/x-xyz");
  }
  function full() {
    const lines=["drawing,mass_mDa,span_A,axial_A,selected,position,direction,passed,status,credited_eV,brake_eV,duration_ps,output_turns,speed_ratio,second_half_ratio,peak_nN,min_clearance_ratio,peak_phase_teeth,faults,startup_sha256"];
    for(const w of data.drawings) {
      w.groups.forEach((g,i)=>g.forEach(p=>p.starts.forEach((m,d)=>{
        lines.push([w.key,w.mass,...data.rigs[i],i===w.selected,p.position,sides[d].toLowerCase(),m.passed,
          m.status,m.credit,m.work,m.ps,m.turns,m.speed,m.late,m.peak,m.clearance,m.phase,m.faults.join(" "),m.trace].join(","));
      })));
    }
    save(lines.join("\n")+"\n","shaft-calibration.csv","text/csv");
  }
  try {
    meta();
    document.addEventListener("DOMContentLoaded",()=>{
      try {
        local=window.nanoView.xyz.slice();
        $("experiment-body").hidden=false;
        viewer=new window.nanoView.Viewer($("scene"),ruler);
        switches();
        refresh();
      } catch (error) { problem(error); }
    },{once:true});
  } catch (error) { problem(error); }
})();
