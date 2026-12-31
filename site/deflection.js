// Paired static configurations. Neither state is a frame in a flexible trajectory.
(() => {
  "use strict";
  const data = window.nanoBending, frozen = window.nanoPrepared;
  const names = ["both-34-042","ring-94"];
  const directions = ["cold_forward","cold_reverse"];
  const alignments = ["unloaded","middle"];
  const cameras = ["pair","teeth","section"];
  const states = ["separate","held"];
  const label = name => name===names[0] ? "Move 42" : "Ring 94";
  const $ = id => document.getElementById(id);
  const text = (id,v) => { $(id).textContent = v; };
  const buttons = field => Array.from(document.querySelectorAll("[data-"+field+"]"));
  const fmt = (n,k=3) => n.toLocaleString("en-US",{
    minimumFractionDigits:k, maximumFractionDigits:k
  }).replace("-","−");
  const signed = (n,k=4) => (n>0?"+":"")+fmt(n,k);
  const key = q => [q.source,q.position,q.direction,q.alignment,q.drawing].join("/");
  const book = new Map(), parts = new Map();
  let viewer, trial, reference, shift, camera = "teeth", state = "held";
  const selected = {
    source:names[0], position:11, direction:directions[1], alignment:"middle", drawing:names[1]
  };

  function read(raw) {
    return new DataView(Uint8Array.from(atob(raw),x=>x.charCodeAt(0)).buffer);
  }
  function decode(vectors,n) {
    const block=read(vectors), out=new Float64Array(n*3);
    let k=0;
    for(let i=0;i<out.length;i++) {
      let v=block.getInt8(k++);
      if(v===-128) {
        v=block.getInt16(k,true);
        if(Math.abs(v)<128) throw Error("Invalid long component");
        k+=2;
      }
      out[i]=v*data.step_A;
    }
    if(k!==block.byteLength) throw Error("Extra vectors");
    return out;
  }
  function loadShape(name) {
    const atlas=window.nanoView;
    const shape=data.shapes[name];
    const ids=[...atlas.ids(window.nanoGallery.driver), ...atlas.ids(atlas.designs[name].follower)];
    const elements=ids.map(i=>atlas.z[i]);
    const block=read(shape.xyz);
    if(shape.driver!==window.nanoGallery.driver.atoms || shape.atoms!==ids.length ||
       block.byteLength!==ids.length*24 || !elements.every(v=>v===1||v===6)) {
      throw Error("Unmatched rotor");
    }
    const x=Float64Array.from({length:ids.length*3},(_,i)=>block.getFloat64(8*i,true));
    if(!x.every(Number.isFinite)) throw Error("Invalid coordinates");
    parts.set(name,{x,elements,n:shape.atoms,driver:shape.driver});
  }
  function validate() {
    if(data.version!=="gallery-deflection-1" || data.step_A!==.0001 ||
       data.axis_A.join()!=="81.5,0,-5.75" || data.trials.length!==256 ||
       data.trials.filter(t=>t.observed).length!==227) throw Error("Unrecognized measurement set");
    if(frozen.shifts!=="8373583454e4e4cff3178a0eb9ce647ce963424c743061bb3e64712415257988" ||
       frozen.frozen!=="95f64e87c95ee56b0d83fed61b9175b58d23895b4ff4b5ad9f87770d0766035e" ||
       frozen.rows.length!==256) throw Error("Unmatched measurements");
    names.forEach(loadShape);
    for(const [i,q] of data.trials.entries()){
      const ok=!q.flags.length && !q.checks.length;
      if(q.id!==i || !names.includes(q.source) || !names.includes(q.drawing) ||
        !directions.includes(q.direction) || !alignments.includes(q.alignment) ||
        !Number.isInteger(q.position) || q.position<0 || q.position>15 ||
        ![q.time_ps,q.driver_rad,q.follower_rad,q.rigid_nN].every(Number.isFinite) ||
        ok!==!!q.observed || book.has(key(q))) throw Error("Mismatched hold");
      const b=frozen.rows[i];
      if(b.id!==i || key(b)!==key(q) ||
        (b.reasons.length?b.support!==null:!Number.isFinite(b.support) || b.support<0)) {
        throw Error("Unmatched preparation");
      }
      book.set(key(q),q);
    }
  }

  // Place the settled shapes in the laboratory frame. No additional rotation is
  // applied to the displacement field, which is already in that frame.
  function rotate(q) {
    const {x,driver,n}=parts.get(q.drawing);
    const out=new Float64Array(x.length);
    function gear(start,end,angle,offset) {
      const c=Math.cos(angle), s=Math.sin(angle);
      for(let i=3*start;i<3*end;i+=3){
        out[i]  =offset[0]+(c*x[i]-s*x[i+1]);
        out[i+1]=offset[1]+(s*x[i]+c*x[i+1]);
        out[i+2]=offset[2]+x[i+2];
      }
    }
    gear(0,driver,q.driver_rad,[0,0,0]);
    gear(driver,n,q.follower_rad,data.axis_A);
    return out;
  }
  function checkPeak(obs,offset,length,elements) {
    const id=obs.carbon_site+offset;
    if(!Number.isInteger(id) || id<offset || id>=offset+length || elements[id]!==6 ||
       Math.abs(magnitude(3*id)-obs.max_carbon_A)>.000087) throw Error("Different reference site");
  }
  const magnitude = i => Math.hypot(shift[i],shift[i+1],shift[i+2]);

  // Uniform positions on this ramp correspond to sqrt(distance in angstroms).
  const ramp=["#253852","#2861c3","#0babad","#f5d36a","#ff8031","#c72c19"];
  const stops=ramp.map(h=>h.slice(1).match(/../g).map(v=>parseInt(v,16)/255));
  const colors=Array.from({length:101},(_,i)=>{
    const j=Math.min(4,Math.floor(i/20)), t=i/20-j;
    return stops[j].map((v,k)=>v+(stops[j+1][k]-v)*t);
  });
  function scale() {
    $("ramp").style.background="linear-gradient(to right,"+ramp.join(",")+")";
    for(const v of ["0","0.04","0.16","0.36","0.64","1+"]) {
      const tick=document.createElement("span");
      tick.textContent=v;
      $("ticks").append(tick);
    }
  }

  function mark(field,value) {
    for(const b of buttons(field)) b.setAttribute("aria-pressed",String(b.dataset[field]===value));
  }
  function storeLink() {
    try { history.replaceState(null,"","#"+key(trial)+"/"+camera+"/"+state); } catch {}
  }
  function updateCamera(reset=false) {
    const {driver,n,elements}=parts.get(trial.drawing);
    const points=[];
    const held=state==="held", slice=camera==="section";
    const j=slice ? (driver+trial.observed.follower.carbon_site)*3 : 0;
    const offset=slice ? [31-reference[j],-reference[j+1],-3-reference[j+2]] : [0,0,0];
    let count=0;
    for(let i=0;i<n;i++) {
      const k=3*i;
      const x=reference[k], y=reference[k+1], z=reference[k+2];
      if(slice && (Math.abs(z-reference[j+2])>.75 ||
        (x-reference[j])**2+(y-reference[j+1])**2>144)) continue;
      const color=shift ? colors[Math.min(100,Math.round(Math.sqrt(magnitude(k))*100))] : [.49,.53,.57];
      points.push(x+offset[0]+(held?shift[k]:0),y+offset[1]+(held?shift[k+1]:0),
        z+offset[2]+(held?shift[k+2]:0),elements[i]===1 ? .73 : .99,...color);
      if(i<driver) count++;
    }
    mark("state",state);
    mark("camera",camera);
    viewer.view=slice?"teeth":camera;
    if(reset) viewer.reset();
    viewer.driverCount=count;
    viewer.atoms=new Float32Array(points);
    viewer.pose(null);
    $("scene").classList.toggle("slice",slice);
    $("scene").setAttribute("aria-label",label(trial.drawing)+" at position "+trial.position+
      (slice?", local slice":camera==="pair"?", both gears":", teeth")+
      (held?", held together":", settled separately")+". Drag to rotate.");
    text("atoms",fmt(points.length/7,0)+" atoms");
    $("stage").classList.toggle("detail",camera==="teeth");
    const peak=shift?" · Largest carbon shift "+fmt(trial.observed.follower.max_carbon_A)+" Å":"";
    text("between",label(trial.drawing)+(held?" · Settled together":" · Settled separately")+peak);
    text("caption",slice?
      "The ring marks the carbon’s reference position. The slice includes the same atoms in both views.":
      shift?"Smaller spheres are hydrogen. Colors show the same shift in both views.":
      "The gray atoms show only the reference shape. No comparison is available.");
  }
  function table() {
    const pair=names.map(drawing=>book.get(key({...trial,drawing})));
    const other=pair.map(q=>q.observed);
    const cells=[
      ["Drawing, nN",(_,q)=>fmt(q.rigid_nN)],
      ["Isolated, nN",(_,q)=>frozen.rows[q.id].support===null?"—":fmt(frozen.rows[q.id].support)],
      ["Held, nN",o=>o?fmt(o.held_nN):"—"],
      ["Peak carbon shift, Å",o=>o?fmt(o.follower.max_carbon_A):"—"],
      ["RMS carbon shift, Å",o=>o?fmt(o.follower.rms_carbon_A):"—"],
      ["Excess energy, eV",o=>o?signed(o.excess_eV):"—"]
    ];
    $("measures").replaceChildren();
    for(const [title,display] of cells) {
      const row=$("measures").insertRow();
      const head=document.createElement("th");
      head.scope="row";
      head.textContent=title;
      row.append(head);
      for(const [i,obs] of other.entries()){
        const cell=row.insertCell();
        cell.textContent=display(obs,pair[i]);
        if(names[i]===trial.drawing) cell.className="lit";
      }
    }
    let prose="At least one hold failed a check. Skip this pair when comparing shifts.";
    if(other.every(Boolean)) {
      const d=other[0].follower.max_carbon_A-other[1].follower.max_carbon_A;
      prose=Math.abs(d)<.001 ? "The peak carbon shifts differ by less than 0.001 Å." :
        "At this pose, the largest carbon shift is "+fmt(Math.abs(d))+" Å smaller on "+label(names[Number(d>0)])+".";
    }
    text("paired",prose);
  }
  function details() {
    const q=trial, o=q.observed;
    $("source").value=q.source;
    $("position").value=q.position;
    text("current-position",q.position+" / 15");
    $("prev").disabled=q.position===0;
    $("next").disabled=q.position===15;
    mark("phase",q.alignment);
    mark("side",q.direction);
    mark("target",q.drawing);
    $("movie").href="alignment.html#"+[q.source,q.position,q.direction,q.alignment,"first-peak"].join("/");
    const ps=Number(q.time_ps.toFixed(5));
    text("launch",label(q.source)+" reached "+fmt(q.rigid_nN)+" nN at "+ps+" ps.");
    const excluded=frozen.rows[q.id].reasons.length>0;
    text("current-gear",label(q.drawing)+" at those angles");
    $("warning").hidden=!excluded;
    text("warning",excluded?"The isolated shapes come too close at this pose. Use them as a geometric reference only. Their frozen force is excluded.":"");
    $("unavailable").hidden=!!o;
    $("legend").hidden=$("metrics").hidden=$("download").hidden=!o;
    for(const b of buttons("state")) b.disabled=!o && b.dataset.state==="held";
    for(const b of buttons("camera")) b.disabled=!o && b.dataset.camera==="section";
    if(o) {
      text("shift",fmt(o.follower.max_carbon_A)+" Å");
      text("rms",fmt(o.follower.rms_carbon_A)+" Å");
      text("frozen",excluded?"—":fmt(frozen.rows[q.id].support)+" nN");
      text("location","Follower · site "+o.follower.carbon_site);
      text("force",fmt(o.held_nN)+" nN");
      text("energy",signed(o.excess_eV)+" eV");
    } else {
      const why=q.flags.includes("start_gap") ? "The initial gap was too small." :
        q.flags.includes("stop") ? "The solver stopped outside tolerance." : "The hold failed a check.";
      text("unavailable",why+" Only the reference shape is shown.");
    }
    table();
  }
  function choose(write=true,reset=false) {
    trial=book.get(key(selected));
    const {n,driver,elements}=parts.get(trial.drawing);
    reference=rotate(trial);
    const o=trial.observed;
    shift=o ? decode(o.shift,n) : null;
    if(o) {
      checkPeak(o.driver,0,driver,elements);
      checkPeak(o.follower,driver,n-driver,elements);
    } else if(camera==="section") {
      camera="teeth";
      reset=true;
    }
    state=o?desired:"separate";
    details();
    updateCamera(reset);
    if(write) storeLink();
  }

  // The CSV uses the same quantized vectors as the viewer. The comparison
  // table uses the original unrounded results, including for the peak site.
  function download() {
    if(!shift) return;
    const q=trial, p=parts.get(q.drawing);
    const rows=["contact,source,position,direction,alignment,drawing,time_ps,gear,site,element,reference_x_A,reference_y_A,reference_z_A,dx_A,dy_A,dz_A,shift_A"];
    for(let i=0;i<p.n;i++){
      const k=3*i, driver=i<p.driver;
      rows.push([q.id,q.source,q.position,q.direction,q.alignment,q.drawing,q.time_ps,
        driver?"driver":"follower",driver?i:i-p.driver,p.elements[i]===6?"C":"H",
        ...reference.subarray(k,k+3),shift[k].toFixed(4),shift[k+1].toFixed(4),
        shift[k+2].toFixed(4),magnitude(k).toFixed(8)].join(","));
    }
    const url=URL.createObjectURL(new Blob([rows.join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"}));
    const link=document.createElement("a");
    link.href=url;
    link.download="contact-"+q.id+"-"+key(q).replaceAll("/","-")+".csv";
    link.click();
    setTimeout(()=>URL.revokeObjectURL(url),20000);
  }
  let desired="held";
  function restore() {
    const fields=location.hash.slice(1).split("/");
    const item=book.get(fields.slice(0,5).join("/"));
    if(!item || fields.length>7) return false;
    const [view="teeth",display="held"]=fields.slice(5);
    if(!cameras.includes(view) || !states.includes(display)) return false;
    for(const field of Object.keys(selected)) selected[field]=item[field];
    camera=view;
    desired=display;
    choose(false,true);
    return true;
  }
  function init() {
    validate();
    scale();
    $("experiment-body").hidden=false;
    class ContactView extends window.nanoView.Viewer {
      reset() {
        super.reset();
        if(camera==="section"){
          this.tilt=this.turn=0;
          this.zoom=1.55;
        }
      }
    }
    viewer=new ContactView($("scene"),px=>{
      const length=[20,10,5,2,1,.5].find(x=>x*px<=102)||.5;
      text("ruler",length/10+" nm");
      $("ruler").style.width=(px*length)+"px";
      $("scene").style.setProperty("--focus-size",Math.max(12,2.52*px)+"px");
    });
    $("source").onchange=e=>{selected.source=e.target.value;choose();};
    $("position").oninput=e=>{selected.position=e.target.valueAsNumber;choose();};
    $("prev").onclick=()=>{selected.position--;choose();};
    $("next").onclick=()=>{selected.position++;choose();};
    for(const [field,attr] of [["alignment","phase"],["direction","side"],["drawing","target"]]){
      for(const b of buttons(attr)) b.onclick=()=>{selected[field]=b.dataset[attr];choose();};
    }
    for(const b of buttons("camera")) b.onclick=()=>{
      camera=b.dataset.camera;updateCamera(true);storeLink();
    };
    for(const b of buttons("state")) b.onclick=()=>{
      state=desired=b.dataset.state;updateCamera();storeLink();
    };
    $("closer").onclick=()=>viewer.magnify(1);
    $("wider").onclick=()=>viewer.magnify(-1);
    $("recenter").onclick=()=>viewer.reset();
    $("download").onclick=download;
    window.addEventListener("hashchange",restore);
    if(!restore()) choose(false,true);
  }
  try { init(); } catch(error) {
    $("experiment-body").hidden=true;
    $("problem").hidden=false;
    text("problem","The atomic positions could not be opened. Extract the complete gallery before opening this page.");
    console.error(error);
  }
})();
