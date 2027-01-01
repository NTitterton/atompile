// Every frame is a measured static endpoint in the same local atom order.
(() => {
  "use strict";
  const data = window.nanoReturns;
  const $ = name => document.getElementById(name);
  const text = (id,value) => $(id).textContent=value;
  const fmt = (v,n=0) => v.toLocaleString("en-US",{
    minimumFractionDigits:n,maximumFractionDigits:n
  }).replace("-","−");
  const by = name => Array.from(document.querySelectorAll("[data-"+name+"]"));
  const stateNames = {zero:"Before",on:"Loaded",off:"Released"};
  const views = ["wheel","patch","site"];
  const stateKeys = Object.keys(stateNames);
  const ids = ["half.26+","fifth.26+","half.37+","half.26-","half.37-"];
  const hue = [[.50,.59,.674],[.12,.25,.80],[.97,.59,.145],[.84,.23,.11]];
  const tint = d => hue[+(d>=.01) + +(d>=.05) + +(d>=.1)];
  const key = (entry,state) => state==="zero" ? "zero" : entry.key+(state==="on"?".on":"");
  const load = entry => {
    const [u,v,s]=entry.key.split(".")[1];
    return u+"–"+v+" "+(s==="-"?"−":"+");
  };
  const atoms = 10095;
  const follower = "four-04-07-14-15";
  const arrow = (n,k) => (n>0?"+":"")+fmt(n,k);
  const summary = n => n!==0 && n<1e-6 ? "<0.000001" : fmt(n,5);
  const unit = n => n===0 ? "0 Å" : n<1e-6 ? "under 0.000001 Å" : fmt(n,n<.0001?7:5)+" Å";
  const labels = ["zero",...ids.flatMap(id=>[id,id+".on"])];
  const frames = new Map(), changes = new Map(), tallies = new Map();
  const bond = Array.from({length:atoms},()=>[]);
  const all = Array.from(bond.keys());
  const siteName = i => (elements[i]===1?"Hydrogen ":"Carbon ")+i;
  let elements,center,viewer,drawn,show,change,scale;
  let trial,state="off",view="wheel",site=6046;
  let lastView,down=null;

  function decode(value,Type,count) {
    const bytes=Uint8Array.from(atob(value),c=>c.charCodeAt(0));
    const size=Type.BYTES_PER_ELEMENT;
    if(bytes.length!==size*count) throw Error("Wrong state length");
    if(size>1 && new Uint8Array(new Uint16Array([1]).buffer)[0]!==1) {
      for(let i=0;i<bytes.length;i+=size) bytes.subarray(i,i+size).reverse();
    }
    return new Type(bytes.buffer);
  }

  function xyz(buffer,i) {
    return [buffer[6*i],buffer[6*i+1],buffer[6*i+2]];
  }

  function prepare() {
    if(data.version!=="gallery-returns-1" || data.drawing!==follower || data.atoms!==atoms ||
      data.sites.length!==86 || data.context.length!==169 || Object.keys(data.states).length!==11 ||
      data.trials.length!==5 || data.trials.some((q,i)=>q.key!==ids[i])) throw Error("Unexpected study");
    elements=decode(data.numbers,Uint8Array,atoms);
    const edges=decode(data.bonds,Uint16Array,14931*2);
    for(let i=0;i<edges.length;i+=2) {
      const a=edges[i],b=edges[i+1];
      if(a===b || a>=atoms || b>=atoms) throw Error("Wrong bond");
      bond[a].push(b);
      bond[b].push(a);
    }
    if(!all.every(i=>(elements[i]===6 && bond[i].length===4) ||
        (elements[i]===1 && bond[i].length===1))) throw Error("Changed elements");
    for(const label of labels) {
      const current=decode(data.states[label],Float64Array,6*atoms);
      if(!current.every(Number.isFinite)) throw Error("Invalid coordinates");
      frames.set(label,current);
      const base=frames.get("zero");
      const moved=Float64Array.from(all,i=>{
        const j=6*i;
        return Math.hypot(current[j]-base[j],current[j+1]-base[j+1],current[j+2]-base[j+2]);
      });
      changes.set(label,moved);
      const selected=all.filter(i=>moved[i]>=.05);
      const max=Math.max(...moved);
      tallies.set(label,{count:selected.length,max});
      if(label!=="zero" && (Math.abs(data.profiles[label].max_A-max)>1e-10 ||
          !Number.isFinite(data.profiles[label].max_A))) throw Error("Changed shift");
      if(ids.slice(0,3).includes(label) && selected.join()!=data.sites.join()) {
        throw Error("Different active sites");
      }
    }
    const base=frames.get("zero");
    const region=all.filter(i=>data.sites.some(j=>{
      const a=i*6,b=j*6;
      return (base[a]-base[b])**2+(base[a+1]-base[b+1])**2+(base[a+2]-base[b+2])**2<=16;
    }));
    if(region.join()!==data.context.join()) throw Error("Unexpected neighborhood");
    center=[0,1,2].map(k=>{
      const p=data.sites.map(i=>base[6*i+k]);
      return (Math.min(...p)+Math.max(...p))/2;
    });
  }

  function item(id,word) {
    const el=document.createElement(id);
    if(word!==undefined) el.textContent=word;
    return el;
  }

  function table() {
    data.trials.forEach(t=>{
      const n=t.levels.length;
      $("path").add(new Option(load(t)+" · "+n+" steps",t.key));
      const tr=item("tr"),name=item("th"),link=item("button",load(t));
      const stat=tallies.get(t.key);
      link.type="button";
      link.setAttribute("aria-label","Show "+load(t)+" in "+n+" steps");
      link.onclick=()=>{trial=t;state="off";refresh();$("path").focus({preventScroll:true});
        $("stage").scrollIntoView({block:"start"});};
      name.scope="row";
      name.append(link);
      tr.append(name,item("td",n),item("td",stat.count),item("td",summary(stat.max)));
      $("cases").append(tr);
    });
  }

  // The two camera modes have zero roll. Use the same orthographic transform
  // as the sphere renderer for the locator and pick the frontmost sphere.
  function project(x,y,z) {
    const a=Math.cos(viewer.tilt),b=Math.sin(viewer.tilt);
    const u=Math.cos(viewer.turn),v=Math.sin(viewer.turn);
    return [u*x+b*v*y+a*v*z,a*y-b*z,-v*x+b*u*y+a*u*z];
  }
  function origin() {
    return view==="wheel" ? [0,0,0] : view==="patch" ? center : xyz(frames.get("zero"),site);
  }
  function at(i) {
    const j=6*i,o=origin();
    return [show[j]-o[0],show[j+1]-o[1],show[j+2]-o[2]];
  }
  const size = i => elements[i]===1 ? .69 : .94;

  function mark(px) {
    scale=px;
    const length=[50,20,10,5,2,1,.5].find(v=>px*v<=108)||.5;
    const scene=$("scene"), ring=$("marker");
    text("ruler",length/10+" nm");
    $("ruler").style.width=length*px+"px";
    const pick=view==="wheel"?center:at(site);
    const [u,v]=project(...pick);
    const x=scene.clientWidth/2+px*u,y=scene.clientHeight/2-px*v;
    const diameter=px*2*(view==="wheel"?8.3:size(site)+.22);
    ring.hidden=(view==="patch" && !drawn.includes(site)) || x<0 || y<0 ||
      x>scene.clientWidth || y>scene.clientHeight;
    ring.style.left=x+"px";
    ring.style.top=y+"px";
    ring.style.width=ring.style.height=Math.max(diameter,12)+"px";
  }
  function point(e) {
    if(!scale) return;
    const r=$("scene").getBoundingClientRect();
    const x=(e.clientX-r.left-r.width/2)/scale,y=(r.top+r.height/2-e.clientY)/scale;
    let best=-Infinity,id;
    for(const i of drawn) {
      const [u,v,z]=project(...at(i));
      const edge=size(i)**2-(u-x)**2-(v-y)**2;
      if(edge<0) continue;
      const front=z+Math.sqrt(edge);
      if(front>best) {best=front;id=i;}
    }
    if(id!==undefined) pick(id);
  }
  function paint(shouldReset) {
    const around=[site,...bond[site]];
    drawn=view==="wheel"?all:view==="patch"?data.context:
      Array.from(new Set([...around,...around.flatMap(i=>bond[i])]));
    const offset=view==="wheel"?[81.5,0,-5.75]:[31,0,-3];
    const points=[];
    for(const i of drawn) {
      const [x,y,z]=at(i);
      points.push(x+offset[0],y+offset[1],z+offset[2],size(i),...tint(change[i]));
    }
    viewer.view=view==="wheel"?"face":"teeth";
    if(shouldReset || view!==lastView) viewer.reset();
    lastView=view;
    viewer.driverCount=0;
    viewer.atoms=new Float32Array(points);
    viewer.pose(null);
    text("atoms",fmt(drawn.length)+" atoms");
    $("scene").setAttribute("aria-label",view+", "+stateNames[state]+", load "+load(trial)+
      ". "+fmt(drawn.length)+" atoms. Drag to rotate. Pick an atom to see its neighbors.");
    $("marker").hidden=true;
  }

  function download() {
    const k=key(trial,state);
    const fingerprint=data.hashes[k];
    const base=frames.get("zero");
    const csv=[
      "drawing,state,state_sha256,load_pN_nm,site,element,x_A,y_A,z_A,"+
      "bare_fx_eV_A,bare_fy_eV_A,bare_fz_eV_A,dx_A,dy_A,dz_A,shift_A,neighbors"
    ];
    const level=state==="on"?trial.levels[trial.levels.length-1]:0;
    const num=x=>Object.is(x,-0)?"-0":String(x);
    for(const i of all) {
      const off=6*i;
      const now=Array.from(show.subarray(off,off+6));
      const delta=now.slice(0,3).map((v,j)=>v-base[off+j]);
      csv.push([data.drawing,k,fingerprint,level,i,elements[i]===6?"C":"H",
        ...now.map(num),...delta.map(num),num(change[i]),bond[i].join(" ")].join(","));
    }
    const blob=new Blob([csv.join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"});
    const a=item("a");
    a.href=URL.createObjectURL(blob);
    a.download=follower+"-"+k.replaceAll("+","plus").replaceAll("-","minus")+".csv";
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(()=>URL.revokeObjectURL(a.href),30000);
  }

  function neighborsOf(i) {
    function distance(values,j) {
      const a=xyz(values,i),b=xyz(values,j);
      return Math.hypot(...a.map((x,k)=>x-b[k]));
    }
    text("bond-context",siteName(i)+" · "+stateNames[state]);
    const rows=bond[i].map(j=>{
      const len=distance(show,j),delta=len-distance(frames.get("zero"),j);
      const tr=item("tr"),th=item("th"),button=item("button",(elements[j]===6?"C":"H")+j);
      th.scope="row";
      button.type="button";
      button.setAttribute("aria-label","Find "+siteName(j).toLowerCase());
      button.onclick=()=>{pick(j);$("bonds").querySelector("summary").focus({preventScroll:true});};
      th.append(button);
      const diff=delta===0?"0":Math.abs(delta)<.00001?"≈0":arrow(delta,5);
      tr.append(th,item("td",fmt(len,5)),item("td",diff));
      return tr;
    });
    $("nearby").replaceChildren(...rows);
  }

  function updateInfo() {
    const {count,max}=tallies.get(key(trial,state));
    const delta=trial.return_eV;
    $("path").value=trial.key;
    text("torque",trial.levels.map(x=>fmt(x)).join(" → ")+" → 0 pN nm");
    text("largest","Wheel peak "+unit(max));
    text("verdict",trial.returned?"Returned to the starting shape.":"Settled into a different shape.");
    $("verdict").dataset.return=trial.returned?"yes":"no";
    text("count-title",stateNames[state]+" · shifted ≥0.05 Å");
    text("total",fmt(count));
    text("twist",fmt(trial.twist_mdeg,3)+" mdeg");
    text("energy",Math.abs(delta)<1e-5?"|ΔE| <0.00001 eV":arrow(delta,5)+" eV");
    $("index").value=site;
    const label=siteName(site)+" · "+unit(change[site])+" from its start.";
    text("identity",label);
    neighborsOf(site);
    const note=view==="wheel"?"The ring marks the affected patch.":
      view==="site"?"The ring marks "+siteName(site).toLowerCase()+". Atoms up to two bonds away are shown.":
      drawn.includes(site)?"The ring marks "+siteName(site).toLowerCase()+" in the patch.":
      "Site "+site+" lies outside this patch.";
    text("caption",note+" Colors show distance from the starting position. Displacements are at actual scale.");
    for(const b of by("state")) b.setAttribute("aria-pressed",b.dataset.state===state);
    for(const b of by("view")) b.setAttribute("aria-pressed",b.dataset.view===view);
    [...$("cases").children].forEach((row,i)=>{
      const match=trial===data.trials[i];
      row.classList.toggle("active",match);
      row.querySelector("button").setAttribute("aria-pressed",match);
    });
  }

  function pick(n) {
    if(!Number.isInteger(n) || n<0 || n>=atoms) return;
    site=n;
    view="site";
    refresh(true);
  }

  function refresh(reset=false) {
    const label=key(trial,state);
    show=frames.get(label);
    change=changes.get(label);
    paint(reset);
    updateInfo();
    const path="#"+[trial.key,state,view,site].join("/");
    if(location.hash!==path) {
      try { history.replaceState(null,"",path); } catch { /* Some file viewers lock history. */ }
    }
  }

  function route() {
    const [k,s,v,index]=location.hash.slice(1).split("/");
    trial=data.trials[ids.indexOf(k)]||data.trials[0];
    state=stateKeys.includes(s)?s:"off";
    view=views.includes(v)?v:"wheel";
    site=/^\d{1,5}$/.test(index) && +index<atoms? +index:6046;
    refresh(true);
  }

  function start() {
    prepare();
    table();
    const node=$("scene");
    class Detail extends window.nanoView.Viewer {
      reset() {
        super.reset();
        if(view!=="wheel") {
          this.zoom=view==="patch"?1.71:3.85;
          this.tilt=.18;
          this.turn=-.24;
          this.redraw();
        }
      }
    }
    viewer=new Detail(node,mark);
    $("experiment-body").hidden=false;
    $("path").onchange=e=>{trial=data.trials[ids.indexOf(e.target.value)];refresh();};
    $("pick").onsubmit=e=>{e.preventDefault();pick($("index").valueAsNumber);};
    $("download").onclick=download;
    $("closer").onclick=()=>viewer.magnify(1);
    $("wider").onclick=()=>viewer.magnify(-1);
    $("recenter").onclick=()=>viewer.reset();
    for(const b of by("state")) b.onclick=()=>{state=b.dataset.state;refresh();};
    for(const b of by("view")) b.onclick=()=>{view=b.dataset.view;refresh();};
    for(const b of by("atom")) b.onclick=()=>pick(Number(b.dataset.atom));
    node.addEventListener("pointerdown",e=>{down=e.isPrimary && !e.button?e:null;});
    node.addEventListener("pointermove",e=>{
      if(down && Math.hypot(e.clientX-down.clientX,e.clientY-down.clientY)>4) down=null;
    });
    node.addEventListener("pointercancel",()=>{down=null;});
    node.addEventListener("pointerup",e=>{
      if(down && e.pointerId===down.pointerId &&
          Math.hypot(e.clientX-down.clientX,e.clientY-down.clientY)<=4) point(e);
      down=null;
    });
    window.addEventListener("hashchange",route);
    route();
  }

  try { start(); }
  catch(error) {
    console.error(error);
    $("experiment-body").hidden=true;
    text("problem","Could not read the five load paths. Open this page from a complete copy of the gallery.");
    $("problem").hidden=false;
  }
})();
