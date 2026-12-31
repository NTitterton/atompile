// Recorded trajectories. No model, inference or integration runs in the browser.
(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const fine = "1.25fs", coarse = "5fs";
  const methods = ["unloaded","middle-minus","middle","middle-plus","nominal-minus","nominal","nominal-plus"];
  const names = ["both-34-042","ring-94"];
  const sides = ["cold_forward","cold_reverse"];
  const labels = {
    unloaded:"Let the follower settle with no applied torque.",
    middle:"Set it halfway between the loaded equilibria in both directions.",
    nominal:"Use the reference tooth alignment in every position."
  };
  const explanation = {
    completed:"motion ended early", ratio:"incorrect ratio", throughput:"output speed",
    settled:"speed outside the target range in the second half", support:"support force above 8 nN",
    clearance:"too little clearance", phase:"tooth slip limit", energy:"energy balance",
    supply:"supply above 80 eV", setup_support:"support force during setup",
    setup_clearance:"clearance during setup", setup_phase:"starting angle outside the limit",
    unseated:"no seated position"
  };
  const text = (id,value) => { $(id).textContent = value; };
  const fmt = (x,n=2) => Number.isFinite(x) ? x.toLocaleString("en-US", {
    minimumFractionDigits:n, maximumFractionDigits:n
  }).replace("-","−") : "—";
  function signed(x,n) {
    return (x > 0 ? "+" : "")+fmt(x,n);
  }
  function create(tag,value,css) {
    const node = document.createElement(tag);
    node.textContent = value;
    if (css) node.className = css;
    return node;
  }
  const all = selector => Array.from(document.querySelectorAll(selector));
  function pressed(attribute,active) {
    for (const b of all("[data-"+attribute+"]")) {
      b.setAttribute("aria-pressed",String(b.dataset[attribute]===active));
    }
  }
  const key = (name,j,way,m) => [name,j,way,m].join("/");
  const value = (q,step) => q.grades[step].windows;
  const maxForce = q => Math.max(...value(q,fine).map(w=>w.peak_nN));
  const series = $("series");
  const player = $("run");
  const marker = $("sample");
  let viewer, trial, frames, peak, line, cursor, project;
  let draw=names[0], position=0, side=sides[0], phase="middle", error="exact";
  let mode="pair", at=0, clock=0, highest;
  const book = new Map();
  function decode(raw) {
    const bytes = Uint8Array.from(atob(raw),ch=>ch.charCodeAt(0));
    if (bytes.length%32 || bytes.length<64 || bytes.length>20000) throw Error("Wrong sample count");
    const data = new DataView(bytes.buffer);
    const rows = [];
    for (let p=0;p<bytes.length;p+=32) {
      const row = [0,8,16,24].map(k=>data.getFloat64(p+k,true));
      if (!row.every(Number.isFinite) || row[3]<0 || (p ? row[0]<=rows.at(-1)[0] : row[0]!==0)) {
        throw Error("Inconsistent sample");
      }
      rows.push(row);
    }
    return rows;
  }

  function validate(data) {
    if (data.version!=="gallery-alignment-1" || data.runs.length!==448 || data.stride_ps!==3.5) {
      throw Error("Unexpected panel");
    }
    for (const record of data.runs) {
      const id = key(record.drawing,record.position,record.direction,record.setting);
      if (book.has(id)) throw Error("Repeated launch");
      for (const dt of [coarse,fine]) {
        const windows = value(record,dt);
        const complete = windows.length===3 && windows.every(w=>w.ok);
        if (!windows.length || windows.length>3 || complete!==record.grades[dt].passed ||
            windows.some(w=>!Number.isFinite(w.peak_nN) || w.ok !== (w.reasons.length===0))) {
          throw Error("Invalid interval grades");
        }
      }
      if (record.passed!==(record.grades[fine].passed && record.grades[coarse].passed)) {
        throw Error("Invalid paired grade");
      }
      book.set(id,record);
    }
    for (const name of names) {
      const pair = window.nanoView.designs[name];
      if (pair.mass_mDa!==data.drawings[name].mass_mDa ||
          pair.follower.atoms+window.nanoGallery.driver.atoms!==data.drawings[name].atoms) {
        throw Error("Mismatched coordinates");
      }
      for (const way of sides) for (let j=0;j<16;j++) for (const m of methods) {
        if (!book.has(key(name,j,way,m))) throw Error("Missing launch");
      }
    }
    highest = Math.max(10,Math.ceil(Math.max(...data.runs.map(maxForce))*1.1));
  }

  function graph() {
    const width = series.clientWidth, height = series.clientHeight;
    if (!width || !height || !frames) return;
    const x0=8,x1=width-69,y0=height-24,y1=8;
    const x=t=>x0+(x1-x0)*t/2016;
    const y=f=>y0-(y0-y1)*f/highest;
    const drawSvg=(tag,attrs,label="")=>{
      const node=document.createElementNS("http://www.w3.org/2000/svg",tag);
      for (const [k,v] of Object.entries(attrs)) node.setAttribute(k,v);
      node.textContent=label;
      series.append(node);
      return node;
    };
    series.replaceChildren();
    series.setAttribute("viewBox","0 0 "+width+" "+height);
    const limit=8;
    for(const t of [0,672,1344,2016]){
      const col=x(t);
      drawSvg("path",{class:"grid",d:"M"+col+" "+y1+"V"+y0});
      drawSvg("text",{x:col,y:height-5,"text-anchor":t===0?"start":"middle"},t===2016?"2016 ps":String(t));
    }
    drawSvg("path",{class:"grid",d:"M"+x0+" "+y0+"H"+x1});
    drawSvg("text",{x:x1+10,y:y0+1},"0 nN");
    drawSvg("path",{class:"stop",d:"M"+x0+" "+y(limit)+"H"+x1});
    drawSvg("text",{x:x1+10,y:y(limit)+4,class:"stop-label"},"8 nN");
    drawSvg("path",{class:"trace",d:frames.map(([t,,,f],i)=>(i?"L":"M")+x(t)+" "+y(f)).join("")});
    drawSvg("circle",{class:"peak-dot",r:4.3,cx:x(peak[0]),cy:y(peak[3])});
    line=drawSvg("path",{class:"pointer"});
    cursor=drawSvg("circle",{class:"marker",r:4.6});
    project=([t,,,f])=>{
      const X=x(t);
      line.setAttribute("d","M"+X+" "+y0+"V"+y1);
      cursor.setAttribute("cx",X);
      cursor.setAttribute("cy",y(f));
    };
    project(frames[at]);
    series.setAttribute("aria-label","Support force over time. Maximum "+fmt(peak[3],3)+
      " nanonewtons at "+fmt(peak[0],3)+" picoseconds. Dashed limit of 8 nanonewtons.");
  }

  function sample(i,playing=false) {
    at=i;
    const row=frames[at];
    viewer.pose(row,playing);
    marker.value=String(at);
    marker.setAttribute("aria-valuetext",fmt(row[0],5)+" picoseconds, "+fmt(row[3],3)+" nanonewtons");
    text("time",fmt(row[0],1)+" ps");
    text("instant",fmt(row[3],3)+" nN");
    const turns=(row[2]-frames[0][2])/(2*Math.PI);
    text("caption","Output "+fmt(turns,3)+" turns · Peak "+fmt(peak[3],3)+" nN at "+fmt(peak[0],2)+
      " ps · Dashed limit 8 nN");
    if (project) project(row);
    if (!playing) caption();
  }

  function caption() {
    const s = clock ? "Pause" : at===frames.length-1 ? "Replay" : "Play";
    text("action",s);
    $("shape").setAttribute("d",clock?"M4 3h6v18H4zM14 3h6v18h-6z":"M6 4v16l14-8z");
    player.setAttribute("aria-label",s+" launch");
  }
  function stop() {
    if (clock) {
      cancelAnimationFrame(clock);
      clock=0;
      viewer.redraw();
    }
    if (frames) caption();
  }
  function play() {
    if(clock) { stop(); return; }
    const start=performance.now(), first=at===frames.length-1 ? 0 : at;
    const last=frames.length-1;
    function tick(now) {
      const target = frames[first][0]+Math.max(0,now-start)*.084;
      let next=at;
      while (next<last && frames[next+1][0]<=target) next++;
      if(next===last) { stop(); sample(next); return; }
      if(next!==at) sample(next,true);
      clock=requestAnimationFrame(tick);
    }
    sample(first,true);
    clock=requestAnimationFrame(tick);
    caption();
  }
  function go(row,bring=false){
    stop();
    sample(frames.indexOf(row));
    if(bring) {
      $("simulation").scrollIntoView({block:"center"});
      marker.focus({preventScroll:true});
    }
  }
  function gradeMessages(w,detail=false) {
    const why=w.reasons.map(s=>{
      if(detail && s==="settled") {
        return "second-half speed "+fmt(w.speed*100,2)+"% of target (pass range 90–110%)";
      }
      return explanation[s]||s;
    });
    if (w.status!=="completed") why.unshift(w.status);
    return why.join(", ");
  }
  function intervalPanels() {
    const root=$("intervals");
    root.replaceChildren();
    const failures=new Set();
    let firstFail=3;
    for (let i=0;i<3;i++) {
      const row=create("div","","interval");
      const side=create("div","");
      side.append(create("h3",String(i*672)+"–"+String((i+1)*672)+" ps"));
      const small=value(trial,fine)[i];
      if(small) {
        const jump=create("button","Peak at "+fmt(small.peak_ps,2)+" ps","jump");
        jump.type="button";
        jump.setAttribute("aria-label","View interval "+(i+1)+" peak at "+fmt(small.peak_ps,2)+" ps");
        jump.onclick=()=>go(frames.find(f=>f[0]===small.peak_ps),true);
        side.append(jump);
      }
      const readings=create("div","");
      for (const step of [coarse,fine]) {
        const w=value(trial,step)[i];
        const r=create("div","","measurement");
        r.append(create("span",step.slice(0,-2)+" fs"));
        if (w) {
          r.append(create("strong",w.ok?"Pass":"Fail",w.ok?"succeeded":"failed"),
              create("span",fmt(w.peak_nN,3)+" nN"),
              create("span",w.mean_torque_pN_nm===null?"—":fmt(w.mean_torque_pN_nm,1)+" pN nm"));
          if (!w.ok) {
            firstFail=Math.min(firstFail,i);
            if(i===firstFail)failures.add(gradeMessages(w));
            r.append(create("p",gradeMessages(w,true)));
          }
        } else {
          r.append(create("span","Stopped"));
        }
        readings.append(r);
      }
      row.append(side,readings);
      root.append(row);
    }
    text("pick","Position "+position+" · "+(side===sides[0]?"Forward":"Reverse"));
    $("judgement").className=trial.passed?"ok":"no";
    text("judgement",trial.passed?"All three intervals pass.":"Interval "+(firstFail+1)+" fails.");
    const short=[...failures].join(" and ");
    text("reason",trial.passed?"The same start passed at both step sizes.":short.charAt(0).toUpperCase()+short.slice(1)+".");
    text("current","At release, the wheel is "+signed(trial.phase_deg,3)+"° from nominal. Setup adds "+
      fmt(trial.setup_eV,4)+" eV to the first interval’s supply.");
  }

  function change(writeLink=true) {
    stop();
    const m=phase!=="unloaded" && error!=="exact" ? phase+"-"+error : phase;
    pressed("phase",phase);
    pressed("side",side);
    pressed("error",phase==="unloaded"?"":error);
    for (const b of all("[data-error]")) b.disabled=phase==="unloaded";
    const previous=frames?.[at]?.[0] ?? 0;
    trial=book.get(key(draw,position,side,m));
    frames=decode(trial.frames);
    for(const w of value(trial,fine)){
      if(!frames.some(f=>f[0]===w.peak_ps && f[3]===w.peak_nN)) throw Error("Missing support peak");
    }
    peak=frames.reduce((a,b)=>a[3]>=b[3]?a:b);
    marker.max=String(frames.length-1);
    $("drawing").value=draw;
    const record=window.nanoAlignment.drawings[draw];
    if(viewer.key!==draw) viewer.select(draw,mode);
    const pos=all("[data-position]");
    let passed=0;
    for (const b of pos) {
      const j=Number(b.dataset.position);
      const choice=book.get(key(draw,j,side,m));
      if(choice.passed) passed++;
      b.className="mark "+(choice.passed?"ok":"no");
      b.setAttribute("aria-pressed",String(j===position));
      b.setAttribute("aria-label","Position "+j+", "+(choice.passed?"passes":"fails"));
    }
    const total=passed+pos.filter((_,i)=>book.get(key(draw,i,sides[1-sides.indexOf(side)],m)).passed).length;
    text("passes",passed+"/16 here · "+total+"/32 overall");
    const label=draw===names[0]?"Six-carbon repair":"Regular interior";
    text("mass",label+" · "+fmt(record.mass_mDa/1000,3)+" Da");
    text("setting",labels[phase]+(phase==="unloaded"?" No adjustment.":" Shift from rest "+signed(trial.shift_deg,3)+"°."));
    text("atoms",fmt(record.atoms,0)+" atoms");
    const title=$("drawing").selectedOptions[0].textContent;
    $("scene").setAttribute("aria-label",title+" from position "+position+". Drag to turn the drawing.");
    intervalPanels();
    const hasContact=m==="middle" || m==="unloaded";
    $("bend").hidden=!hasContact;
    if(hasContact) $("hold").href="deflection.html#"+key(draw,position,side,m)+"/"+draw;

    const closest=frames.reduce((j,row,i)=>Math.abs(previous-row[0])<Math.abs(previous-frames[j][0]) ? i : j,0);
    project=null;
    sample(closest);
    graph();
    if(writeLink) {
      // Browsers may disallow rewriting a file URL. Navigation is optional.
      try { history.replaceState(null,"","#"+key(draw,position,side,m)); } catch {}
    }
  }
  function restore() {
    const path=location.hash.slice(1);
    const visit=path.endsWith("/first-peak");
    const found=book.get(visit ? path.slice(0,-"/first-peak".length) : path);
    if(!found)return false;
    const parts=found.setting.split("-");
    draw=found.drawing;
    position=found.position;
    side=found.direction;
    phase=parts[0];
    error=parts[1]||"exact";
    change(false);
    if(visit) go(frames.find(f=>f[0]===value(trial,fine)[0].peak_ps));
    return true;
  }
  function download() {
    const source=window.nanoAlignment;
    const data={
      ...trial,frames,columns:source.columns,
      sampling:"Radian rotations from the reference XYZ. Support is the magnitude in nN. Fine trajectory at 1.25 fs. Regular observations every 3.5 ps, plus peak force and endpoint of each interval.",
      method:"Simulated rigid gears. Both time steps must pass in every interval. Preparation is charged once. See the alignment study and its limitations.",
      protocol_sha256:source.protocol,measurements_sha256:source.source,archive_sha256:source.archive,
      sampling_script_sha256:source.script,
      study:"https://github.com/NTitterton/atompile/blob/main/docs/angle-tolerance.md",
      credit:"nanoLLM and AtomPile. New simulated data CC BY 4.0. Original CAD by Tom Moore. See NOTICE.md for credits."
    };
    const url=URL.createObjectURL(new Blob([JSON.stringify(data)+"\n"],{type:"application/json"}));
    const link=document.createElement("a");
    link.href=url;
    link.download=[draw,position,side,trial.setting].join("-")+".json";
    link.click();
    setTimeout(()=>URL.revokeObjectURL(url),20000);
  }

  function init() {
    validate(window.nanoAlignment);
    $("experiment-body").hidden=false;
    viewer=new window.nanoView.Viewer($("scene"),px=>{
      const length=px*20>100?(px*10>100?5:10):20;
      text("ruler",length/10+" nm");
      $("ruler").style.width=(px*length)+"px";
    });
    for(let j=0;j<16;j++){
      const b=create("button",String(j));
      b.type="button";
      b.dataset.position=String(j);
      b.onclick=()=>{position=j;change();};
      $("positions-grid").append(b);
    }
    for (const b of all("[data-phase]")) b.onclick=()=>{
      phase=b.dataset.phase;
      if(phase==="unloaded")error="exact";
      change();
    };
    for (const b of all("[data-error]")) b.onclick=()=>{error=b.dataset.error;change();};
    for (const b of all("[data-side]")) b.onclick=()=>{side=b.dataset.side;change();};
    for (const b of all("[data-camera]")) b.onclick=()=>{
      mode=b.dataset.camera;
      pressed("camera",mode);
      viewer.select(draw,mode);
      viewer.pose(frames[at]);
    };
    $("closer").onclick=()=>viewer.magnify(1);
    $("wider").onclick=()=>viewer.magnify(-1);
    $("recenter").onclick=()=>viewer.reset();
    player.onclick=()=>clock ? stop() : play();
    $("peak").onclick=()=>go(peak);
    $("see-start").onclick=()=>go(frames[at],true);
    $("download").onclick=download;
    marker.oninput=()=>{ stop(); sample(Number(marker.value)); };
    $("drawing").onchange=event=>{draw=event.target.value;change();};
    document.addEventListener("visibilitychange",()=>{ if(document.hidden) stop(); });
    window.addEventListener("pagehide",stop);
    window.addEventListener("hashchange",restore);
    if(!restore())change(false);
    new ResizeObserver(graph).observe(series);
  }

  try { init(); } catch (e) {
    $("experiment-body").hidden=true;
    $("problem").hidden=false;
    text("problem","The launch records could not be opened. Extract the full gallery before opening this page.");
    console.error(e);
  }
})();
