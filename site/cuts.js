// A drawing is reconstructed only for candidates that passed the geometry screen.
(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const set = (id, value) => { $(id).textContent = value; };
  const number = (x,n=3) => Number(x).toLocaleString("en-US",{
    minimumFractionDigits:n,maximumFractionDigits:n
  });
  const words = ids => ids.join(", ");
  const token = ids => ids.join("-");
  const data = window.nanoCuts, scene = window.nanoView;
  const groups = ["one","two","three","four"];
  const signs = ["04+","04-","15+","15-","26+","26-","37+","37-"];
  const players = {
    league:"GPT-OSS self-play", base:"base GPT-OSS", springs:"spring search",
    direct:"GPT-OSS trained against a uniform opponent", prior:"the prior", supervised:"supervised GPT-OSS",
    unrounded:"unrounded loss"
  };
  const byPath = new Map(), nominated = new Map(), controls = [], leaders = [];
  const loads=window.nanoCutLoads, measured=new Map(), book=new Map();
  const orderNames=["league","base","springs","prior"];
  let scoreFilter=null;
  const ink = getComputedStyle(document.documentElement);
  const color = name => ink.getPropertyValue("--"+name).trim();
  let viewer, original, current, preview, selected = [], active = 15;
  let guest = "league", comparing = false, rotating = false, lastScale = 1;
  let rendered = null;

  function atomTable(part) {
    const indices = scene.ids(part);
    const z = Uint8Array.from(indices,id=>scene.z[id]);
    const xyz = new Float64Array(3*z.length);
    indices.forEach((id,i)=>xyz.set(scene.xyz.subarray(3*id,3*id+3),3*i));
    return {z,xyz,bonds:scene.edges(part)};
  }

  function restored(change) {
    const drop = new Set(change.drop);
    const extra = new Map(change.add.map(([a,b],k)=>[a,[b,k]]));
    const xyz = new Float64Array(3*change.sites), z = new Uint8Array(change.sites);
    const remap = new Int32Array(original.z.length).fill(-1);
    const caps = new DataView(Uint8Array.from(atob(change.xyz),ch=>ch.charCodeAt(0)).buffer);
    let j=0;
    for (let i=0; i<z.length; i++) {
      if (extra.has(i)) {
        const k=extra.get(i)[1];
        z[i]=1;
        for (let axis=0; axis<3; axis++) xyz[3*i+axis]=caps.getFloat64(24*k+8*axis,true);
      } else {
        while (drop.has(j)) j++;
        z[i]=original.z[j];
        xyz.set(original.xyz.subarray(3*j,3*j+3),3*i);
        remap[j++]=i;
      }
    }
    if (z.length!==original.z.length-drop.size+extra.size || z.includes(0)) {
      throw Error("Missing parent sites");
    }
    const kept = [];
    for (let i=0; i<original.bonds.length; i+=2) {
      const a=remap[original.bonds[i]], b=remap[original.bonds[i+1]];
      if (a>=0 && b>=0) kept.push(a,b);
    }
    // H caps are at the end of both lists in the original bond order.
    const bonds=new Uint16Array(kept.length+2*extra.size);
    let k=0;
    for(let i=0; i<bonds.length; i+=2) {
      const h=z.length-(bonds.length-i)/2;
      if(extra.has(h)) {
        bonds[i]=extra.get(h)[0]; bonds[i+1]=h;
      } else {
        bonds[i]=kept[k++]; bonds[i+1]=kept[k++];
      }
    }
    if(k!==kept.length) throw Error("Cap order changed");
    return {z,xyz,bonds};
  }

  function svg(tag,attributes) {
    const node=document.createElementNS("http://www.w3.org/2000/svg",tag);
    for(const [key,value] of Object.entries(attributes)) node.setAttribute(key,value);
    return node;
  }

  function fits(list) {
    return data.candidates.some(candidate=>list.every(i=>candidate.paths.includes(i)));
  }

  function matching(player,group) {
    return Object.values(data.players).find(job=>job.group===group && job.players.includes(player));
  }

  function selectPaths(list,player="custom",keepHash=true) {
    const clean = [...new Set(list)].sort((a,b)=>a-b);
    if (clean.length!==list.length || !fits(clean)) throw Error("Unknown cutting plan");
    selected=clean;
    comparing=false;
    if(player!=="custom" && player!=="original") guest=player;
    $("source").value=list.length ? player : "original";
    current=byPath.get(token(clean)) || null;
    preview=current?.change ? restored(current.change) : original;
    if(keepHash) {
      const key=clean.length ? token(clean) : "original";
      try {history.replaceState(null,"","#cuts-"+key);} catch {}
    }
    update();
  }

  function toggle(i) {
    active=i;
    const next=selected.includes(i) ? selected.filter(v=>v!==i) : [...selected,i];
    if(!fits(next)) {
      magnify(i);
      const other=selected.find(j=>data.conflicts.some(ids=>ids.includes(j)&&ids.includes(i)));
      if(other!==undefined) set("action","Chains "+i+" and "+other+" overlap or touch. Restore one before cutting the other.");
      else set("action",selected.length===4?"Restore a chain before choosing a fifth.":"This combination cannot reach a tested mass. Restore a chain to try another.");
      return;
    }
    selectPaths(next);
  }

  function choose(player,group) {
    if(player==="original") return selectPaths([],"original");
    const list=matching(player,group).paths;
    active=list.includes(15)?15:list[0];
    selectPaths(list,player);
  }

  function points() {
    const model=comparing ? original : preview;
    const a=model.xyz, z=model.z, atoms=new Float32Array(7*z.length);
    const removed = new Set(selected.flatMap(k=>data.chains[k].local));
    const caps = new Set(current?.change?.add.map(row=>row[0])||[]);
    for(let i=0; i<z.length; i++){
      const h=z[i]===1;
      const marked=model===original ? removed.has(i) : caps.has(i);
      const rgb=marked ? [.07,.18,1] : h ? [1,.64,.31] : [.97,.28,.085];
      atoms.set([a[3*i],a[3*i+1],a[3*i+2],h ? .73 : .99,...rgb],7*i);
    }
    viewer.atoms=atoms; viewer.driverCount=0;
    viewer.pose(null);
    $("compare").disabled=!current?.change;
    $("compare").setAttribute("aria-pressed",String(comparing));
    set("compare",comparing?"Show edits":"Show original");
    const state=(model===original ? "Original wheel" : "Cut wheel");
    const clue=comparing ? "Blue marks your cuts. Results and export show the edited pair." :
      !selected.length ? "The small input gear stays unchanged." :
      model===original ? "Blue marks the proposed cuts." : "Blue atoms are new hydrogen caps.";
    set("pose",state+" · "+number(z.length,0)+" atoms. "+clue);
  }

  // Distribute controls in angular order. At narrow widths a square track
  // fits twenty 44 px hit targets without putting them on top of the gear.
  function layout(px) {
    const box=$("workbench"), w=box.clientWidth, h=box.clientHeight;
    const side=Math.min(w,h), cx=w/2, cy=h/2;
    if(!side) return;
    lastScale=px;
    const nm=px*10>92 ? .5 : 1;
    $("scale").style.width=(nm*px*10)+"px";
    set("scale",nm+" nm");
    if(rotating) return;
    const anchors=data.chains.map(({center:[x,y]},i)=>({
      i,x:cx+(x-81.5)*px,y:cy-y*px,angle:Math.atan2(-y,x-81.5)
    })).sort((a,b)=>a.angle-b.angle);
    const radius=side/2-25, round=side>=458, slots=[];
    box.classList.toggle("square",!round);
    for(let i=0; i<20; i++){
      const a=i*Math.PI/10;
      if(round) slots.push([cx+radius*Math.cos(a),cy+radius*Math.sin(a)]);
      else {
        const t=(i%5)/2.5-1, loc=[[t,-1],[1,t],[-t,1],[-1,-t]][Math.floor(i/5)];
        slots.push([cx+loc[0]*radius,cy+loc[1]*radius]);
      }
    }
    let shift=0, cost=Infinity;
    for(let j=0; j<20; j++){
      let trial=0;
      anchors.forEach(({x,y},i)=>{
        const [a,b]=slots[(i+j)%20];
        trial+=Math.hypot(x-a,y-b)**2;
      });
      if(trial<cost){cost=trial; shift=j;}
    }
    anchors.forEach(({i,x,y},j)=>{
      const [a,b]=slots[(j+shift)%20];
      const {line,light,dot}=leaders[i];
      const path="M"+a+" "+b+" L"+x+" "+y;
      light.setAttribute("d",path);line.setAttribute("d",path);
      dot.setAttribute("cx",x); dot.setAttribute("cy",y);
      controls[i].style.left=a+"px";
      controls[i].style.top=b+"px";
    });
  }

  function camera(rotate) {
    rotating=rotate;
    $("workbench").dataset.mode=rotating?"spin":"plan";
    $("spin").setAttribute("aria-pressed",String(rotating));
    $("plan").setAttribute("aria-pressed",String(!rotating));
    $("paths").hidden=rotating;
    $("leads").style.display=rotating?"none":"";
    $("tools").hidden=!rotating;
    if(rotating) $("gear").setAttribute("tabindex","0");
    else $("gear").removeAttribute("tabindex");
    set("hint",rotating ? "Drag the drawing or use the arrow keys. Use + and − to zoom, Home to reset." :
      "Choose a number to cut or restore that chain. Dashed numbers need a different combination.");
    viewer.view="face";
    viewer.reset();
    if(rotating) {viewer.tilt=.47;viewer.turn=-.20;}
    else viewer.zoom=.79;
    viewer.redraw();
  }

  const minus=(a,b)=>a.map((x,i)=>x-b[i]);
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  const unit=v=>v.map(x=>x/Math.hypot(...v));
  const cross=([a,b,c],[x,y,z])=>[b*z-c*y,c*x-a*z,a*y-b*x];

  function detail(index) {
    const chain=data.chains[index], order=new Set(chain.local);
    const neighbors=new Set(chain.local), bonds=[];
    for(let j=0; j<original.bonds.length; j+=2) {
      const a=original.bonds[j],b=original.bonds[j+1];
      if(!order.has(a)&&!order.has(b)) continue;
      neighbors.add(a);neighbors.add(b);bonds.push([a,b]);
    }
    const vectors=new Map([...neighbors].map(i=>[i,minus(
      [...original.xyz.subarray(3*i,3*i+3)],chain.center)]));
    // Project the original positions without changing the bond lengths in 3D.
    // Prefer a view that separates the sites, then make the long axis horizontal.
    let view, best=-1;
    for(let i=0; i<128; i++){
      const angle=i*Math.PI*(Math.sqrt(5)-1), h=(i+.5)/128, r=Math.sqrt(1-h*h);
      const v=[r*Math.cos(angle),r*Math.sin(angle),h];
      let minimum=Infinity;
      for(const site of order){
        for(const neighbor of neighbors){
          if(site===neighbor) continue;
          const line=minus(vectors.get(site),vectors.get(neighbor));
          const d=dot(line,line)-dot(v,line)**2;
          minimum=Math.min(minimum,d*(order.has(neighbor)?1:1.8));
        }
      }
      if(minimum>best){best=minimum;view=v;}
    }
    let across, longest=-1;
    for(const i of order) for(const j of order) {
      const d=minus(vectors.get(i),vectors.get(j));
      const q=minus(d,view.map(z=>z*dot(d,view)));
      if(dot(q,q)>longest){longest=dot(q,q);across=unit(q);}
    }
    const up=cross(view,across);
    const projected=[...vectors.entries()].map(([i,p])=>({
      i,x:dot(p,across),y:dot(p,up),z:dot(p,view)
    })).sort((a,b)=>a.z-b.z);
    const xs=projected.map(p=>p.x),ys=projected.map(p=>p.y);
    const left=Math.min(...xs),right=Math.max(...xs),low=Math.min(...ys),high=Math.max(...ys);
    const scale=Math.min(510/(right-left),208/(high-low),75);
    const plane=new Map(projected.map(p=>[p.i,{
      x:300+(p.x-(left+right)/2)*scale,y:150-(p.y-(high+low)/2)*scale,z:p.z
    }]));
    const layer=$("chain");
    layer.replaceChildren();
    layer.setAttribute("viewBox","0 0 600 300");
    const defs=svg("defs",{});
    for(const [id,start,end] of [["c","white",color("blue")],["h","white","#e6a46a"],["edge","#fff9ef",color("accent")]]) {
      const ramp=svg("radialGradient",{id:"orb-"+id,cx:".32",cy:".25",r:".8"});
      ramp.append(svg("stop",{offset:"0","stop-color":start}),svg("stop",{offset:".73","stop-color":end}),
        svg("stop",{offset:"1","stop-color":end}));
      defs.append(ramp);
    }
    layer.append(defs);
    for(const [a,b] of bonds) {
      const u=plane.get(a),v=plane.get(b);
      const both=order.has(a)&&order.has(b);
      layer.append(svg("line",{x1:u.x,x2:v.x,y1:u.y,y2:v.y,
        stroke:both?color("blue-deep"):"#889298","stroke-width":both?6:3}));
    }
    for(const {i} of projected) {
      const {x,y}=plane.get(i),main=order.has(i),hydrogen=original.z[i]===1;
      const symbol=main?"c":hydrogen?"h":"edge";
      const radius=Math.min(main?23:hydrogen?11:17,scale*(main ? .51 : hydrogen ? .23 : .36));
      layer.append(svg("circle",{cx:x,cy:y,r:radius,fill:"url(#orb-"+symbol+")"}));
    }
    set("atom-title","Chain "+index+" · "+order.size+" carbons in blue");
    set("numbers","H16 carbon indices "+words(chain.original)+".");
    set("chain-stats","Chain "+index+" contains "+order.size+" carbons. Cutting it saves "+
      number((12011*order.size+2016)/1000)+" Da, including the net change in hydrogen.");
  }

  function magnify(i) {
    active=i;
    $("inspect").value=String(i);
    if(rendered!==i){detail(i);rendered=i;}
    controls.forEach((el,j)=>{
      el.classList.toggle("inspect",j===i);
      leaders[j].group.classList.toggle("inspect",j===i);
    });
    $("leads").append(leaders[i].group);
    $("paths").setAttribute("aria-label","Carbon chains. Inspecting chain "+i+".");
  }

  function controlsForChains() {
    data.chains.forEach((item,i)=>{
      const g=svg("g",{}),light=svg("path",{class:"light"}),line=svg("path",{}),dot=svg("circle",{r:4});
      g.append(light,line,dot);
      $("leads").append(g);
      leaders.push({group:g,light,line,dot});
      const btn=document.createElement("button");
      btn.dataset.path=i;
      $("inspect").add(new Option(String(i),String(i)));
      const span=document.createElement("span");
      span.textContent=i;
      btn.append(span);
      btn.setAttribute("aria-label","Chain "+i+", "+item.local.length+" carbons");
      btn.addEventListener("click",()=>toggle(i));
      btn.addEventListener("mouseenter",()=>magnify(i));
      btn.addEventListener("focus",()=>magnify(i));
      $("paths").append(btn);
      controls.push(btn);
    });
  }

  function feedback(id,value,pass) {
    const el=$(id);
    el.textContent=value;
    el.classList.toggle("yes",pass===true);
    el.classList.toggle("no",pass===false);
  }

  function readings() {
    return selected.length ? measured.get(token(selected))?.test : data.original;
  }

  function indexResults() {
    if(loads?.version!==1 || Object.keys(loads.fresh).length!==196 ||
       Object.keys(loads.groups).length!==4) throw Error("Missing loads");
    for(const row of data.candidates) {
      if(!row.change) continue;
      const key=token(row.paths), name=row.group+"-"+row.paths.map(i=>String(i).padStart(2,"0")).join("-");
      const early=nominated.get(key), extra=loads.fresh[name];
      if(early ? early!==name||extra : extra?.key!==row.key) throw Error("Wrong drawing");
      const test=early?data.tests[name]:extra.test, group=loads.groups[row.group];
      if(!test || row.mass!==group.mass || test.nominal_pN_nm!==1070 ||
         !signs.every(s=>{
            const v=test.cases[s];
            return v && v.passed===(v.valid && v.returns && v.along_mdeg>=20 && v.along_mdeg<=40);
         }) || test.successes!==signs.filter(s=>test.cases[s].passed).length) {
        throw Error("Changed signed tests");
      }
      const ranks={};
      for(const player of orderNames) {
        const rank=group.orders[player].indexOf(name)+1;
        if(!rank) throw Error("Incomplete ranking");
        ranks[player]=rank;
      }
      const entry={name,test,row,ranks};
      measured.set(key,entry);
      book.set(name,entry);
    }
    if(book.size!==207 || measured.size!==207) throw Error("Missing balanced gear");
    for(const g of groups) {
      const section=loads.groups[g], n=[6,38,80,83][groups.indexOf(g)];
      const counts=Array(9).fill(0);
      for(const e of book.values()) if(e.row.group===g) counts[e.test.successes]++;
      if(orderNames.some(p=>section.orders[p].length!==n) ||
          counts.reduce((a,b)=>a+b,0)!==n || counts.join()!==section.counts.join()) {
        throw Error("Incorrect load totals");
      }
    }
  }

  function catalog(keep="") {
    const group=$("mass-group").value, method=$("ordering").value;
    const {counts,orders,mass}=loads.groups[group], total=orders.league.length;
    const all=method==="score" ? orders.league.slice().sort((a,b)=>
      book.get(b).test.successes-book.get(a).test.successes || (a<b?-1:a>b?1:0)) : orders[method];
    const names=all.filter(k=>scoreFilter===null || book.get(k).test.successes===scoreFilter);
    const select=$("alternatives"), previous=keep||select.value;
    select.replaceChildren();
    for(const name of names) {
      const e=book.get(name), rank=method==="score"?"":"#"+e.ranks[method]+" · ";
      select.add(new Option(rank+words(e.row.paths)+" · "+e.test.successes+"/8",name));
    }
    if(names.includes(previous)) select.value=previous;
    $("reset-score").disabled=scoreFilter===null;
    set("sample",number(mass/1000)+" Da · "+total+" wheels");
    const region=$("distribution");
    region.replaceChildren();
    for(let i=8;i>=0;i--) {
      const qty=counts[i];
      if(!qty) continue;
      const bar=document.createElement("button"), val=document.createElement("span");
      const rail=document.createElement("span"), fill=document.createElement("i"), count=document.createElement("span");
      bar.dataset.score=i;
      bar.setAttribute("aria-pressed",String(scoreFilter===i));
      bar.setAttribute("aria-label","Show "+qty+(qty===1?" wheel":" wheels")+" passing "+i+" of 8 loads");
      val.textContent=i+"/8";
      rail.className="rail";fill.style.width=(100*qty/total)+"%";rail.append(fill);
      count.textContent=qty+(qty===1?" wheel":" wheels");
      bar.append(val,rail,count);
      bar.onclick=()=>{
        scoreFilter=scoreFilter===i?null:i;
        catalog();
        region.querySelector('[data-score="'+i+'"]').focus({preventScroll:true});
      };
      region.append(bar);
    }
    const line=scoreFilter===null?"Pick a bar to filter the list.":"Showing "+names.length+" of "+total+" wheels.";
    set("catalog-count",line+(method==="score"?" Ties follow chain number.":" Ranks refer to all wheels at this mass."));
  }

  function showDrawing(id) {
    const e=book.get(id), owners=data.players[id]?.players || [];
    const origin=["league","base","springs","unrounded"].find(k=>owners.includes(k));
    active=e.row.paths[0];
    selectPaths(e.row.paths,origin || "custom");
    $("board").scrollIntoView({block:"start"});
    $("source").focus({preventScroll:true});
  }

  function saveTests() {
    // Use the frozen self-play order within each mass. Save every score, including unresolved tests.
    const header=["drawing","panel","mass_mDa","sign","spring_mdeg","status_zero","status_load",
      "valid","twist_mdeg","actual_pN_nm","returned","passed","wheel_passes",
      ...orderNames.map(k=>"rank_"+k),"carbon_sha256"];
    const rows=[header.join(",")];
    for(const g of groups) for(const id of loads.groups[g].orders.league){
      const {row,test,ranks}=book.get(id);
      for(const s of signs){
        const v=test.cases[s];
        rows.push([id,data.players[id]?"nominated":"fresh",row.mass,s,row.forecast[s],test.zero,
          v.status,Number(v.valid),v.valid?v.along_mdeg:"",v.valid?v.actual_pN_nm:"",
          Number(v.returns),Number(v.passed),test.successes,...orderNames.map(k=>ranks[k]),row.key].join(","));
      }
    }
    if(rows.length!==1657) throw Error("Incomplete CSV");
    download("move42-all-cuts.csv",rows.join("\r\n")+"\r\n","text/csv;charset=utf-8");
  }

  function download(name,body,type) {
    const link=document.createElement("a");
    link.href=URL.createObjectURL(new Blob([body],{type}));
    link.download=name;
    document.body.append(link); link.click(); link.remove();
    setTimeout(()=>URL.revokeObjectURL(link.href),15000);
  }

  function facts(test,trial) {
    const missing=!selected.length;
    let phrase;
    if(missing) phrase="Move 42 is the reference wheel. The input rotor stays unchanged.";
    else if(!current) phrase="The proposed chains form part of a larger cut. The 3D view marks their original sites.";
    else if(!current.change) phrase="The center of mass moved more than 0.05 Å from the uncut gear’s center. The screen stopped before testing stiffness.";
    else if(!test) throw Error("Missing load panel");
    else if(test.zero!=="resolved") phrase="The unloaded wheel did not settle. All eight results remain unresolved.";
    else if(test.successes===8) phrase="The only cut wheel to pass all eight tests. Its highest twist is just 0.021 mdeg below the limit.";
    else {
      const axes=Object.values(test.cases), unmeasured=axes.filter(x=>!x.valid);
      const misses=8-test.successes-unmeasured.length;
      if(unmeasured.length) phrase=test.successes+" of "+(8-unmeasured.length)+" valid loads passed. "+
        (unmeasured[0].status==="stopped"?"One load stopped before release.":"One more load did not converge.");
      else if(axes.every(x=>x.returns)) phrase="All eight returned. "+misses+(misses===1?" twist":" twists")+" fell outside the allowed range.";
      else phrase="This wheel missed "+misses+" of the eight load and release tests.";
    }
    set("meaning",phrase);
    const g=selected.length?current?.shift:data.base_drift;
    feedback("balance",g==null?"—":number(g,5)+" Å",g==null?null:g<=data.drift_limit);
    const peak=current?.forecast ? Math.max(...Object.values(current.forecast)) : null;
    feedback("predicted",peak==null?"—":number(peak)+" mdeg",peak==null?null:
      Object.values(current.forecast).every(x=>x>=data.band[0]&&x<=data.band[1]));
    feedback("passed",test?test.successes+" / 8":"Untested",test ? test.successes===8 : null);
    const reason=trial ? "Chosen by "+new Intl.ListFormat("en",{type:"conjunction"}).format(data.players[trial].players.map(p=>players[p]))+"."
      : missing?"These are the original results for Move 42.":test?"Measured in the second round of 196 designs.":"No player nominated this combination.";
    set("who",reason);
    const entry=measured.get(token(selected));
    const rank=entry?.ranks;
    set("places",rank?"Among "+loads.groups[current.group].orders.league.length+" wheels at this mass, self-play ranked it #"+rank.league+", base GPT-OSS #"+rank.base+", spring search #"+rank.springs+" and the geometry prior #"+rank.prior+".":"");
    $("rows").replaceChildren();
    for(const id of signs) {
      const row=document.createElement("tr"), observation=test?.cases[id], estimate=current?.forecast?.[id];
      const key=document.createElement("th");
      key.scope="row"; key.textContent=id[0]+"–"+id[1]+" "+(id[2]==="+"?"+":"−");
      row.append(key);
      const measured=observation?.valid?observation.along_mdeg:null;
      const label=!observation?"—":observation.passed?"Pass":!observation.valid?
        (test.zero!=="resolved"?"No rest":observation.status==="stopped"?"Stopped":"Unsolved"):
        measured<data.band[0]||measured>data.band[1]?(observation.returns?"Twist":"Both"):
        !observation.returns?"Return":"Fail";
      for(const value of [estimate==null?"—":number(estimate),measured==null?"—":number(measured),label]) {
        const cell=document.createElement("td");
        cell.textContent=value;
        row.append(cell);
      }
      if(observation) row.lastElementChild.className=observation.passed?"yes":"no";
      if(estimate!=null&&(estimate>data.band[1]||estimate<data.band[0])) row.children[1].className="no";
      $("rows").append(row);
    }
    if(!test) {
      set("explain","Choose a balanced wheel to see calculated twist.");
      return;
    }
    if(test.zero!=="resolved"){
      set("explain","No rest means the initial reference did not converge. The solver cannot establish twist or recovery from this state.");
      return;
    }
    const cases=Object.values(test.cases);
    const notes=["Each diameter gets both load directions. "+cases.filter(s=>s.returns).length+" of 8 returns earned credit."];
    if(cases.some(s=>s.status==="unresolved")) notes.push("Unsolved means the force calculation did not converge. The release alone cannot earn credit.");
    if(cases.some(s=>s.status==="stopped")) notes.push("The solver stopped on a displacement or coordinate check. That trial has no release.");
    if(cases.some(s=>s.valid&&!s.returns)) notes.push("Both means the twist and return criteria failed together.");
    set("explain",notes.join(" "));
  }

  function update() {
    const matched=nominated.get(token(selected));
    const test=readings();
    const offers=data.candidates.filter(r=>selected.every(i=>r.paths.includes(i)));
    const viable=offers.filter(x=>x.change);
    $("clear").disabled=!selected.length;
    $("tokens").replaceChildren();
    for(let k=0;k<4;k++) {
      const i=selected[k];
      const tag=document.createElement(i===undefined?"span":"button");
      tag.textContent=i===undefined?"·":i;
      if(i!==undefined) {
        tag.setAttribute("aria-label","Restore chain "+i);
        tag.addEventListener("mouseenter",()=>magnify(i));
        tag.addEventListener("focus",()=>magnify(i));
        tag.addEventListener("click",()=>{
          toggle(i);
          const left=$("tokens").querySelectorAll("button");
          (left[Math.min(k,left.length-1)] || controls[i]).focus({preventScroll:true});
        });
      } else tag.setAttribute("aria-hidden","true");
      $("tokens").append(tag);
    }
    const carbon=selected.reduce((n,i)=>n+data.chains[i].local.length,0);
    let message=carbon+" carbons · "+(2*selected.length)+" fewer hydrogens.";
    if(!viable.length) message+=" No balanced option remains.";
    else if(current&&selected.length===4) message+=" Restore one chain to change your choice.";
    else message+=" "+viable.length+" balanced "+(viable.length===1?"option.":"options.");
    set("action",message);
    for(let i=0;i<20;i++){
      const chosen=selected.includes(i), locked=!chosen && !offers.some(r=>r.paths.includes(i));
      controls[i].setAttribute("aria-pressed",String(chosen));
      controls[i].setAttribute("aria-disabled",String(locked));
      const layer=leaders[i].group;
      layer.classList.toggle("dim",locked);
      layer.classList.toggle("on",chosen);
      leaders[i].dot.setAttribute("r",chosen?6:3.2);
      if(chosen) $("leads").append(layer);
    }
    const mass=data.base_mass-12011*carbon-2016*selected.length;
    if(current&&mass!==current.mass) throw Error("Mass check failed");
    set("massLabel",!current&&selected.length?"Estimated pair mass":"Pair mass");
    set("weight",number(mass/1000));
    const difference=mass-122000000;
    feedback("difference",number(Math.abs(difference)/1000)+" Da "+(difference>=0?"above":"below")+" budget",difference<0);
    const manual=["custom","original"].includes($("source").value);
    const choices={league:"Use self-play",base:"Use base model",springs:"Use springs",unrounded:"Use raw loss"};
    set("count-label",manual ? choices[guest] : "Number of cuts");
    set("summary",(selected.length&&!current?"Est. ":"")+number(mass/1000)+" Da · "+
       (test?test.successes+"/8 passed":current&&!current.change?"Off balance":"Untested"));
    document.querySelectorAll("[data-count]").forEach(b=>{
      b.setAttribute("aria-pressed",String(!manual && current?.group===b.dataset.count));
      b.setAttribute("aria-label","Load "+players[guest]+" with "+b.textContent+" "+(b.textContent==="1"?"cut":"cuts"));
    });
    const entry=measured.get(token(selected));
    if(entry){
      if($("mass-group").value!==current.group || scoreFilter!==entry.test.successes) scoreFilter=null;
      $("mass-group").value=current.group;
    }
    catalog(entry?.name);
    $("save-drawing").disabled=selected.length>0&&!current?.change;
    if(!rotating) layout(lastScale);
    magnify(active);
    points();
    facts(test,matched);
  }

  function bytes(body) {
    const elements=Array.from(body.z),coordinates=[],bonds=[];
    for(let i=0;i<body.xyz.length;i+=3) coordinates.push(Array.from(body.xyz.subarray(i,i+3)));
    for(let i=0;i<body.bonds.length;i+=2) bonds.push([body.bonds[i],body.bonds[i+1]]);
    return {atomic_numbers:elements,positions_angstrom:coordinates,bond_index:bonds};
  }

  function save() {
    if(selected.length&&!current?.change) return;
    const id=nominated.get(token(selected));
    const name=selected.length?"move42-"+token(selected):"move42";
    const file={
      name,version:data.version,paths:selected,
      removed_h16:selected.map(i=>data.chains[i].original),mass_mDa:current?.mass??data.base_mass,
      shift_A:current?.shift??data.base_drift,forecast_mdeg:current?.forecast??null,
      static:readings(),
      nominated_by:id?data.players[id].players:[],
      reference:"Gallery pose. Coordinates in angstrom. Each rotor has its own zero-based bond indices.",
      driver:bytes(atomTable(window.nanoGallery.driver)),follower:bytes(preview),
      follower_sha256:current?.change?.digest??data.geometry,
      sources:selected.length?{...data.sources,...loads.sources}:data.sources,
      measurement:selected.length?{
        drawing:measured.get(token(selected)).name,
        panel:id?"nominated":"fresh",
        ranks:measured.get(token(selected)).ranks,
        eligible:loads.groups[current.group].orders.league.length,
        study:"https://github.com/NTitterton/atompile/blob/main/docs/all-cuts.md"
      }:null,
      attribution:"Edited from Tom Moore, Diamond Machine Parts. Carbon removals, hydrogen caps and measurements by Nick Titterton, CC BY 4.0.",
      data_license:"https://creativecommons.org/licenses/by/4.0/",
      cad_notice:data.cad_notice,
      cad_origin:"https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3",
      license:"https://github.com/NTitterton/atompile/blob/main/third_party/Diamond_Machine_Parts.LICENSE",
      study:"https://github.com/NTitterton/atompile/blob/main/docs/four-cuts.md"
    };
    download(name+".json",JSON.stringify(file)+"\n","application/json");
  }

  function start() {
    if(data.version!==1 || data.candidates.length!==453 || data.chains.length!==20 ||
      data.candidates.filter(x=>x.change).length!==207 || Object.keys(data.tests).length!==11) {
      throw Error("Missing wheels");
    }
    original=atomTable(scene.designs[data.parent].follower);
    data.candidates.forEach(r=>{
      const key=token(r.paths);
      if(byPath.has(key)) throw Error("Duplicate chain choice");
      byPath.set(key,r);
    });
    const jobs=Object.entries(data.players).sort((a,b)=>b[1].paths.length-a[1].paths.length);
    for(const [name,task] of jobs) {
      const key=token(task.paths),test=data.tests[name];
      if(!test||nominated.has(key)||!byPath.get(key)?.change||!Number.isInteger(test.successes)||
          test.nominal_pN_nm!==1070||!signs.every(id=>test.cases[id])||
          signs.filter(id=>test.cases[id].passed).length!==test.successes) {
        throw Error("Missing measurements");
      }
      nominated.set(key,name);
    }
    indexResults();
    $("mass-group").onchange=()=>{scoreFilter=null;catalog();};
    $("ordering").onchange=()=>{catalog();$("alternatives").selectedIndex=0;};
    $("reset-score").onclick=()=>{scoreFilter=null;catalog();$("alternatives").focus({preventScroll:true});};
    $("only").onclick=()=>showDrawing("one-02");
    $("save-results").onclick=saveTests;
    $("workspace").hidden=false;
    viewer=new scene.Viewer($("gear"),layout);
    controlsForChains();
    $("source").onchange=()=>choose($("source").value,current?.group??"four");
    document.querySelectorAll("[data-count]").forEach(b=>b.onclick=()=>choose(guest,b.dataset.count));
    $("inspect").onchange=()=>magnify(Number($("inspect").value));
    $("clear").onclick=()=>selectPaths([],"original");
    $("compare").onclick=()=>{comparing=!comparing;points();};
    $("spin").onclick=()=>camera(true);
    $("plan").onclick=()=>camera(false);
    $("closer").onclick=()=>viewer.magnify(1);
    $("wider").onclick=()=>viewer.magnify(-1);
    $("home").onclick=()=>viewer.reset();
    $("save-drawing").onclick=save;
    $("try").onclick=()=>showDrawing($("alternatives").value);
    camera(false);
    const hash=location.hash.match(/^#cuts-(original|\d{1,2}(?:-\d{1,2}){0,3})$/);
    if(hash){
      const pick=hash[1]==="original"?[]:hash[1].split("-").map(Number);
      if(new Set(pick).size===pick.length&&fits(pick)){
        active=pick[0]??15;
        selectPaths(pick,"custom",false);
        return;
      }
    }
    selectPaths(matching("league","four").paths,"league",false);
  }

  try {start();} catch(error) {
    $("workspace").hidden=true;
    set("problem","The drawing and results must come from the same download. Extract the full gallery and open cuts.html.");
    $("problem").hidden=false;
    console.error(error);
  }
})();
