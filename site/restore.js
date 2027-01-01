/* Compare two simultaneous edit programs in the installed follower pose. */
(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const data = window.nanoSupports, scene = window.nanoView;
  const letters = "ABCD", labels = {
    league:"Self-play", supervised:"Supervised", fixed:"Fixed opponent", native:"GPT-OSS",
    ridge:"Ridge", gain:"Site gain", "train-mean":"Training mean"
  };
  const table = [0,1].map(i => $("wheel"+i)), now = [0,0];
  const history = new Map(), viewers = [], parts = [];
  let pair = 0, marks = true, close = false, stock, caps, driver, axis = -1;
  const row = i => data.layouts[2*pair+i];
  const best = r => r.margins.map(v => Math.min(...v));
  const top = r => Math.max(...best(r));
  const ties = r => [0,1,2,3].filter(j => best(r)[j]===top(r));
  const fmt = (x,n=3) => {
    const v = Math.abs(x)/data.scale;
    return (x<0 ? "−" : x>0 ? "+" : "") + (x && v<10**(-n)/2 ? "<"+(10**-n).toFixed(n) : v.toFixed(n));
  };
  const pad = x => String(x).padStart(2,"0");
  function node(type, text, cls) {
    const n = document.createElement(type);
    if (text!==null) n.textContent=text;
    if (cls) n.className=cls;
    return n;
  }
  function button(parent, label, fn) {
    const b = node("button",label);
    b.type = "button";
    b.addEventListener("click",fn);
    parent.append(b);
    return b;
  }
  function unpack(text, Type) {
    const b = Uint8Array.from(atob(text), ch => ch.charCodeAt(0)), n=Type.BYTES_PER_ELEMENT;
    if (n>1 && new Uint8Array(new Uint16Array([1]).buffer)[0]!==1) {
      for(let j=0;j<b.length;j+=n) b.subarray(j,j+n).reverse();
    }
    return new Type(b.buffer);
  }
  function original() {
    const v = window.nanoGallery.driver, ids=scene.ids(v);
    const xyz = new Float64Array(3*ids.length);
    for(const [j,k] of ids.entries()) xyz.set(scene.xyz.subarray(3*k,3*k+3),3*j);
    return {z:Uint8Array.from(ids,k=>scene.z[k]), xyz, bonds:scene.edges(v)};
  }
  function position(k) { return stock.xyz.subarray(3*k,3*k+3); }
  function centre(ids) {
    return [0,1,2].map(j => ids.reduce((a,k)=>a+stock.xyz[k*3+j],0)/ids.length);
  }

  // Retain the original order of every surviving site and bond. Cap every
  // exposed carbon along its former bond, ordered by the old pair of indices.
  function reconstruct(r,j) {
    const restored = data.fill[r.menu[j]], removed = r.cut.flatMap(k=>data.cut[k]);
    const gone = new Set(data.old), remap = new Int32Array(stock.z.length).fill(-1);
    for (const id of restored) if (!gone.delete(id)) throw Error("Missing opening");
    for (const id of removed) gone.add(id);
    if (gone.size!==data.old.length+24 || restored.length!==8) throw Error("Different edit");
    const e = stock.bonds, open=[], edges=[];
    for (let a=0;a<e.length;a+=2) {
      const u=e[a], v=e[a+1];
      if (stock.z[u]===1 && gone.has(v)) gone.add(u);
      if (stock.z[v]===1 && gone.has(u)) gone.add(v);
    }
    const z=new Uint8Array(data.atoms), xyz=new Float64Array(3*data.atoms);
    let n=0;
    for (let k=0;k<stock.z.length;k++) if (!gone.has(k)) {
      remap[k]=n;
      z[n]=stock.z[k];
      xyz.set(position(k),3*n++);
    }
    for(let a=0;a<e.length;a+=2) {
      const u=e[a], v=e[a+1], x=remap[u], y=remap[v];
      if(x>=0 && y>=0) edges.push(x,y);
      else if((x>=0)!==(y>=0)) open.push(x>=0 ? [u,v] : [v,u]);
    }
    open.sort(([a,b],[c,d])=>a-c||b-d);
    for(const [u,v] of open) {
      const point=caps.get(u*65536+v);
      if (!point || stock.z[u]!==6 || stock.z[v]!==6) throw Error("Missing cap");
      z[n]=1;
      xyz.set(point,3*n);
      edges.push(remap[u],n++);
    }
    if(n!==data.atoms) throw Error("Incomplete wheel");
    const groups=data.rim.map(ids=>ids.map(k=>remap[k]));
    if(groups.some(g=>g.length<1 || g.includes(-1))) throw Error("Missing loaded carbon");
    return {z,xyz,bonds:Uint16Array.from(edges),restored,removed,groups,
      highlight:new Set(restored.map(k=>remap[k])), focus:centre(restored)};
  }
  function buffer(i) {
    const p=parts[i], v=viewers[i], offset=close ? p.focus.map((x,j)=>x-[81.5,0,-5.75][j]) : [0,0,0];
    const a=new Float32Array(7*p.z.length), kLoad=load(i);
    const selected=new Set(kLoad===null ? [] : p.groups[kLoad]);
    const tag=table[i].querySelector(".rim");
    tag.hidden=kLoad===null;
    tag.textContent=kLoad===null ? "" : "Load "+diameter(kLoad);
    for(let k=0;k<p.z.length;k++) {
      const h=p.z[k]===1, j=k*7, pt=3*k;
      a[j]=p.xyz[pt]-offset[0]; a[j+1]=p.xyz[pt+1]-offset[1]; a[j+2]=p.xyz[pt+2]-offset[2];
      a[j+3]=h ? .73 : .99;
      a.set(selected.has(k) ? [.005,.56,.43] : p.highlight.has(k) ? [.08,.23,.93] : h ? [1,.67,.34] : [.97,.29,.085],j+4);
    }
    v.atoms=a;
    v.driverCount=0;
    v.pose(null);
  }

  function project(i,scale) {
    const view=viewers[i], p=parts[i], canvas=table[i].querySelector(".edits");
    const w=view.node.clientWidth, h=view.node.clientHeight;
    const rule=table[i].querySelector(".rule"), length=scale>9 ? 2 : 10;
    rule.textContent=length===10 ? "1 nm" : "2 Å";
    rule.style.setProperty("--length",scale*length+"px");
    canvas.hidden=!marks;
    if (!marks) return;
    const ctx=canvas.getContext("2d");
    canvas.width=w*2; canvas.height=h*2;
    ctx.scale(2,2);
    const u=Math.cos(view.turn), v=Math.sin(view.turn);
    const a=Math.cos(view.tilt), b=Math.sin(view.tilt);
    const [x0,y0,z0]=close ? p.focus : [81.5,0,-5.75];
    function dots(list,add) {
      const radius=Math.max(2.1,scale*(add ? 1.04 : .76));
      for(const k of list) {
        const [x,y,z]=position(k);
        const px=w/2+scale*(u*(x-x0)+a*v*(z-z0)+b*v*(y-y0));
        const py=h/2-scale*(a*(y-y0)-b*(z-z0));
        ctx.beginPath();
        ctx.arc(px,py,radius,0,Math.PI*2);
        ctx.fillStyle=add ? "#1639ed" : "#f9f9f4";
        ctx.fill();
        ctx.lineWidth=add ? 1.35 : 1.25;
        ctx.strokeStyle=add ? "#f9f9f4" : "#142129";
        ctx.stroke();
      }
    }
    dots(p.removed,false);
    dots(p.restored,true);
  }
  function sync(i, scale) {
    const src=viewers[i],dst=viewers[1-i];
    if(!src || !dst || !parts[i]) return;
    project(i,scale);
    if (dst.turn!==src.turn || dst.tilt!==src.tilt || dst.zoom!==src.zoom || dst.moving!==src.moving) {
      dst.turn=src.turn; dst.tilt=src.tilt; dst.zoom=src.zoom;
      dst.redraw(src.moving);
    }
  }
  function icon(k) {
    const [x,y]=centre(data.fill[k]);
    const ns="http://www.w3.org/2000/svg";
    function shape(tag,attrs) {
      const a=document.createElementNS(ns,tag);
      Object.keys(attrs).forEach(k=>a.setAttribute(k,attrs[k]));
      return a;
    }
    const svg=shape("svg",{viewBox:"-20 -20 40 40","aria-hidden":"true"});
    svg.append(shape("circle",{r:17,class:"locator"}),shape("circle",{r:3.5,opacity:.55}),
      shape("circle",{cx:(x-81.5)*.38,cy:-y*.38,r:3.6,fill:"currentColor",stroke:"none"}));
    return svg;
  }
  const diameter = a => data.axes[a][0]+"–"+data.axes[a][1];
  function load(i) {
    if(!history.has(pair)) return null;
    const r=row(i),j=now[i];
    if(axis>=0) return axis;
    if(r.missing[j]) return null;
    return r.margins[j].indexOf(best(r)[j]);
  }
  function twists() {
    const list=$("twists");
    list.replaceChildren();
    for(const i of [0,1]) {
      const r=row(i),j=now[i],k=load(i), box=node("div");
      const title=k===null ? "" : " · "+diameter(k);
      box.append(node("h4","Wheel "+(i+1)+title));
      if (r.missing[j]) box.append(node("p","No solve"));
      else {
        const values=r.angles[j][k];
        values.forEach((angle,n)=>{
          const el=node("p",(n===0 ? "+ " : "− ")+angle.toFixed(3));
          el.classList.toggle("outside",angle<20 || angle>40);
          el.setAttribute("aria-label",(n===0 ? "Positive torque " : "Negative torque ")+angle.toFixed(8)+" millidegrees");
          box.append(el);
        });
        box.append(node("span",r.margins[j][k]===best(r)[j] ? "Weakest diameter" : "Above worst margin"));
      }
      list.append(box);
    }
    $("axis").querySelectorAll("button").forEach((b,i)=>b.setAttribute("aria-pressed",String(i-1===axis)));
  }
  function choices(i,j) {
    now[i]=j;
    const r=row(i), visible=history.has(pair), box=table[i];
    parts[i]=reconstruct(r,j);
    buffer(i);
    const results=best(r);
    box.querySelector(".path").textContent=letters[j]+" · Site "+r.menu[j];
    box.querySelectorAll(".choices button").forEach((b,k)=>{
      const ideal=visible && results[k]===top(r);
      b.setAttribute("aria-pressed",String(k===j));
      b.classList.toggle("ideal",ideal);
      const more=visible ? (r.missing[k] ? "No solve" : fmt(results[k])) : "Site "+r.menu[k];
      b.querySelector("small").textContent=more;
      b.setAttribute("aria-label","Wheel "+(i+1)+", "+letters[k]+", site "+r.menu[k]+(visible ?
        ", "+(r.missing[k] ? "no solve" : fmt(results[k])+" millidegrees")+(ideal ? ", best available" : "") : ""));
    });
    const path=box.querySelector(".status");
    path.textContent=visible ? r.missing[j] ? "No solve · −10 mdeg" :
      (results[j]===top(r) ? "Best available" : fmt(top(r)-results[j]).replace("+","")+" mdeg below best") :
      "Cuts "+r.cut.join(" · ");
    box.querySelectorAll(".files button").forEach(b=>b.setAttribute("aria-label","Save wheel "+(i+1)+
      ", site "+r.menu[j]+" and driver in "+b.dataset.type.toUpperCase()+" format"));
  }
  function view(both) {
    both.forEach((j,i)=>choices(i,j));
    const seen=history.has(pair);
    $("answer").hidden=$("weak").hidden=$("rim-key").hidden=$("loads").hidden=!seen;
    $("submit").querySelector("span").textContent=seen ? "Try another pair" : "Score both repairs";
    $("goal").textContent=seen ? "A check marks every best repair. Pick another site to inspect its weakest direction." :
      "Pick A, B, C or D for each wheel. Aim for 20–40 millidegrees of twist under all eight loads.";
    if(seen) feedback();
  }
  function display(k) {
    pair=k;axis=-1;
    $("pair").value=k;
    $("back").disabled=k===0;
    $("forward").disabled=k===79;
    for(let i=0;i<2;i++) {
      const box=table[i].querySelector(".choices");
      box.replaceChildren();
      row(i).menu.forEach((id,j)=>{
        const b=button(box,null,()=>{const next=now.slice();next[i]=j;view(next);});
        const caption=node("span",letters[j]);
        caption.append(node("small"));
        b.append(icon(id),caption);
      });
    }
    view(history.get(k) || [0,0]);
  }
  function jumpToWheel(i) {
    table[i].querySelector(".choices [aria-pressed=true]").focus({preventScroll:true});
    (matchMedia("(max-width:680px)").matches && i===1 ? table[i] : $("loads")).scrollIntoView({block:"start"});
  }
  function press(parent,name,list) {
    const tr=node("tr"), th=node("th");
    parent.append(tr);
    th.scope="row";
    tr.append(th);
    const b=button(th,name,()=>{view(list);jumpToWheel(0);});
    const active=list.every((v,i)=>v===now[i]);
    tr.classList.toggle("active",active);
    b.setAttribute("aria-pressed",String(active));
    let wins=0;
    list.forEach((j,i)=>{
      const r=row(i), score=best(r)[j], cell=node("td");
      wins+=Number(score===top(r));
      cell.append(node("strong",letters[j])," "+fmt(score));
      tr.append(cell);
    });
    tr.append(node("td",wins+"/2"));
  }
  function directions(i) {
    const r=row(i), t=node("table",null,"chart");
    t.createCaption().textContent="Wheel "+(i+1)+" · Margins in millidegrees";
    const head=t.createTHead().insertRow();
    for(const a of ["Site",...data.axes.map(x=>x[0]+"–"+x[1])]) {
      const th=node("th",a);
      th.scope="col"; head.append(th);
    }
    const rows=t.createTBody();
    r.margins.forEach((m,j)=>{
      const tr=rows.insertRow(), th=node("th");
      tr.append(th); th.scope="row";
      tr.classList.toggle("active",j===now[i]);
      const b=button(th,letters[j]+" · "+r.menu[j],()=>{
        const next=now.slice();next[i]=j;view(next);jumpToWheel(i);
      });
      b.setAttribute("aria-pressed",String(j===now[i]));
      if (r.missing[j]) {
        const td=node("td","No solve · −10 throughout");
        td.colSpan=4;
        tr.append(td);
        return;
      }
      m.forEach((v,k)=>{
        const weak=v===Math.min(...m), call=r.challenge[j]===k;
        const td=node("td",fmt(v));
        td.classList.toggle("weak",weak);
        td.classList.toggle("call",call);
        td.setAttribute("aria-label",fmt(v,8)+(weak ? ", weakest" : "")+(call ? ", challenger choice" : ""));
        tr.append(td);
      });
    });
    return t;
  }
  function feedback() {
    twists();
    const mine=history.get(pair);
    const n=mine.filter((j,i)=>ties(row(i)).includes(j)).length;
    const shared=ties(row(0)).filter(j=>ties(row(1)).includes(j));
    const title=["Both can improve.","One best pick.","Two best picks."];
    $("heading").textContent=title[n];
    const sites=i=>ties(row(i)).map(k=>letters[k]).join(" or ");
    $("explain").textContent=(shared.length ?
      "The same repair works best on both wheels. Choose "+shared.map(k=>letters[k]).join(" or ")+"." :
      "The cuts change the answer. Wheel 1 favors "+sites(0)+" and wheel 2 favors "+sites(1)+".")+
      (Math.max(top(row(0)),top(row(1)))<0 ? " Even the best options miss the target on both wheels." : "");
    let correct=0, league=0;
    for(const [key,entry] of history) entry.forEach((j,i)=>{
      const index=key*2+i, opt=ties(data.layouts[index]);
      correct+=Number(opt.includes(j));
      league+=Number(opt.includes(data.players.league[index]));
    });
    const count=history.size*2;
    $("count").textContent="First choices on "+count+" wheels · You "+correct+"/"+count+
      " · Self-play "+league+"/"+count+". Scores reset when you reload.";
    const body=$("players");
    body.replaceChildren();
    press(body,"Your picks",mine);
    for(const [key,name] of Object.entries(labels)) press(body,name,data.players[key].slice(pair*2,pair*2+2));
    press(body,"Best available",shared.length ? [shared[0],shared[0]] : [ties(row(0))[0],ties(row(1))[0]]);
    document.querySelector(".charts").replaceChildren(directions(0),directions(1));
  }
  function save(i,kind) {
    const r=row(i), j=now[i], p=parts[i], key=r.id+"-site-"+r.menu[j], link=node("a");
    function point(x,k) {return Array.from(x.xyz.subarray(3*k,3*k+3));}
    function table(x) {
      return {atomic_numbers:Array.from(x.z), positions_angstrom:Array.from(x.z,(_,k)=>point(x,k)),
        bond_index:Array.from({length:x.bonds.length/2},(_,k)=>[x.bonds[2*k],x.bonds[2*k+1]])};
    }
    const acknowledgement="Edited from Tom Moore, Diamond Machine Parts (MIT). Edits and results by Nick Titterton under CC BY 4.0.";
    const url="https://github.com/NTitterton/atompile/blob/main/third_party/Diamond_Machine_Parts.LICENSE";
    let text;
    if (kind==="xyz") {
      const credits=acknowledgement+" https://creativecommons.org/licenses/by/4.0/ "+url+" "+data.cad_notice.replace(/\s+/g," ").trim();
      const lines=[driver.z.length+p.z.length,key+" | angstrom | driver first "+driver.z.length+" | "+credits];
      for(const item of [driver,p]) {
        item.z.forEach((z,k)=>lines.push((z===6 ? "C " : "H ")+point(item,k).join(" ")));
      }
      text=lines.join("\n")+"\n";
    } else {
      const output={
        name:key,pose:"Gallery pose in angstroms. Bond indices start at zero within each part.",
        question:r.id,cut:r.cut,restore:r.menu[j],removed_h16:p.removed,restored_h16:p.restored,
        mass_mDa:data.mass_mDa,center_change_angstrom:r.drift[j],follower_sha256:r.sha256[j],
        driver_sha256:data.driver_sha256,
        driver:table(driver),follower:table(p),sources:data.sources,attribution:acknowledgement,
        data_license:"https://creativecommons.org/licenses/by/4.0/",license:url,cad_notice:data.cad_notice,
        cad_origin:"https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3"
      };
      if (history.has(pair)) output.spring={
        torque_pN_nm:data.torque,axes:data.axes,margin_units:r.margins[j],units_per_mdeg:data.scale,
        twist_mdeg_by_axis:r.angles[j],sign_order:["+","-"],loaded_carbons_h16:data.rim,
        solved:!r.missing[j],self_play_axis:data.axes[r.challenge[j]]
      };
      text=JSON.stringify(output)+"\n";
    }
    link.href=URL.createObjectURL(new Blob([text],{type:kind==="xyz"?"text/plain":"application/json"}));
    link.download=key+"."+kind;
    document.body.append(link);link.click();link.remove();
    setTimeout(()=>URL.revokeObjectURL(link.href),15000);
  }
  function detailed(v) {
    close=v;
    $("local").setAttribute("aria-pressed",String(v));
    viewers.forEach((s,i)=>{s.zoom=v ? 4 : 1; buffer(i);});
  }
  function start() {
    if(data.version!==1 || data.layouts.length!==160 || data.atoms!==10095 || data.mass_mDa!==121998151 ||
        data.axes.join()!=="04,15,26,37" || !scene || data.shared.length!==80 ||
        data.layouts.some((r,i)=>r.id!=="test-"+String(i>>1).padStart(3,"0")+"-"+(i%2) ||
          r.menu.length!==4 || r.menu.join()!==data.layouts[i^1].menu.join() || r.margins.length!==4)) throw Error("Missing positions");
    stock={z:unpack(data.stock.z,Uint8Array), xyz:unpack(data.stock.xyz,Float64Array), bonds:unpack(data.stock.bonds,Uint16Array)};
    caps=new Map(data.caps.map(([a,b,x])=>[a*65536+b,x]));
    driver=original();
    for(let j=0;j<80;j++) $("pair").add(new Option("Pair "+pad(j+1)+" / 80",j));
    for(let i=0;i<2;i++) {
      const v=new scene.Viewer($("scene"+i),sz=>sync(i,sz));
      viewers.push(v);
      v.view="face";v.reset();
      v.node.addEventListener("keydown",e=>{
        if((e.key==="Home" || e.key==="0") && !e.altKey && !e.ctrlKey && !e.metaKey) $("home").click();
      });
      table[i].querySelectorAll(".files button").forEach(b=>b.addEventListener("click",()=>save(i,b.dataset.type)));
    }
    for (let a=-1;a<4;a++) button($("axis"),a===-1 ? "Weakest" : diameter(a),()=>{
      axis=a;
      buffer(0);buffer(1);twists();
    });
    $("pair").onchange=e=>display(Number(e.target.value));
    $("back").onclick=()=>display(pair-1);
    $("forward").onclick=()=>display(pair+1);
    $("local").onclick=()=>detailed(!close);
    $("xray").onclick=()=>{
      marks=!marks;
      $("xray").setAttribute("aria-pressed",String(marks));
      viewers[0].redraw();viewers[1].redraw();
    };
    $("closer").onclick=()=>viewers[0].magnify(1);
    $("wider").onclick=()=>viewers[0].magnify(-1);
    $("home").onclick=()=>{detailed(false);viewers.forEach(v=>v.reset());};
    $("submit").onclick=()=>{
      if(history.has(pair)) {
        let next=(pair+1)%80;
        if(history.size<80) while(history.has(next)) next=(next+1)%80;
        display(next);
        $("pair").focus();
        $("pair").scrollIntoView({block:"start"});
      } else {
        history.set(pair,now.slice());
        view(now.slice());
        $("heading").focus();
        $("heading").scrollIntoView({block:"start"});
      }
    };
    display(0);
    $("lab").hidden=false;
  }
  try {start();} catch {
    $("problem").textContent="Couldn’t load the repair drawings. Open the complete gallery folder to try again.";
    $("problem").hidden=false;
  }
})();
