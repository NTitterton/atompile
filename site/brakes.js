/* Cold Loads. The two steps are independent measurements of the same start. */
(() => {
  "use strict";
  const $=id=>document.getElementById(id);
  const tell=(id,value)=>{$(id).textContent=value;};
  const el=(s,value="",cls="")=>{const a=document.createElement(s);a.className=cls;a.textContent=value;return a;};
  const press=(node,on)=>node.setAttribute("aria-pressed",String(on));
  const assert=b=>{if(!b)throw Error("Inconsistent Cold Loads data");};
  const data=window.nanoBrakes,raw=window.nanoBlanks;
  const titles=["Cold","Previous","Equal","Uniform"];
  const views=["pair","face","mesh","tip"];
  const ticks=["shared","gain","loss","miss"], glyph=["✓","+","−","·"];
  const wrap=n=>(n+16)%16;
  const asText=x=>x==null?"—":x.toLocaleString("en-US",{maximumFractionDigits:2});
  const capital=s=>s.charAt(0).toUpperCase()+s.slice(1);
  const place=i=>Math.floor(i/8);
  const action=i=>i%8;
  const describes=i=>{
    const [j,m,state]=data.starts[i],[a,b]=state.split("_");
    return [capital(m),a==="cold"?"rest":"rolling",b,"opening "+j].join(" · ");
  };
  const good=pair=>pair.every(x=>x[0]);
  const result=pair=>good(pair)?0:pair.some(x=>x[0])?2:1;
  let choice=0,control=1,brake=2,scope=-1,opening=7,program=7,view=0,tooth=1;
  let rig,parts,viewer,shot=false,factor=1;
  const sel=()=>opening*8+program;
  const a=()=>data.wheels[choice], b=()=>data.wheels[control];
  const matches=(w,id)=>scope<0?w.throughout.includes(id):good(w.starts[id][scope]);
  const changes=i=>matches(a(),i)?matches(b(),i)?0:1:matches(b(),i)?2:3;
  const keyNames=()=>["Both",titles[choice]+" only",titles[control]+" only","Neither"];
  const highlight=i=>a().pattern[i]!==b().pattern[i];
  function check(){
    assert(data.version===1&&raw.pair_mDa===data.pair_mDa&&data.pair_mDa===115570736);
    assert(data.starts.length===128&&data.steps_fs.join()==="5,1.25"&&data.loads_pN_nm.join()==="650,787.5,925,1062.5,1200");
    assert(data.wheels.length===4&&data.columns.join()==="ok,status,rejected,mean_torque_pN_nm,work_eV,supply_eV,uniform_eV,power_nW");
    data.starts.forEach(([j,m,q],i)=>assert(j===place(i)&&m===(action(i)<4?"speed":"torque")&&q===["moving_forward","moving_reverse","cold_forward","cold_reverse"][i%4]));
    const seen=new Set();
    for(const w of data.wheels){
      assert(!seen.has(w.pattern)&&/^[0-3]{16}$/.test(w.pattern)&&w.starts.length===128&&w.driver===raw.driver.sha256);
      seen.add(w.pattern);
      const ids=[],counts=[0,0,0,0,0];
      w.starts.forEach((band,id)=>{
        assert(band.length===5);
        band.forEach((pair,j)=>{
          assert(pair.length===2);
          pair.forEach(r=>{
            assert(r.length===8&&Array.isArray(r[2])&&r[0]===(r[1]==="completed"&&r[2].length===0));
            assert(r.slice(3).every(x=>r[1]==="completed"?Number.isFinite(x):x===null));
            if(r[0])assert(r[5]>0&&r[5]<=80&&r[4]>0&&r[6]<=r[4]+1e-10);
          });
          counts[j]+=Number(good(pair));
        });
        if(band.every(good))ids.push(id);
      });
      assert(ids.join()===w.throughout.join()&&counts.join()===w.counts.join());
    }
    assert(/^[a-f0-9]{64}$/.test(data.sources["reports/cold-loads.json"]));
  }

  function render(reset=false){
    const part=parts[choice],driver=rig.driver,atoms=[];
    const only=view===1||view===3,study=view===3;
    factor=study?4.7:1;
    const pos=rig.pose(part,opening),source=rig.pose(rig.body,opening);
    const ids=raw.tips[tooth].flat();
    // Keep the camera center fixed relative to the uncut tooth when comparing cuts.
    const center=[0,1,2].map(k=>ids.reduce((s,i)=>s+source[i*3+k],0)/ids.length);
    const t=Math.atan2(center[1],center[0]-81.5),c=Math.cos(t),s=Math.sin(t);
    function add(q,i,h,color,special=0){
      let x=q[3*i],y=q[3*i+1],z=q[3*i+2];
      if(study){
        x-=center[0];y-=center[1];z-=center[2];
        if(x*x+y*y+z*z>19*19)return;
        [x,y,z]=[81.5+factor*(-s*x+c*y),z*factor,-5.75+factor*(c*x+s*y)];
      }
      atoms.push(x,y,z,(special||(h ? .73 : .99))*factor,...color);
    }
    if(!only){
      const q=rig.pose(driver,opening);
      for(let i=0;i<driver.z.length;i++){
        const h=driver.z[i]===1;
        add(q,i,h,h?[.52,.67,1]:[.14,.29,.84]);
      }
    }
    viewer.driverCount=atoms.length/7;
    const mark=new Int8Array(part.z.length).fill(-1);
    part.pairs.forEach((pair,j)=>pair.forEach(i=>{mark[i]=j;}));
    for(let i=0;i<part.z.length;i++){
      const h=part.z[i]===1,j=mark[i];
      const active=j>=0&&(study?j===tooth:highlight(j));
      const tint=active?[.01,.59,.42]:h?[1,.68,.39]:[.91,.265,.075];
      add(pos,i,h,tint,active?1.1:0);
    }
    viewer.atoms=new Float32Array(atoms);
    viewer.view=only?"face":view===0?"pair":"teeth";
    views.forEach((id,i)=>press($(id),i===view));
    if(reset)home();
    viewer.pose(null);
    const note=study?"Tooth "+tooth+" · cut "+part.word[tooth]:view===1?"Driven wheel":view===0?"Nominal pair":"Contact region";
    tell("caption",titles[choice]+" · "+note+" · opening "+opening);
    $("wheel").setAttribute("aria-label",$("caption").textContent+", before seating");
  }
  function home(){
    viewer.reset();
    if(view===0)viewer.zoom=.93;
    if(view===1)viewer.zoom=Math.max(.67,Math.min(.89,1-106/$("wheel").clientHeight));
    if(view===3)viewer.zoom=1.42;
    viewer.redraw();
  }
  function resized(scale){
    const pixels=scale*factor;
    const step=[.2,.5,1,2,5,10,20,50].filter(q=>q*pixels<Math.min(125,$("wheel").clientWidth*.36)).pop()||.2;
    $("brakeRuler").style.width=step*pixels+"px";
    tell("unit",step+" Å");
    if(shot){shot=false;picture();}
  }

  function pattern(){
    const edits=[];
    for(const [j,node] of Array.from($("pattern").children).entries()){
      const delta=highlight(j);
      if(delta)edits.push(j);
      node.textContent=a().pattern[j];
      node.classList.toggle("delta",delta);
      press(node,j===tooth&&view===3);
      const l="Tooth "+j+", "+titles[choice]+" cut "+a().pattern[j]+", "+titles[control]+" cut "+b().pattern[j];
      node.setAttribute("aria-label",l);
      node.title=l;
    }
    tell("changed",edits.length+" changes vs "+titles[control]);
    const pair=raw.tips[tooth][a().pattern[tooth]];
    const detail=view===3?"Tooth "+tooth+" keeps carbon atoms "+pair[0]+" and "+pair[1]+". "+titles[control]+" uses cut "+b().pattern[tooth]+".":"Green marks a changed carbon pair. Choose a digit to look straight at that tip.";
    tell("tipLabel",detail);
  }

  function fleet(){
    for(const [i,node] of Array.from($("fleet").children).entries())press(node,i===choice);
    Array.from($("compare").options).forEach((o,i)=>{o.disabled=i===choice;});
    $("compare").value=String(control);
    tell("pairLegend",titles[choice]+" above · "+titles[control]+" below");
    tell("whoA",titles[choice]);
    tell("whoB",titles[control]);
  }
  const count=w=>w.starts[sel()].filter(good).length;
  const flag=obs=>obs[0]?"Pass":obs[1]!=="completed"?capital(obs[1].replaceAll("_"," ")):
    obs[2].map(k=>({settled:"Didn’t settle",support:"Support",clearance:"Clearance",supply:"Supply > 80 eV"}[k]||capital(k.replaceAll("_"," ")))).join(" · ");
  function inspect(){
    const i=sel(),[,m,q]=data.starts[i],[initial,direction]=q.split("_");
    $("motor").value=m;
    $("initial").value=initial;
    $("direction").value=direction;
    $("opening").value=String(opening);
    tell("number",opening);
    const icons=["✓","×","½"],states=["both pass","both fail","one passes"];
    for(const [j,node] of Array.from($("loadSet").children).entries()){
      const ra=result(a().starts[i][j]),rb=result(b().starts[i][j]);
      press(node,j===brake);
      [ra,rb].forEach((v,k)=>{
        const field=node.children[k+1];
        field.className=["yes","no","split"][v];
        field.textContent=icons[v];
      });
      const l=data.loads_pN_nm[j]+" pN nm, "+titles[choice]+" "+states[ra]+", "+titles[control]+" "+states[rb];
      node.title=l;
      node.setAttribute("aria-label",l);
    }
    tell("startStatus",titles[choice]+" "+count(a())+"/5 · "+titles[control]+" "+count(b())+"/5");
    $("detailRows").replaceChildren();
    for(let t=0;t<2;t++){
      const tr=el("tr"),th=el("th",data.steps_fs[t]+" fs");
      th.scope="row";
      tr.append(th);
      for(const w of [a(),b()]){
        const h=w.starts[i][brake][t],td=el("td");
        td.append(el("span",flag(h),h[0]?"pass":"fail"));
        if(h[3]!==null){
          td.append(el("small",asText(h[3])+" pN nm"));
          td.append(el("small",asText(h[4])+" / "+asText(h[5])+" eV"));
        }
        tr.append(td);
      }
      $("detailRows").append(tr);
    }
    tell("reading","At "+data.loads_pN_nm[brake]+" pN nm. Mean torque, then brake work / supply. Values on failed runs describe the motion and earn no credit. ½ means only one step passed.");
    pattern();
    markSelected(false);
  }
  function markSelected(focus){
    for(const [id,node] of cells.entries()){
      press(node,sel()===id);
      node.tabIndex=sel()===id?0:-1;
    }
    const node=cells[sel()];
    tell("selected",describes(sel())+" · "+keyNames()[changes(sel())]+(scope<0?" · all five brakes": " at "+data.loads_pN_nm[scope]+" pN nm"));
    if(focus)node.focus({preventScroll:true});
    const panel=$("grid").parentNode;
    const left=panel.getBoundingClientRect().left+$("grid").firstChild.offsetWidth+6;
    const right=panel.getBoundingClientRect().right-6;
    const rect=node.getBoundingClientRect();
    if(rect.left<left)panel.scrollLeft+=rect.left-left;
    if(rect.right>right)panel.scrollLeft+=rect.right-right;
  }
  function mean(w,common,loads,t){
    let work=0,supply=0,smooth=0,torque=0;
    for(const i of common){
      for(const j of loads){
        const h=w.starts[i][j][t];
        assert(h[0]);
        work+=h[4];supply+=h[5];smooth+=h[6];torque+=h[3];
      }
    }
    const n=common.length*loads.length;
    return n?[torque/n,work/n,supply/n,100*smooth/supply]:[null,null,null,null];
  }
  function ledger(common){
    const loads=scope<0?[0,1,2,3,4]:[scope];
    const values=[a(),b()].map(w=>[mean(w,common,loads,0),mean(w,common,loads,1)]);
    const paired=(stat,j)=>values.map((w,k)=>titles[k?control:choice]+" "+asText(w[j][stat])).join(" · ");
    $("ledger").replaceChildren();
    for(const [idx,name] of [[0,"Mean torque · pN nm"],[1,"Brake work · eV"],[3,"Uniform work / supply · %"]]){
      const box=el("article");
      box.append(el("span",name),el("strong",values.map(w=>asText(w[1][idx])).join(" / ")),el("span","5 fs · "+paired(idx,0)));
      $("ledger").append(box);
    }
    tell("common",titles[choice]+" / "+titles[control]+" at 1.25 fs, with the 5 fs result below. Only the "+common.length+" shared starts enter these comparisons. "+(common.length?"Each wheel contributes "+common.length*loads.length+" measurements per step.":"No common starts at this setting."));
  }
  const cells=Array(128);
  function matrix(){
    const count=[0,0,0,0],names=keyNames(),shared=[];
    cells.forEach((node,i)=>{
      const k=changes(i);
      node.className=ticks[k];
      node.textContent=glyph[k];
      count[k]++;
      if(k===0)shared.push(i);
      const s=describes(i)+", "+names[k];
      node.setAttribute("aria-label",s);
      node.title=s;
    });
    $("mapKey").replaceChildren();
    count.forEach((v,k)=>{
      const legend=el("span");
      legend.append(el("b",glyph[k],ticks[k]),document.createTextNode(names[k]+" "+v));
      $("mapKey").append(legend);
    });
    markSelected(false);
    ledger(shared);
  }
  function seek(i,focus=false){
    const moved=opening!==place(i);
    opening=place(i);
    program=action(i);
    if(scope>=0)brake=scope;
    inspect();
    if(moved)render();
    if(focus)markSelected(true);
  }
  function grid(){
    const zone=$("grid");
    zone.append(el("span","Start / Opening","corner"));
    for(let j=0;j<16;j++)zone.append(el("span",j));
    const rows=[6,7,4,5,2,3,0,1];
    rows.forEach((r,y)=>{
      const row=el("div"),[,m,q]=data.starts[r];
      row.append(el("b",capital(m)+(q.startsWith("cold")?" · rest":" · rolling")),el("small",q.endsWith("forward")?"Fwd":"Rev"));
      zone.append(row);
      for(let j=0;j<16;j++){
        const node=el("button"),id=j*8+r;
        cells[id]=node;
        node.onclick=()=>seek(id);
        node.onkeydown=e=>{
          if(e.ctrlKey||e.metaKey||e.altKey)return;
          const next={ArrowLeft:wrap(j-1)*8+r,ArrowRight:wrap(j+1)*8+r,ArrowUp:j*8+rows[(y+7)%8],ArrowDown:j*8+rows[(y+1)%8],Home:r,End:120+r}[e.key];
          if(!Number.isInteger(next))return;
          e.preventDefault();
          seek(next,true);
        };
        zone.append(node);
      }
    });
  }
  function showAll(reset=false){
    fleet();matrix();inspect();render(reset);
    tell("notice","");
  }

  const fileName=()=>["cold-loads",titles[choice].toLowerCase(),a().pattern,"opening",opening].join("-");
  function save(name,mime,data){
    const blob=data instanceof Blob?data:new Blob([data],{type:mime});
    const url=URL.createObjectURL(blob),link=el("a");
    link.href=url;link.download=name;
    document.body.append(link);
    link.click();link.remove();
    setTimeout(()=>URL.revokeObjectURL(url),30000);
    tell("notice","Prepared "+name);
  }
  const credit="Adapted from Tom Moore, Diamond Machine Parts (MIT). Edits by Nick Titterton (CC BY 4.0).";
  const origin="https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3";
  const license="https://creativecommons.org/licenses/by/4.0/";
  function atoms(kind){
    const partsHere=[rig.driver,parts[choice]];
    if(kind==="xyz"){
      const rows=[13880,fileName()+" | angstrom | nominal opening before seating | first 4518 atoms are the driver | "+credit+" "+license+" "+origin+" "+raw.cad_notice.replace(/\s+/g," ").trim()];
      for(const part of partsHere){
        const q=rig.pose(part,opening);
        part.z.forEach((z,i)=>rows.push([z===6?"C":"H",q[3*i],q[3*i+1],q[3*i+2]].join(" ")));
      }
      save(fileName()+".xyz","text/plain",rows.join("\n")+"\n");
      return;
    }
    function convert(r,sha256){
      const positions_angstrom=[],bond_index=[];
      for(let i=0;i<r.xyz.length;i+=3)positions_angstrom.push([r.xyz[i],r.xyz[i+1],r.xyz[i+2]]);
      for(let i=0;i<r.bonds.length;i+=2)bond_index.push([r.bonds[i],r.bonds[i+1]]);
      return {sha256,atomic_numbers:Array.from(r.z),positions_angstrom,bond_index};
    }
    const doc={
      wheel:titles[choice],pattern:a().pattern,pair_mDa:data.pair_mDa,sources:data.sources,
      coordinates:"Local coordinates in angstrom. Bonds use zero-based indices per part. Rotate about z using [cos, sin] before translation. Nominal pose before seating.",
      nominal:{...raw.positions[opening],translation_A:[[0,0,0],[81.5,0,-5.75]]},
      driver:convert(partsHere[0],a().driver),follower:convert(partsHere[1],a().follower),
      attribution:credit,cad_origin:origin,cad_notice:raw.cad_notice,data_license:license
    };
    save(fileName()+".json","application/json",JSON.stringify(doc)+"\n");
  }
  function picture(){
    const canvas=viewer.canvas,w=canvas.width,h=canvas.height;
    const size=Math.max(15,Math.round(.024*w)),pad=Math.round(size*1.2),out=document.createElement("canvas");
    out.width=w;out.height=h+Math.round(size*6.7);
    const ctx=out.getContext("2d");
    ctx.fillStyle="#ecefe9";ctx.fillRect(0,0,out.width,out.height);
    ctx.drawImage(canvas,0,0);
    ctx.fillStyle="#142129";ctx.font="bold "+size+"px sans-serif";
    ctx.fillText("Cold Loads   /   "+$("caption").textContent,pad,h+size*1.36,w-2*pad);
    ctx.font=size+"px monospace";
    ctx.fillText(a().pattern+"  ·  "+a().counts[2]+"/128 at 925 pN nm  ·  "+a().throughout.length+"/128 at all five",pad,h+size*2.86,w-2*pad);
    ctx.font=Math.floor(size*.84)+"px sans-serif";
    ctx.fillText("Before seating   ·   115,570.736 Da   ·   "+(view===3?"Selected carbon pair in green":"Green tips compared with "+titles[control]),pad,h+size*4.21,w-2*pad);
    ctx.fillText("Tom Moore (MIT)   ·   Edits by Nick Titterton (CC BY 4.0)",pad,h+size*5.64,w-2*pad);
    const name=fileName()+"-"+views[view]+(view===3?"-"+tooth:"")+".png";
    out.toBlob(blob=>{
      $("png").disabled=false;
      if(blob)save(name,"image/png",blob);
      else tell("notice","Image unavailable. Try resetting the view.");
    });
  }
  function csv(){
    const header=["wheel","tooth_pattern","opening","motor","initial","direction","brake_pN_nm","step_fs",...data.columns,"load_pass","all_five_pass","source_sha256","credit","license"];
    const lines=[header.join(",")];
    const cell=v=>v===null?"":typeof v==="string"?'"'+v.replaceAll('"','""')+'"':String(v);
    data.wheels.forEach((w,h)=>w.starts.forEach((row,i)=>{
      const [j,m,q]=data.starts[i];
      row.forEach((pair,l)=>pair.forEach((r,t)=>{
        const fields=[titles[h],"cut-"+w.pattern,j,m,...q.split("_"),data.loads_pN_nm[l],data.steps_fs[t],r[0],r[1],r[2].join(" "),...r.slice(3),
          good(pair),w.throughout.includes(i),data.sources["reports/cold-loads.json"],"Nick Titterton (CC BY 4.0)",license];
        assert(header.length===fields.length);
        lines.push(fields.map(cell).join(","));
      }));
    }));
    assert(lines.length===5121);
    save("cold-loads.csv","text/csv;charset=utf-8",lines.join("\r\n")+"\r\n");
  }

  function example(j,d){
    choice=0;control=1;opening=j;program=d;brake=2;scope=2;
    $("scope").value="2";view=0;
    showAll(true);
    $("title").focus({preventScroll:true});
    $("title").scrollIntoView({block:"center"});
  }
  function bind(){
    data.wheels.forEach((w,i)=>{
      const box=el("button");
      box.append(el("span",titles[i],"name"),el("em","0"+(i+1)));
      for(const [n,s] of [[w.counts[2],"at 925"],[w.throughout.length,"all five"]]){
        const stat=el("span","","stat");
        stat.append(el("b",n),document.createTextNode(" "+s));
        box.append(stat);
      }
      box.onclick=()=>{
        if(i===control)control=choice;
        choice=i;
        showAll();
      };
      $("fleet").append(box);
      $("compare").add(new Option(titles[i],String(i)));
    });
    $("compare").onchange=()=>{control=Number($("compare").value);showAll();};
    for(let j=0;j<16;j++){
      const node=el("button");
      node.onclick=()=>{tooth=j;view=3;pattern();render(true);};
      $("pattern").append(node);
    }
    views.forEach((id,i)=>{$(id).onclick=()=>{view=i;pattern();render(true);};});
    $("in").onclick=()=>viewer.magnify(1);
    $("out").onclick=()=>viewer.magnify(-1);
    $("home").onclick=home;
    $("opening").oninput=()=>{opening=Number($("opening").value);inspect();render();};
    for(const [id,d] of [["back",-1],["next",1]]){
      $(id).onclick=()=>{opening=wrap(opening+d);inspect();render();};
    }
    for(const id of ["motor","initial","direction"]){
      $(id).onchange=()=>{
        const m=$("motor").value,s=$("initial").value+"_"+$("direction").value;
        program=data.starts.slice(0,8).findIndex(v=>v[1]===m&&v[2]===s);
        inspect();
      };
    }
    data.loads_pN_nm.forEach((n,i)=>{
      const node=el("button");
      node.append(el("b",n),el("span"),el("span"));
      node.onclick=()=>{brake=i;inspect();};
      $("loadSet").append(node);
      $("scope").add(new Option(n+" pN nm",String(i)));
    });
    $("scope").onchange=()=>{
      scope=$("scope").value==="all"?-1:Number($("scope").value);
      if(scope>=0)brake=scope;
      matrix();inspect();
    };
    $("title").tabIndex=-1;
    $("three").onclick=()=>example(3,7);
    $("seven").onclick=()=>example(7,7);
    $("loss").onclick=()=>example(3,6);
    $("png").onclick=()=>{$("png").disabled=true;shot=true;viewer.redraw();};
    $("xyz").onclick=()=>atoms("xyz");
    $("json").onclick=()=>atoms("json");
    $("csv").onclick=csv;
    grid();
  }
  try{
    check();
    rig=window.carveWheel(raw);
    parts=data.wheels.map(w=>rig.assemble(w.pattern));
    bind();
    $("lab").hidden=false;
    new ResizeObserver(()=>markSelected(false)).observe($("grid").parentNode);
    viewer=new window.nanoView.Viewer($("wheel"),resized);
    showAll(true);
  }catch(error){
    $("lab").hidden=true;
    $("problem").hidden=false;
    tell("problem","Could not check the wheel data. Keep the gallery files together and open the page again.");
    throw error;
  }
})();
