/* Compare whole-atom carbon edits at fixed mass within each search. */
(() => {
  "use strict";
  const $=k=>document.getElementById(k);
  const second=window.nanoSecondDesign;
  const board=second?.board??window.nanoSplits, grades=second?.grades??window.nanoSplitGrades, data=window.nanoSupports, scene=window.nanoView;
  const home=[81.5,0,-5.75], viewIds=["whole","first","second","last"];
  const methods=second?.methods??{initial:"First split",parent:"Parent",reference:"Reference"};
  const settings={low:1065,middle:1070,high:1075};
  const el=(t,x,cls="")=>{const n=document.createElement(t);n.textContent=x;n.className=cls;return n;};
  const tell=(k,x)=>{$(k).textContent=x;};
  const pressed=(node,v)=>node.setAttribute("aria-pressed",String(v));
  const fmt=(x,n=3)=>x==null?"—":x.toLocaleString("en-US",{minimumFractionDigits:n,maximumFractionDigits:n});
  const signed=(x,n=3)=>x==null?"—":(x>0?"+":"")+fmt(x,n);
  const sign=k=>k[0]+"–"+k[1]+" "+(k[2]==="+"?"+":"−");
  const count=r=>r.filter(x=>x.passed).length;
  const status=t=>t.passed?"Pass":!t.valid?"Invalid":!t.returns?"No return":t.along_mdeg<20?"Low":"High";
  const option=(parent,label,value)=>{
    const x=el("option",label);x.value=value;parent.append(x);
  };
  let accumulated,stock,viewer,part,center=home,marks=true,capture=false,mode=0;
  let root,arm,branchData,rows,route,step,key,row,model,gone,measured,formula,targets=[];
  let source="parent",level="middle";
  const parent=()=>board.parents[root];
  const names=new Map(),tickets=new Map();
  const node=i=>rows[i];
  const metric=r=>r.margin;
  const torque=()=>settings[level];
  const calibration=()=>second||source==="parent"?{angles:parent().angles,k:board.shapes[parent().index][4]}:board.reference;
  function forecast(k,t) {
    if(!k)return null;
    const f=calibration(),j=t>>1;
    return f.angles[t]*(f.k[j]/k[j]);
  }
  function attributes(index) {
    const [id,sha,drift,caps,k,loss,visits]=board.shapes[index];
    return {id,sha,drift,caps,k,loss,visits};
  }
  function decode(group) {
    const first=attributes(parent().index),f=calibration();
    const values=f.angles.map((_,t)=>forecast(first.k,t));
    const lead=Math.min(...values.map(x=>Math.min(x-20,40-x)));
    let generation=0;
    const out=[{shape:parent().index,parent:-1,depth:0,cuts:[],fill:[],margin:Math.round(lead*board.scale)}];
    for (const [i,[before,shape,cuts,fill,a,b]] of group.rows.entries()) {
      if(group.starts[generation+1]===i+1)generation++;
      out.push({parent:before,shape,cuts,fill,depth:generation+1,turn:i+1-group.starts[generation],margin:second||source==="parent"?a:b});
    }
    return out;
  }
  function orbit() {
    const {z,xyz}=part;
    const focus=mode===0?[]:mode===3?part.restored:row.cuts[mode-1];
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
      $(id).disabled=Boolean(i&&(!step||i===2&&step!==1));
      pressed($(id),i===mode);
    });
    $("marks").disabled=!step;
  }
  function lens(i) {
    mode=step&&!(i===2&&step!==1)?i:0;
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
    ctx.fillText((second?"Second Split":"Split Paths")+"   /   "+key+"   /   "+fmt(formula[3]/1000)+" Da",margin,h+1.45*size,w-2*margin);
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
      mass_mDa:formula[3],carbon_sha256:model.id,follower_sha256:model.sha,
      center_change_angstrom:model.drift,follower_carbons:formula[0],follower_hydrogens:formula[1],
      site_numbering:"Original H16 mask 963, zero-based. Removed and restored lists refer to the latest move.",
      absent_carbon_sites:gone,start:root,start_carbon_sha256:board.shapes[parent().index][0],
      start_absent_carbon_sites:parent().absent,search_carbon_loss:arm,step,visit:route[step],
      route:route.slice(1,step+1).map(i=>{
        const x=node(i);
        return {generation:x.depth-1,turn:x.turn,visit:i,carbon_sha256:board.shapes[x.shape][0],
          remove:x.cuts,fill:x.fill};
      }),
      ...(second?second.extra(model.id):{}),
      model:{calibration:second?"parent":source,margin_mdeg:row.margin==null?null:row.margin/board.scale,
        torque_pN_nm:board.torque_pN_nm,signed_loads:board.tags,
        estimates_mdeg:board.tags.map((_,j)=>forecast(model.k,j)),k_A2:model.k},
      measured_name:names.get(model.id)??null,loads:measured?.levels??null,launches:measured?.motion??null,
      geometry_sources:board.sources,measurement_sources:grades.sources
    });
    tell("exported","Created "+key+"."+kind);
  }
  function graph() {
    const canvas=$("graph"),w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h)return;
    canvas.width=2*w;canvas.height=2*h;
    const ctx=canvas.getContext("2d");ctx.scale(2,2);
    const color=k=>getComputedStyle(canvas).getPropertyValue("--"+k);
    const list=rows,index=list.map(metric);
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
    for(let j=0;j<=n;j++) if(j===0 || j===n || (second ? j%Math.ceil(34*n/(U-X))===0 && n-j>=Math.ceil(34*n/(U-X)) : w>=370 || (!(j%2)&&n-j>1)))ctx.fillText(j?"G"+(j-1):"S",X+j*(U-X)/n,h-13);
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
    const margin=row.margin===null?"No spring solution":signed(row.margin/board.scale)+" mdeg";
    const note=unresolved?" Omitted "+unresolved+(unresolved===1?" failed solve.":" failed solves."):"";
    const description=margin+" at step "+step+". All eight spring estimates fit the band at zero or above."+note;
    tell("reading",description);
    canvas.setAttribute("aria-label","Spring margin from start to G"+(n-1)+" for "+(rows.length-1)+" visits. "+description);
  }

  function trials() {
    const name=names.get(model.id);
    if(!measured?.levels[level])level="middle";
    const v=measured?.levels[level];
    if(!second)for(const k of Object.keys(settings)){
      $(k).disabled=k!=="middle"&&!measured?.levels[k];
      pressed($(k),k===level);
    }
    tell("identified",name?name+" · Simulated":model.id.slice(0,12)+" · Spring estimate");
    tell("pass",v?count(v)+"/8 at "+fmt(torque(),0)+" pN nm":"No force test");
    tell("estimator",second?"Spring":methods[source]);
    tell("observation",v?count(v)+" of 8 loads passed on this wheel. "+(v[4].passed&&v[5].passed?
      "Both directions across 2–6 passed.":"The weak diameter missed at least one direction.") :
      "This wheel was only evaluated with springs. Choose a nomination for the separate force test.");
    const methodsHere=tickets.get(model.id);
    tell("controls",methodsHere?"Chosen by "+[...methodsHere].map(t=>methods[t]).join(", ")+". The same drawing shares measurements across searches." :
      step?"Spring results describe the wheel at 1,070 pN nm.":"This starting wheel comes from Evolving Paths. All eight original tests are shown.");
    const table=$("directions");
    table.replaceChildren();
    for (const [j,tag] of board.tags.entries()) {
      const t=v?.[j],line=el("tr","",tag.startsWith("26")?"weak":"");
      const title=el("th",sign(tag));
      title.scope="row";
      const mark=el("td",t?status(t):"—");
      if(t)mark.dataset.ok=t.passed;
      line.append(title,el("td",level==="middle"?fmt(forecast(model.k,j)):"—"),el("td",fmt(t?.along_mdeg)),mark);
      table.append(line);
    }
    tell("limits",(level==="middle"?"Spring estimates use the chosen calibration.":"Spring estimates are only shown at 1,070 pN nm.")+
      " The buttons show the requested load. Grades use unrounded values. The export includes actual torques.");
    if(second)second.details(model.id,methodsHere,v,branchData,route,step);
    const m=measured?.motion;
    $("dynamic").hidden=!m;
    if(!second)$("shaftMap").hidden=!m;
    if(!m)return;
    tell("running",m.passing+" of 32 starts passed every interval on both grids. "+m.two_way+" of 16 openings passed in both directions.");
    tell("work","Brake work averaged "+fmt(m.mean_eV_per_kDa,6)+" eV per kDa per interval, counting zero for a failed start.");
    const table2=$("runs");
    table2.replaceChildren();
    for(let i=0;i<3;i++) {
      const line=el("tr",""),name=["Open","Forward","Reverse"][i];
      const head=el("th",name);head.scope="row";line.append(head);
      for(let j=0;j<16;j++){
        if(!i){const h=el("th",j);h.scope="col";line.append(h);continue;}
        const ok=m.grades[i-1][j];
        const label=name+" "+j+" · "+(ok?"pass":"miss");
        const cell=el("td",ok?"+":"×");
        cell.dataset.index=(i-1)*16+j;
        cell.dataset.ok=ok;cell.title=label;cell.setAttribute("aria-label",label);line.append(cell);
      }
      table2.append(line);
    }
    matchedStart();
  }

  function choices() {
    if(second) {
      second.compare(model.id,source,branch);
      return;
    }
    const chosen=$("method").value;
    const table=$("players");
    if(table.dataset.method!==chosen){
      table.dataset.method=chosen;
      table.replaceChildren();
      let passes=0,unique=new Set();
      for(const name of Object.keys(board.parents)){
        const line=el("tr","");
        const title=el("th",name.slice(-3));title.scope="row";line.append(title);
        for(const search of board.branches.filter(x=>x.root===name)) {
          const [visit,id]=search.nominations[chosen];
          const winner=grades.wheels[id],n=count(winner.levels.middle);
          passes+=n;unique.add(id);
          const cell=el("td","");
          const button=el("button",n);
          button.append(el("span"," / 8"));
          button.dataset.key=winner.carbon_sha256;
          button.dataset.loss=search.loss;
          button.dataset.root=name;
          button.title=id+" · start "+name.slice(-3)+" · "+search.loss+" C removed · "+n+" of 8 loads";
          button.setAttribute("aria-label",button.title);
          button.onclick=()=>{
            $("source").value=chosen==="reference"?"reference":"parent";
            level="middle";
            branch(name,search.loss,visit);
            $("wheel").focus({preventScroll:true});
            $("lab").scrollIntoView({block:"start"});
          };
          cell.append(button);line.append(cell);
        }
        table.append(line);
      }
      tell("tally",methods[chosen]+" scored "+passes+"/96 across twelve nominations. These entries share "+unique.size+" distinct wheels.");
    }
    for(const b of table.querySelectorAll("button")){
      pressed(b,b.dataset.key===model.id&&b.dataset.root===root&&Number(b.dataset.loss)===arm);
    }
  }

  function show(index) {
    if(!Number.isInteger(index)||index<0||index>=route.length)throw Error("Unknown step");
    step=index;
    row=node(route[step]);
    model=attributes(row.shape);
    if(model.loss!==(step?arm:-1))throw Error("Changed composition");
    formula=board.formulas[second?board.losses.indexOf(model.loss)+1:model.loss+1];
    const initial=new Set(parent().absent),absent=new Set(initial);
    for(const i of route.slice(1,step+1)){
      const r=node(i);
      for(const k of r.fill)if(!absent.delete(k))throw Error("Repeated fill");
      for(const k of r.cuts.flat()){
        if(absent.has(k))throw Error("Repeated cut");
        absent.add(k);
      }
    }
    gone=Array.from(absent).sort((a,b)=>a-b);
    part=second?stock.descendant(gone,row.cuts,row.fill,model.loss):step?stock.split(gone,row.cuts,row.fill,arm):stock.lineage(gone,[],[]);
    if(part.z.length!==formula[0]+formula[1]||part.bonds.length!==2*(formula[1]+formula[2]))
      throw Error("Inconsistent carbon wheel");
    accumulated={removed:gone.filter(k=>!initial.has(k)),restored:Array.from(initial).filter(k=>!absent.has(k))};
    measured=grades.wheels[names.get(model.id)];
    key=step?(second?"second-":"split-")+model.id.slice(0,12):root;
    marks=$("marks").value!=="none"&&Boolean(step);
    $("seek").value=step;
    $("seek").setAttribute("aria-valuetext","Step "+step+" of "+(route.length-1));
    $("back").disabled=!step;$("next").disabled=step===route.length-1;
    tell("where","Step "+step+" of "+(route.length-1));
    tell("wheelName",step?"G"+(row.depth-1)+" · #"+(row.turn+1)+" · "+fmt(formula[3]/1000)+" Da":(second?"Parent":"Start "+root.slice(-3))+" · "+fmt(formula[3]/1000)+" Da");
    const moved=row.cuts.map(c=>c.length).join(" + ");
    tell("edit",step?(step===1?"Cut "+moved+" carbon sites and fill "+row.fill.length+".":"Swap two chains of "+moved+" carbons each.")+
      " "+(accumulated.removed.length+accumulated.restored.length)+" sites differ from the start." :
      (second?"Begin with the qualified wheel":"Begin with gear "+root.slice(-3))+". Step forward to split the chains and fill one opening.");
    const saved=(board.formulas[0][3]-formula[3])/1000;
    tell("delta",step?fmt(saved)+" Da lighter":"Starting mass");
    tell("recipe",step?"Cut "+row.cuts.map(c=>c.join(", ")).join(" and ")+". Fill "+row.fill.join(", ")+".":"Original "+root+" wheel with the unchanged 8-tooth driver.");
    tell("body",fmt(part.z.length,0)+" atoms in the follower. Pair mass "+fmt(formula[3]/1000)+" Da. Center shift "+fmt(model.drift,5)+" Å.");
    tell("exported","");
    graph();trials();choices();
    if((!step&&mode)||(mode===2&&step!==1))lens(0);
    else orbit();
  }

  function endpoint(i,k) {
    if(!Number.isInteger(i)||i<1||i>=rows.length)throw Error("Unknown route");
    route=[i];
    while(i>0) {
      const item=node(i);
      if(!Number.isInteger(item.parent)||item.parent<0||item.parent>=i||
        node(item.parent).depth+1!==item.depth)throw Error("Broken route");
      route.unshift(i=item.parent);
    }
    $("target").value=route.at(-1);
    $("seek").max=route.length-1;
    show(k??(route.length-1));
  }

  function matchedStart(){
    const sign=Number($("launchSign").value),p=Number($("launchPosition").value),grid=Number($("launchGrid").value);
    const table=$("velocities");
    table.replaceChildren();
    const work=[];
    for(const [i,key] of [second?root:"grown-032",grades.selected].entries()){
      const s=grades.wheels[key].motion,r=s.intervals[sign][p];
      const line=el("tr",""),head=el("th",i?"Split":"Parent");
      head.scope="row";line.append(head);
      line.dataset.current=String(measured===grades.wheels[key]);
      for(const [speed] of r[grid]){
        const good=speed>=.9&&speed<=1.1;
        const td=el("td",fmt(speed*100,3)+(good?"":" ×"));
        td.dataset.pass=String(good);
        line.append(td);
      }
      table.append(line);
      const observed=r.map(b=>b.reduce((sum,v)=>sum+v[1],0)/3);
      const credit=s.grades[sign][p]?Math.min(...observed):0;
      work.push([observed[grid],credit]);
    }
    for(const cell of $("runs").querySelectorAll("td"))cell.dataset.active=String(Number(cell.dataset.index)===16*sign+p);
    const [parent,child]=work,duo=(j)=>fmt(parent[j],4)+" and "+fmt(child[j],4)+" eV";
    tell("workReadout","Mean brake work for parent and split at this step was "+duo(0)+" per interval. With a zero for a missed start, the two-grid scores are "+duo(1)+".");
    if(second)second.match(p,sign,grid);
    else $("recovered").hidden=p===1&&sign===0;
  }

  function branch(start,which,to,at) {
    root=start;arm=which;source=$("source").value;
    if(!second)$("root").value=root;
    $("arm").value=arm;
    branchData=board.branches.find(r=>r.root===root&&r.loss===arm);
    rows=decode(branchData);
    const pick=branchData.nominations[source][0];
    const target=$("target");
    target.replaceChildren();
    let list;
    for(let i=1;i<rows.length;i++) {
      const r=rows[i],g=r.depth-1;
      if(!r.turn){
        list=el("optgroup","");
        list.label="G"+g+(g===0?" · First splits":" · Refinements");
        target.append(list);
      }
      const label="G"+g+" · "+(r.turn+1)+" · "+(r.margin==null?"Unresolved":signed(r.margin/board.scale))+(i===pick?" ★":"");
      option(list,label,i);
    }
    endpoint(to??pick,at);
  }
  function start() {
    if(second)second.validate(data.driver_sha256);
    else if(board.version!=="gallery-splits-1"||board.torque_pN_nm!==1070||
      board.driver!==data.driver_sha256||board.formulas[0][3]!==data.mass_mDa||
      board.tags.join()!=="04+,04-,15+,15-,26+,26-,37+,37-"||
      board.visits!==4760||board.distinct!==3864||board.branches.length!==12||
      grades.version!=="gallery-split-results-1"||grades.search!==board.sources["reports/split-search.json"])
      throw Error("Different split archive");
    if(grades.synthetic)document.querySelector(".eyebrow").textContent="Gallery test · Synthetic grades";
    stock=window.nanoCarbon(data,scene,board.extra);
    viewer=new scene.Viewer($("wheel"),project);
    viewer.view="face";viewer.reset();
    if(!second)for(const name of Object.keys(board.parents))option($("root"),name.slice(-3),name);
    for(const [name,w] of Object.entries(grades.wheels)){
      if(names.has(w.carbon_sha256)||w.levels.middle.length!==8)throw Error("Incomplete test series");
      names.set(w.carbon_sha256,name);
    }
    let focus;
    for(const group of board.branches) {
      for(const [method,[visit,name]] of Object.entries(group.nominations)){
        const key=board.shapes[group.rows[visit-1][1]][0];
        if(names.get(key)!==name)throw Error("Different nominated wheel");
        if(!tickets.has(key))tickets.set(key,new Set());
        tickets.get(key).add(method);
        if(name===grades.selected&&(!focus||method==="parent"&&focus[3]!=="parent"))focus=[group.root,group.loss,visit,method];
      }
    }
    if(!focus||(second?names.size!==tickets.size+1:names.size!==21||tickets.size!==17))throw Error("Incomplete test panel");
    for(let i=0;i<16;i++)option($("launchPosition"),String(i),i);
    $("launchPosition").value="1";
    for(const k of ["launchPosition","launchSign","launchGrid"])$(k).onchange=matchedStart;
    if(!second)$("recovered").onclick=()=>{
      $("launchPosition").value="1";$("launchSign").value="0";matchedStart();
      $("launchPosition").focus({preventScroll:true});
    };
    if(!second)$("root").onchange=()=>branch($("root").value,arm);
    $("arm").onchange=()=>branch(root,Number($("arm").value));
    $("source").onchange=()=>second?branch(root,arm):branch(root,arm,route.at(-1),step);
    if(!second)$("method").onchange=()=>choices();
    if(!second)for(const k of Object.keys(settings))$(k).onclick=()=>{level=k;trials();};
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
    const match=location.hash.match(/^#(019|032|033|040)-([012])-(\d{1,3})$/);
    const linked=match&&board.branches.find(b=>b.root==="grown-"+match[1]&&b.loss===+match[2]);
    if(second)second.begin(branch,focus);
    else if(linked&&+match[3]<=linked.rows.length){
      const n=Number(match[3]);
      branch(linked.root,linked.loss,n||undefined,n?undefined:0);
    } else {
      $("method").value=focus[3];branch(...focus.slice(0,3));
    }
    new ResizeObserver(graph).observe($("graph"));
  }
  try{start();}catch(e){
    console.error(e);
    $("lab").hidden=true;
    tell("problem","Couldn’t open the routes. Check that the complete gallery is available.");
    $("problem").hidden=false;
  }
})();
