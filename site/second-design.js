/* The hands-on comparison uses frozen nominations, including repeated choices. */
window.nanoSecondDesign = (()=>{
  "use strict";
  const {board,grades}=window.nanoSecond;
  const methods={initial:"Initial",spring:"Spring",base:"GPT-OSS",supervised:"Supervised",fixed:"Fixed opponent",league:"Self-play"};
  const policies=["base","supervised","fixed","league"];
  const root="split-e5fe5d9e31f1";
  const $=id=>document.getElementById(id);
  const cell=(tag,text)=>{const x=document.createElement(tag);x.textContent=text;return x;};
  const put=(id,text)=>$(id).textContent=text;
  const count=k=>grades.wheels[k].levels.middle.filter(t=>t.passed).length;
  const chosen=grades.selected;
  const selected=grades.wheels[chosen];
  const figures=Object.values(grades.cases);
  const first=(arm,method)=>board.branches.find(b=>b.loss===arm).nominations[method];
  const idFor=c=>"second-"+c.slice(0,12);
  const label=k=>k[0]+"–"+k[1]+" "+(k.endsWith("+")?"+":"−");
  function validate(driver) {
    if(board.version!=="second-gallery-1"||board.driver!==driver||board.torque_pN_nm!==1070||
       board.tags.join()!=="04+,04-,15+,15-,26+,26-,37+,37-"||
       board.losses.join()!=="7,10,14"||board.branches.length!==3||
       board.formulas.map(x=>x[3]).join()!=="121984124,121898031,121861998,121813954"||
       board.visits!==board.branches.reduce((n,v)=>n+v.rows.length,0)||
       board.shapes.length!==1+board.visits||Object.keys(board.parents).join()!==root||
       grades.search!==board.sources["reports/second-split-search.json"]||
       !grades.wheels[root].motion||!selected.motion||!figures.length)throw Error("Incomplete second split record");
    for(const g of board.branches){
      if(g.root!==root||Object.keys(g.nominations).length!==6||!g.candidates.length)throw Error("Incomplete choices");
      for(const [i,name] of g.candidates.entries()) {
        const c=grades.cases[name];
        if(c.rank!==i+1||c.loss!==g.loss||idFor(board.shapes[g.rows[c.visit-1][1]][0])!==name||
           policies.some(k=>c.probabilities[k].length!==8||c.probabilities[k].some(p=>!(p>=0&&p<=1))))
          throw Error("Invalid shortlist");
      }
      for(const k of Object.keys(methods)){
        const [i,name]=g.nominations[k];
        if(name!==idFor(board.shapes[g.rows[i-1][1]][0])||
           (k!=="initial"&&(!grades.cases[name]||(k==="spring"?grades.cases[name].rank:grades.cases[name].orders[k])!==1)))
          throw Error("Different nomination");
      }
    }
  }
  function extra(key) {
    const vote=grades.cases[idFor(key)];
    return {ballot:vote??null,chosen_by:Object.keys(methods).filter(k=>board.branches.some(b=>b.nominations[k][1]===idFor(key))),
      motion_candidate:chosen,reference:root};
  }
  let current,open;
  function inspect(arm,method,visit,step) {
    $("source").value=method;
    open(root,arm,visit,step);
  }
  function focus() {
    $("wheel").focus({preventScroll:true});
    $("lab").scrollIntoView({block:"start"});
  }
  function begin(branch,preferred) {
    open=branch;
    const table=$("players");
    for(const [k,caption] of Object.entries(methods)){
      const line=cell("tr",""),head=cell("th",caption);head.scope="row";line.append(head);
      for(const arm of board.losses) {
        const [index,name]=first(arm,k),n=count(name),q=cell("td","");
        const b=cell("button",n+"");
        b.dataset.key=grades.wheels[name].carbon_sha256;
        b.dataset.method=k;b.dataset.arm=arm;
        b.title=caption+" · "+arm+" fewer carbons · "+n+" of 8 passed · "+name;
        b.setAttribute("aria-label",b.title);
        b.append(cell("span"," / 8"));
        b.onclick=()=>{inspect(arm,k,index);focus();};
        q.append(b);line.append(q);
      }
      table.append(line);
    }
    const wins=board.losses.map(n=>count(first(n,"league")[1]));
    const spring=board.losses.map(n=>count(first(n,"spring")[1]));
    const score=v=>v.reduce((x,y)=>x+y,0);
    put("tally","Self-play passed "+score(wins)+" of 24 signed tests and kept all eight at "+wins.filter(n=>n===8).length+
      " of three masses. Spring passed "+score(spring)+" of 24 and kept all eight at "+spring.filter(n=>n===8).length+" of three.");
    put("qualify","The 18 nominations selected "+(Object.keys(grades.wheels).length-1)+" distinct wheels. "+
      (count(chosen)===8?"Only the lightest complete pass goes on to the drive test.":"No lighter wheel passed every load. One goes on to the drive test for diagnosis."));
    const [parent,arm,index,method]=preferred;
    if(parent!==root)throw Error("Wrong parent");
    $("proceed").onclick=()=>{inspect(arm,method,index);focus();};
    $("short").onchange=()=>{
      const x=grades.cases[$("short").value];
      if(x)inspect(x.loss,$("source").value,x.visit);
    };
    let match=location.hash.match(/^#(7|10|14)-(initial|spring|base|supervised|fixed|league)(?:-(\d{1,4}))?$/);
    const g=match?board.branches.find(v=>v.loss===+match[1]):null;
    if(g&&(!match[3]||+match[3]<=g.rows.length)){
      inspect(g.loss,match[2],+match[3]||undefined,match[3]==="0"?0:undefined);
    }else inspect(arm,method,index);
  }
  function compare(id,method) {
    for(const b of $("players").querySelectorAll("button")){
      const active=b.dataset.key===id;
      b.setAttribute("aria-pressed",String(active));
      b.dataset.focus=String(active&&b.dataset.method===method);
    }
  }
  function details(id,methodsHere,trial,g,route,step) {
    const c=grades.cases[idFor(id)];
    put("controls",methodsHere?"Chosen by "+[...methodsHere].map(k=>methods[k]).join(", ")+". Shared nominations use one set of measurements.":
      step?"A spring estimate alone cannot establish a pass.":"The parent supplied the calibration angles. All eight of its original signed tests passed.");
    put("limits","Only nominated drawings and the starting wheel have signed tests. Values are rounded for display. The download includes actual torques.");
    if(!trial)put("observation",c?"This finalist received forecasts. No method nominated it for a force test.":"This drawing has a spring calculation only. Try one of the 18 nominations for measured loads.");
    const list=$("short");
    if(current!==g){
      current=g;
      list.replaceChildren();
      const empty=cell("option","Pick a finalist");empty.value="";empty.disabled=true;list.append(empty);
      for(const name of g.candidates) {
        const item=grades.cases[name];
        const opt=cell("option","Spring "+item.rank+" · "+name.slice(7,13)+(grades.wheels[name]?" · tested":""));
        opt.value=name;list.append(opt);
      }
    }
    list.value=c?idFor(id):"";
    $("beliefs").hidden=$("legend").hidden=!c;
    const rows=$("probRows");
    rows.replaceChildren();
    if(!c){
      put("modelNote",step?"The model did not see this drawing. Choose a finalist for its forecasts.":"The model compared only the lighter candidates. Choose one below.");
      return;
    }
    const ranks=Object.values(c.orders),low=Math.min(...ranks),high=Math.max(...ranks);
    put("modelNote","Spring ranked this wheel "+c.rank+" of "+g.candidates.length+". "+(low===high?"All four policies ranked it "+low+". ":"The four policy ranks span "+low+" to "+high+". ")+(trial?"Compare their predictions with the eight signed tests above.":"This finalist has no force test."));
    for(let i=0;i<=8;i++) {
      const tr=cell("tr",""),th=cell("th",i===8?"Rank":label(board.tags[i]));th.scope="row";tr.append(th);
      for(const k of policies){
        if(i===8){tr.append(cell("td",c.orders[k]));continue;}
        const ps=c.probabilities[k],p=ps[i],td=cell("td",(100*p).toFixed(1));
        td.title=methods[k]+" · "+label(board.tags[i])+" · "+(100*p).toFixed(9)+"%";
        td.style.setProperty("--chance",(100*p)+"%");
        if(p===Math.min(...ps))td.className="lowest";
        tr.append(td);
      }
      rows.append(tr);
    }
  }
  function match(j,sign,grid) {
    const parent=grades.wheels[root].motion,child=selected.motion;
    const note=count(chosen)===8&&child.passing===32?"The same lighter wheel passed all eight loads and all 32 starts.":
      "The lighter wheel fell short of the combined requirement.";
    const change=100*(child.mean_eV_per_kDa/parent.mean_eV_per_kDa-1);
    put("paired",note+" From parent to candidate, brake work went from "+parent.mean_eV.toFixed(4)+" to "+child.mean_eV.toFixed(4)+" eV per interval. Per unit mass it changed by "+(change>0?"+":"")+change.toFixed(4)+"%.");
    const label=sign?"reverse":"forward";
    const now=[parent,child].map(m=>m.grades[sign][j]?"pass":"miss");
    put("driveDetail","Opening "+j+" "+label+" across both grids — parent "+now[0]+", lighter wheel "+now[1]+".");
  }
  return {board,grades,methods,compare,details,validate,extra,match,begin};
})();
