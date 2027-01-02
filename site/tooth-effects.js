/* Six Teeth. Re-score stored brake masks at both time steps, then try every order.
   All path sums are exact integers. Divide only for the labels on screen. */
window.toothEffects = function(book) {
  "use strict";
  const check=ok=>{if(!ok)throw Error("Inconsistent Six Teeth measurements.");};
  const same=(a,b)=>{
    if(a===b)return true;
    if(!a||!b||typeof a!=="object"||typeof b!=="object"||Array.isArray(a)!==Array.isArray(b))return false;
    const keys=Object.keys(a);
    return keys.length===Object.keys(b).length&&keys.every(k=>Object.hasOwn(b,k)&&same(a[k],b[k]));
  };
  const verify=(a,b)=>check(same(a,b));
  const unit=256000000,steps=["5fs","1.25fs"];
  const labels={league:"Eight Moves · Self-play",local:"Eight Moves · Local rule",
    learned:"Two Cuts · Designer",search:"Two Cuts · Search"};
  const originals={"learned":"1000000000010000","search":"0000000103000000","league":"1010100000010101","local":"0010000001000000"};
  const names=Object.keys(labels),keys=["gain","loss","robust","credit"],starts=[...Array(128).keys()];
  const changed=w=>Array.from(w).flatMap((v,i)=>v==="0"?[]:[i]);
  const size=w=>changed(w).length;
  const sum=xs=>xs.reduce((n,x)=>n+x,0);
  const scores={},families={};
  check(book.version===1&&book.protocol==="4a015609d5c871e6a2e0beb7a14648781c8fd764461a398aa4f294341fa0bbbe");
  check(/^[0-9a-f]{64}$/.test(book.result));
  verify(book.steps,steps);
  verify(Object.keys(book.groups).sort(),names.slice().sort());
  check(Object.keys(book.drawings).length===69&&Object.keys(book.scores).length===69&&
        Object.keys(book.separate).length===69);
  for(const [w,raw] of Object.entries(book.drawings)){
    check(/^[0-3]{16}$/.test(w));
    verify(Object.keys(raw).sort(),steps.slice().sort());
    const readings=steps.map(step=>window.brakeRecord.decode(raw[step]));
    const {starts:records,grade}=window.brakeRecord.combine(readings);
    const {credit,robust,score,mask}=grade;
    const single=Object.fromEntries(steps.map((v,i)=>[v,readings[i].grade]));
    verify(book.scores[w],{credit,robust,score,mask});
    verify(book.separate[w],single);
    scores[w]={w,credit,robust,score,mask,records,single,size:size(w)};
  }
  function delta(before,after){
    const a=scores[before],b=scores[after];
    let gain=0,loss=0;
    for(const i of starts){
      if(a.records[i].ok&&!b.records[i].ok)loss++;
      if(!a.records[i].ok&&b.records[i].ok)gain++;
    }
    return {gain,loss,robust:gain-loss,credit:b.credit-a.credit};
  }
  function ordersOf(sites){
    if(!sites.length)return [[]];
    return sites.flatMap(i=>ordersOf(sites.filter(k=>k!==i)).map(p=>[i,...p]));
  }
  function best(a,b){
    const x=scores[a],y=scores[b];
    return y.robust-x.robust||y.credit-x.credit||x.size-y.size||(a<b?-1:a>b?1:0);
  }
  function analyze(full){
    const sites=changed(full),end=(1<<sites.length)-1;
    const wheels=Array.from({length:end+1},(_,bits)=>
      Array.from(full,(c,i)=>sites.includes(i)&&bits&(1<<sites.indexOf(i))?c:"0").join(""));
    const base=wheels[0],edges=new Map();
    for(const w of wheels)check(Object.hasOwn(scores,w));
    const step=(a,b)=>{
      const idx=a*64+b;
      if(!edges.has(idx))edges.set(idx,delta(wheels[a],wheels[b]));
      return edges.get(idx);
    };
    const qualified=wheels.slice(0,end).filter(w=>{
      const d=delta(full,w);
      return d.robust>=0&&d.credit>=0;
    }).sort((a,b)=>size(a)-size(b)||best(a,b));
    const matched=qualified.filter(w=>delta(full,w).loss===0);
    const paths=ordersOf(sites).map(order=>{
      const sequence=[0],moves=[];
      for(const i of order){
        const a=sequence[sequence.length-1],b=a|(1<<sites.indexOf(i));
        sequence.push(b);moves.push(step(a,b));
      }
      const counts=moves.every(d=>d.robust>=0&&d.credit>=0);
      const matched=counts&&moves.every(d=>d.loss===0);
      return {order,sequence,moves,counts,matched};
    });
    const stats=which=>{
      const subset=paths.filter(v=>v[which]);
      return {count:subset.length,example:subset.length?subset[0].order:null};
    };
    const parts=sites.map((site,i)=>{
      const flag=1<<i,values=paths.map(row=>row.moves[row.order.indexOf(site)]);
      const sums=Object.fromEntries(keys.map(k=>[k,sum(values.map(v=>v[k]))]));
      const ranges={};
      for(const k of ["credit","robust"]){
        const xs=values.map(v=>v[k]);
        ranges[k]=[Math.min(...xs),Math.max(...xs)];
      }
      return {site,cut:full[site],sums,ranges,orders:paths.length,
        alone:step(0,flag),last:step(end^flag,end),remove:wheels[end^flag],removal:step(end,end^flag)};
    });
    const overall=step(0,end),nonadditive={};
    for(const k of ["credit","robust"]){
      check(sum(parts.map(p=>p.sums[k]))===overall[k]*paths.length);
      nonadditive[k]=overall[k]-sum(parts.map(p=>p.alone[k]));
    }
    const result={full,matched,count_only:qualified,chosen:matched[0]||null,best:wheels.slice().sort(best)[0],
      overall,sites:parts,nonadditive,paths:{orders:paths.length,counts:stats("counts"),matched:stats("matched")}};
    return {full,sites,end,wheels,paths,step,result};
  }
  const all=new Set();
  for(const name of names){
    const group=analyze(originals[name]);
    verify(group.result,book.groups[name]);
    group.wheels.forEach(w=>all.add(w));
    families[name]=group;
  }
  check(all.size===69&&book.decision===(families.league.result.chosen!==null));
  return {labels,names,scores,families,delta,steps,unit,starts,loads:window.cutCredit.loads};
};
