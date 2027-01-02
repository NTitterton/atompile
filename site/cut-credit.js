/* Two Cuts scoring for the results page. The blind editor never loads this module. */
window.cutCredit = (() => {
  "use strict";
  const scale=1000000, block=8*scale, unit=128*scale;
  const codes=Array.from({length:16},(_,i)=>String(i>>2)+(i&3));
  const fields=["speed","torque"], motion=["moving_forward","moving_reverse","cold_forward","cold_reverse"];
  const loads=[650,787.5,925,1062.5,1200];
  const valid=(v,inspector)=>inspector?Number.isInteger(v)&&v>=0&&v<16:codes.includes(v);
  const complete=(drawing,v)=>drawing.replace("X",v[0]).replace("Y",v[1]);
  const holes=w=>[w.indexOf("X"),w.indexOf("Y")];
  const max=v=>Math.max(...v);
  const sum=v=>v.reduce((a,b)=>a+b,0);
  const required=(condition,msg)=>{if(!condition)throw Error(msg);};
  // Accept exactly two scalar fields. Check both key tokens, including escaped
  // spellings, before JSON.parse can silently discard a repeated key.
  const string=String.raw`"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"`;
  const scalar="(?:"+string+"|-?(?:0|[1-9][0-9]*))";
  const member="("+string+")[ \\t]*:[ \\t]*"+scalar;
  const grammar=new RegExp("^[ \\t]*\\{[ \\t]*"+member+"[ \\t]*,[ \\t]*"+member+"[ \\t]*\\}[ \\t]*$");

  function submission(bytes,drafts,inspector=false){
    required(bytes instanceof Uint8Array&&bytes.length<=4*1024*1024,"Choose a JSONL file up to 4 MiB.");
    let raw;
    try{raw=new TextDecoder("utf-8",{fatal:true,ignoreBOM:true}).decode(bytes);}
    catch{throw Error("This file is not valid UTF-8.");}
    const lines=raw.split(/\r\n?|\n/);
    if(!lines.at(-1))lines.pop();
    const n=drafts.length,encoder=new TextEncoder();
    required(lines.length===n,"Expected "+n+" answers. Check the panel and use a final JSONL file.");
    const slots=new Map(drafts.map((d,i)=>[d.id,i])),out=Array(n).fill(null);
    lines.forEach((line,index)=>{
      const issue="Check the ID and "+(inspector?"opening":"pair of cuts")+" on line "+(index+1)+".";
      required(line.length<=4096&&encoder.encode(line).length<=4096,issue);
      const tokens=grammar.exec(line);
      required(tokens&&JSON.parse(tokens[1])!==JSON.parse(tokens[2]),issue);
      const row=JSON.parse(line);
      required(Object.hasOwn(row,"id")&&Object.hasOwn(row,"answer")&&slots.has(row.id)&&valid(row.answer,inspector),issue);
      const i=slots.get(row.id);
      required(out[i]===null,"Repeated drawing on line "+(index+1)+".");
      out[i]=row.answer;
    });
    return out;
  }

  // Per distinct wheel, store 5 × 128 pass flags then three little-endian
  // uint32 values in µeV for each start with all five passes, in start order.
  function record(raw,offset,word){
    const columns=new Int32Array(16),coverage=new Uint8Array(16),counts=new Uint8Array(5);
    const pass=new Uint8Array(128),sums=new Int32Array(128).fill(-1);
    const credit=new Int32Array(128);
    let end=offset+80,robust=0,total=0;
    for(let i=0;i<128;i++){
      let flags=0;
      for(let k=0;k<5;k++){
        const bit=(raw.getUint8(offset+16*k+(i>>3))>>(i&7))&1;
        counts[k]+=bit;flags|=bit<<k;
      }
      pass[i]=flags;
      if(flags!==31)continue;
      sums[i]=end;
      const supply=raw.getUint32(end,true),work=raw.getUint32(end+4,true),uniform=raw.getUint32(end+8,true);
      required(supply>0&&supply<=400*scale&&work<=405*scale&&uniform<=work&&work*1000<=supply*1011+2011,
        "Invalid energy in the launch file.");
      // Even the largest allowed product fits exactly below 2^53.
      const value=Math.min(scale,Math.floor((uniform*scale+Math.floor(supply/2))/supply));
      credit[i]=value;columns[i>>3]+=value;total+=value;
      coverage[i>>3]++;robust++;end+=12;
    }
    const energy=i=>sums[i]<0?null:[0,4,8].map(b=>raw.getUint32(sums[i]+b,true));
    return {word,end,columns,coverage,counts,pass,energy,credit,total,robust};
  }

  function choice(group,code,opening){
    const i=codes.indexOf(code),gear=group.gears[i],diff=group.best-gear.total;
    const loss=group.high.map((v,k)=>v-gear.columns[k]);
    const peak=max(loss),rank=1+group.gears.filter(g=>g.total>gear.total).length;
    return {code,gear,rank,diff,loss,peak,opening,gain:loss[opening],served:gear.columns[opening]};
  }

  function match(groups,actions,openings){
    const n=groups.length;
    required(n&&actions.length===n&&openings.length===n,"Incomplete panel.");
    const rows=groups.map((g,i)=>choice(g,actions[i],openings[i]));
    const metric=f=>sum(rows.map(f));
    const credit=metric(q=>q.gear.total),robust=metric(q=>q.gear.robust),best=metric(q=>+(q.diff===0));
    const sole=metric((q,i)=>+(q.diff===0&&groups[i].ties===1));
    const total=metric(q=>q.gain);
    return {rows,credit,mean:credit/(n*unit),rank:metric(q=>q.rank)/n,
      robust,starts:robust/n,shortfall:metric(q=>q.diff)/(n*unit),best,sole_best:sole,tied_best:best-sole,
      inspection:{total,regret:total/(n*block),score:metric(q=>q.served)/(n*block),
        worst:metric(q=>q.peak)/(n*block),optimal:metric(q=>+(q.gain===q.peak)),positive:metric(q=>+(q.gain>0))}};
  }

  function verifyLabels(table,inspector,n){
    const seeds=["27010171","27010172","27010173"];
    const labels=["league","supervised","fixed"].flatMap(k=>[k,...seeds.map(s=>k+"-"+s)]);
    if(!inspector)labels.push("base","zero","constant","position","local");
    required(Object.keys(table).length===labels.length&&labels.every(key=>{
      const a=table[key];
      return Array.isArray(a)&&a.length===n&&a.every(v=>valid(v,inspector));
    }),"Incomplete player records.");
  }

  function bytesOf(payload){
    if(Uint8Array.fromBase64)return Uint8Array.fromBase64(payload);
    const body=atob(payload),out=new Uint8Array(body.length);
    for(let j=0;j<body.length;j++)out[j]=body.charCodeAt(j);
    return out;
  }

  function panel(key,stock,data){
    const random=key==="test",n=random?480:120;
    const drafts=stock.panels[key],entry=data.panels[key];
    required(data.version===1&&data.step_fs===20&&data.loads.join()===loads.join()&&
      (random||key==="repeat")&&drafts.length===n&&entry.drawings===drafts.map(d=>d.drawing).join(""),
      "Answer key and drawings differ.");
    const {designers,inspectors}=entry;
    verifyLabels(designers,false,n);verifyLabels(inspectors,true,n);
    const raw=new DataView(bytesOf(entry.records).buffer);
    const bank=new Map(),pairs=new Map();
    let offset=0,robust=0,credit=0,passes=0;
    const groups=drafts.map((draft,i)=>{
      const {drawing,id}=draft;
      required(id==="cuts-"+key+"-"+String(i).padStart(4,"0")&&drawing.length===16&&/^[0-3]*X[0-3]*Y[0-3]*$/.test(drawing),
        "Invalid drawing.");
      const positions=holes(drawing).join();
      if(!pairs.has(positions))pairs.set(positions,[]);
      pairs.get(positions).push(i);
      const gears=codes.map(code=>{
        const w=complete(drawing,code);
        if(!bank.has(w)){
          const g=record(raw,offset,w);
          bank.set(w,g);offset=g.end;credit+=g.total;robust+=g.robust;passes+=sum(g.counts);
        }
        return bank.get(w);
      });
      const best=max(gears.map(g=>g.total));
      const high=codes.map((_,j)=>max(gears.map(g=>g.columns[j])));
      const top=gears.findIndex(g=>g.total===best),ties=gears.filter(g=>g.total===best).length;
      return {draft,gears,top,ties,best,high,others:pairs.get(positions)};
    });
    required(offset===raw.byteLength&&bank.size===(random?7680:1129)&&pairs.size===120&&
      Array.from(pairs.values()).every(v=>v.length===(random?4:1))&&
      credit===entry.credit&&robust===entry.robust&&passes===entry.passes,"Incomplete launch records.");
    const players={...designers,oracle:groups.map(g=>codes[g.top])};
    for(const [k,answers] of Object.entries(players)){
      const g=match(groups,answers,inspectors.league);
      const summary=entry.check[k];
      required(summary.length===5&&[g.credit,g.robust,g.best,g.sole_best,g.inspection.total].every((v,j)=>v===summary[j]),
        "Reference totals differ from the measured scores.");
    }
    return {key,drafts,groups,players,inspectors:{...inspectors},n};
  }
  return {panel,choice,match,codes,loads,submission,complete,fields,motion,scale,block,unit};
})();
