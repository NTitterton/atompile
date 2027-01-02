/* Verify the compact play_brakes file and recompute every displayed credit from its raw starts. */
window.brakeRecord=(()=>{
  "use strict";
  const {codes,loads,complete,scale}=window.cutCredit;
  const indices=Array.from({length:16},(_,i)=>i);
  const sum=xs=>xs.reduce((a,b)=>a+b,0);
  const assert=value=>{if(!value)throw Error("Inconsistent launch record.");};
  const same=(a,b)=>{
    if(a===b)return true;
    if(!a||!b||typeof a!=="object"||typeof b!=="object"||Array.isArray(a)!==Array.isArray(b))return false;
    const keys=Object.keys(a);
    return keys.length===Object.keys(b).length&&keys.every(k=>Object.hasOwn(b,k)&&same(a[k],b[k]));
  };
  const digest=v=>typeof v==="string"&&/^[0-9a-f]{64}$/.test(v);
  const protocol="88e38c32909588462cb477232395b84e634227105076731ef29aa8575a393a27";

  function decode(raw){
    assert(Array.isArray(raw)&&raw.length===3);
    const [flags,energy,stamp]=raw;
    assert(Array.isArray(flags)&&flags.length===5&&digest(stamp));
    assert(typeof energy==="string"&&energy.length<=2048);
    const bytes=atob(energy);
    assert(btoa(bytes)===energy&&bytes.length%12===0);
    const view=new DataView(Uint8Array.from(bytes,c=>c.charCodeAt(0)).buffer);
    const masks=flags.map(s=>{
      assert(typeof s==="string"&&/^[0-9a-f]{32}$/.test(s));
      return BigInt("0x"+s);
    });
    let next=0;
    const starts=Array.from({length:128},(_,i)=>{
      const passed=masks.map(mask=>Boolean(mask&(1n<<BigInt(i))));
      if(!passed.every(Boolean))return {passed,ok:false,credit:0};
      const quantity=()=>{const v=view.getUint32(next,true);next+=4;return v;};
      const input=quantity(),work=quantity(),uniform=quantity();
      assert(input>0&&input<=400*scale&&work<=405*scale&&uniform<=work&&work*1000<=input*1011+2011);
      const credit=Math.min(scale,Math.floor((uniform*scale+Math.floor(input/2))/input));
      return {passed,ok:true,credit,input,work,uniform};
    });
    assert(next===view.byteLength);
    const credit=sum(starts.map(v=>v.credit));
    const survived=loads.map((_,k)=>starts.filter(v=>v.passed[k]).length);
    const robust=starts.filter(v=>v.ok).length;
    return {starts,grade:{credit,survived,robust,score:credit/(128*scale)}};
  }

  function combine(steps){
    let flags=0n,robust=0;
    const starts=Array.from({length:128},(_,j)=>{
      const readings=steps.map(v=>v.starts[j]);
      const ok=readings.every(t=>t.ok);
      if(ok){flags|=1n<<BigInt(j);robust++;}
      return {ok,readings,credit:ok?sum(readings.map(v=>v.credit)):0};
    });
    const openings=indices.map(j=>sum(starts.slice(j*8,j*8+8).map(v=>v.credit)));
    const credit=sum(openings),mask=flags.toString(16).padStart(32,"0");
    const score=credit/(128*scale*steps.length);
    return {starts,grade:{robust,credit,score,openings,mask}};
  }

  function rank(choices,proposal,mode){
    const answer=proposal.answer,chosen=choices[answer][mode].grade;
    const steps=mode==="screen"?["20fs"]:["5fs","1.25fs"];
    const divisor=steps.length*scale*128,opening_divisor=divisor/16;
    const grade=k=>choices[k][mode].grade;
    const order=codes.slice().sort((a,b)=>grade(b).credit-grade(a).credit);
    const high=grade(order[0]).credit;
    const best=order.filter(a=>grade(a).credit===high);
    const tied=order.filter(a=>grade(a).credit===chosen.credit);
    const alternatives=indices.map(j=>{
      const score=k=>grade(k).openings[j];
      const peak=Math.max(...codes.map(score));
      return {opening:j,best:peak,chosen:score(answer),gain:peak-score(answer),answers:codes.filter(k=>score(k)===peak)};
    });
    const largest_gain=Math.max(...alternatives.map(a=>a.gain));
    const most_room=indices.filter(j=>alternatives[j].gain===largest_gain);
    const challenge=proposal.opening===null?null:alternatives[proposal.opening];
    const rank=order.indexOf(tied[0])+1;
    return {steps,summary:{answer,rank,tied,best,gap:high-chosen.credit,chosen,order,challenge,most_room,largest_gain,alternatives,divisor,opening_divisor}};
  }

  function read(doc){
    assert(doc.version==="play-brakes-1"&&doc.starts===128&&doc.protocol===protocol&&digest(doc.digest));
    assert(same(doc.brakes_pN_nm,loads)&&typeof doc.fine==="boolean"&&doc.traversals===2);
    assert(doc.source&&typeof doc.source==="object"&&!Array.isArray(doc.source)&&Object.keys(doc.source).length&&Object.values(doc.source).every(digest));
    const {drawing,answer,opening}=doc.proposal;
    assert(typeof drawing==="string"&&drawing.length===16&&/^[0-3]*X[0-3]*Y[0-3]*$/.test(drawing));
    assert(codes.includes(answer)&&(opening===null||indices.includes(opening)));
    const proposal={drawing,answer,opening,completed:complete(drawing,answer)};
    assert(same(proposal,doc.proposal));
    const steps=doc.fine?["20fs","5fs","1.25fs"]:["20fs"];
    const modes=doc.fine?["screen","fine"]:["screen"];
    assert(doc.launches===16*128*5*steps.length&&Object.keys(doc.records).length===16&&Object.keys(doc.choices).length===16);
    const choices={};
    for(const k of codes){
      const wheel=complete(drawing,k),packed=doc.records[wheel];
      assert(Object.keys(packed).length===steps.length);
      const rows=steps.map(step=>decode(packed[step]));
      const measurements=Object.fromEntries(steps.map((key,i)=>[key,rows[i].grade]));
      const entry={wheel,measurements,screen:combine(rows.slice(0,1))};
      if(doc.fine)entry.fine=combine(rows.slice(1));
      const expected={wheel,measurements};
      for(const mode of modes)expected[mode]=entry[mode].grade;
      assert(same(expected,doc.choices[k]));
      choices[k]=entry;
    }
    const panels={};
    assert(Object.keys(doc.summary).length===modes.length);
    for(const mode of modes){
      panels[mode]=rank(choices,proposal,mode);
      assert(same(panels[mode].summary,doc.summary[mode]));
    }
    return {proposal,choices,panels};
  }
  // Six Teeth uses these same per-step records and joint-start rule.
  return {read,decode,combine};
})();
