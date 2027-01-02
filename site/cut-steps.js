/* Fine-grid measurements for submitted wheels only. Store shared totals as integer half-millionths. */
window.cutSteps = (() => {
  "use strict";
  const roles=["league","supervised","fixed","local"];
  const steps=["20fs","5fs","1.25fs","joint"];
  const motors=["all","speed","torque"];
  const fail=message=>{throw Error("Refinement data. "+message);};
  const require=(value,msg)=>{if(!value)fail(msg);};
  function unpack(text){
    require(typeof text==="string"&&text.length<=620,"Invalid record.");
    const bytes=atob(text);
    require(btoa(bytes)===text&&bytes.length>=80&&bytes.length<=464,"Unexpected encoding.");
    const pass=new Uint8Array(128),credit=new Uint32Array(128);
    let off=80;
    for(let j=0;j<128;j++){
      for(let k=0;k<5;k++)pass[j]|=((bytes.charCodeAt(16*k+(j>>3))>>(j&7))&1)<<k;
      if(pass[j]!==31)continue;
      require(off+3<=bytes.length,"Missing start.");
      const value=bytes.charCodeAt(off)+256*bytes.charCodeAt(off+1)+65536*bytes.charCodeAt(off+2);
      require(value<=1000000,"Excess work.");
      credit[j]=value;
      off+=3;
    }
    require(off===bytes.length,"Extra start.");
    return {pass,credit};
  }
  // One point equals two million half-millionths. The joint sum keeps odd numerators.
  function totals(rows){
    const stats=Object.fromEntries(motors.map(m=>[m,{n:m==="all"?128:64,good:0,units:0}]));
    for(let j=0;j<128;j++){
      if(!rows.every(g=>g.pass[j]===31))continue;
      const value=rows.length===1?2*rows[0].credit[j]:rows[0].credit[j]+rows[1].credit[j];
      for(const id of ["all",j%8<4?"speed":"torque"]){
        stats[id].good++;stats[id].units+=value;
      }
    }
    return stats;
  }
  function load(panel,raw){
    require(panel.key==="test"&&panel.n===480&&raw.version===1&&raw.order.join()===roles.join(),"Different panel.");
    const wheels=new Map(),choices={};
    for(const [word,x,y] of raw.rows){
      require(/^[0-3]{16}$/.test(word)&&!wheels.has(word),"Expected one record per wheel.");
      wheels.set(word, {short:unpack(x),fine:unpack(y)});
    }
    require(wheels.size===1092,"Wrong number of wheels.");
    const seen=new Set();
    for(const key of roles){
      const list=panel.players[key].map((code,i)=>{
        const group=panel.groups[i],gear=group.gears[window.cutCredit.codes.indexOf(code)];
        const row=wheels.get(gear.word);
        require(row,"Missing submitted wheel.");
        if(!seen.has(gear.word)){
          seen.add(gear.word);
          row.stats={"20fs":totals([gear]),"5fs":totals([row.short]),"1.25fs":totals([row.fine]),joint:totals([row.short,row.fine])};
          row.word=gear.word;
        }
        return row;
      });
      choices[key]=list;
      for(const [id,[passes,units]] of Object.entries(raw.check[key])){
        const [step,motor="all"]=id.split("-");
        const result=sum(list,step,motor);
        require(result.good===passes&&result.units===(step==="joint"?1:2)*units,"Totals differ from "+key+".");
      }
      require(list.length===480&&Object.keys(raw.check[key]).length===8,"Missing checks.");
    }
    require(seen.size===wheels.size,"Unrequested wheels.");
    return {choices,wheels};
  }
  function sum(list,step,motor){
    let good=0,units=0,n=0;
    for(const row of list){
      const r=row.stats[step][motor];
      good+=r.good;units+=r.units;n+=r.n;
    }
    return {good,units,n,mean:units/(2000000*n)};
  }
  function match(study,a,b,motor="all"){
    require(motors.includes(motor),"Unknown motor.");
    if(!roles.includes(a)||!roles.includes(b))return null;
    const left=study.choices[a],right=study.choices[b];
    const rows=steps.map(step=>{
      const A=sum(left,step,motor),B=sum(right,step,motor);
      const delta=left.map((q,i)=>q.stats[step][motor].units-right[i].stats[step][motor].units);
      const wins=delta.filter(v=>v>0).length,losses=delta.filter(v=>v<0).length;
      return {step,A,B,delta,wins,losses,ties:delta.length-wins-losses,
        gap:(A.units-B.units)/(A.n*2000000)};
    });
    const sign=i=>Math.sign(rows[0].delta[i])*Math.sign(rows[3].delta[i]);
    const switched=left.map((_,i)=>i).filter(i=>sign(i)<0);
    const different=left.reduce((n,q,i)=>n+(q.word!==right[i].word),0);
    return {a,b,motor,left,right,rows,switched,different};
  }
  return {load,match,unpack,totals,steps,motors,roles};
})();
