/* Rebuild every frame of the Eight Moves study from the original wheels and replies. */
window.eightFrames = function(book) {
  "use strict";
  const n=120,coarse=128000000,joint=256000000;
  const arms=["league","local","simultaneous","supervised","fixed","base","position","constant"];
  const labels={league:"Self-play",local:"Local rule",base:"Frozen GPT-OSS",supervised:"Supervised",
    fixed:"Fixed opponent",simultaneous:"Independent moves",position:"Position rule",
    constant:"Always 00",initial:"Initial wheels"};
  const requireTest=v=>{if(!v)throw Error("Incomplete Eight Moves measurements");};
  const integer=Number.isSafeInteger;
  const word=w=>typeof w==="string"&&/^[0-3]{16}$/.test(w);
  const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
  const cycles=[...Array(n).keys()];
  function order(i,t){
    requireTest(integer(i)&&integer(t)&&i>=0&&i<n&&t>=0&&t<8);
    const p=Math.floor(i/8),k=(i+t)%8;
    if(k===0)return [p,15];
    return [(p+15-k)%15,(p+k)%15].sort((a,b)=>a-b);
  }
  function pack(row,fine){
    if(row===null)return {credit:0,count:0,mask:"0".repeat(32),valid:false};
    requireTest(Array.isArray(row)&&row.length===2);
    const [credit,part]=row;
    let count=part;
    if(fine){
      requireTest(typeof part==="string"&&/^[0-9a-f]{32}$/.test(part));
      count=Array.from(part,x=>parseInt(x,16).toString(2).split("1").length-1).reduce((a,b)=>a+b,0);
    }
    requireTest(integer(count)&&count>=0&&count<=128&&integer(credit)&&credit>=0&&
                credit<=count*(fine?2000000:1000000));
    return {credit,count,mask:fine?part:null,valid:true};
  }
  function row(item){
    requireTest(word(item)&&Object.hasOwn(book.coarse,item));
    const a=pack(book.coarse[item],false);
    const b=Object.hasOwn(book.fine,item)?pack(book.fine[item],true):null;
    requireTest(!b||b.valid===a.valid);
    return {word:item,quick:a,fine:b};
  }
  const used=new Set(),refined=new Set();
  const success=(mask,k)=>!!(parseInt(mask[31-(k>>2)],16)&(1<<(k%4)));
  function paths(key,i){
    const start=book.initial[i],answers=book.actions[key][i];
    requireTest(word(start)&&word(answers));
    const frames=[row(start)];
    requireTest(frames[0].fine?.valid);
    used.add(start);refined.add(start);
    for(let j=0;j<8;j++){
      const positions=order(i,j);
      const before=frames[j].word,after=before.split("");
      const ask=Array.from(key==="simultaneous"?start:before);
      let changed=0;
      positions.forEach((at,u)=>{
        const digit=answers[2*j+u];
        ask[at]="XY"[u];
        changed+=digit!==before[at]?1:0;
        after[at]=digit;
      });
      const word=after.join("");
      const pair=positions.map(k=>before[k]).join("");
      frames.push({...row(word),positions,changed,old:pair,reply:answers.slice(j*2,j*2+2),question:ask.join("")});
      used.add(word);
    }
    requireTest(frames[8].fine&&(key!=="constant"||frames[8].word==="0".repeat(16)));
    refined.add(frames[8].word);
    return frames;
  }
  function compare(a,b){
    let wins=0,ties=0,credit=0;
    const gaps=cycles.map(i=>{
      const delta=boards[a][i][8].fine.credit-boards[b][i][8].fine.credit;
      if(delta>0)wins++;else if(!delta)ties++;
      credit+=delta;return delta;
    });
    return {wins,ties,losses:n-wins-ties,credit,gaps};
  }
  function terminals(key){
    const frames=cycles.map(i=>boards[key==="initial"?arms[0]:key][i][key==="initial"?0:8]);
    const unique=new Set(frames.map(v=>v.word));
    const total=f=>frames.reduce((x,v)=>x+f(v),0);
    const summary=[total(v=>v.fine.credit),total(v=>v.fine.count),unique.size,total(v=>v.fine.valid?0:1)];
    requireTest(same(summary,book.totals[key]));
    return summary;
  }
  function nominees(key){
    const options=boards[key].map(x=>x[8]).filter(v=>v.fine.valid);
    options.sort((a,b)=>b.fine.count-a.fine.count||b.fine.credit-a.fine.credit||
      (a.word<b.word?-1:a.word>b.word?1:0));
    const ids=cycles.filter(i=>boards[key][i][8].word===options[0]?.word);
    requireTest(same(ids,book.nominees[key]));
    return ids;
  }
  requireTest(book.version===1&&book.initial.length===n&&new Set(book.initial).size===n&&
              /^[0-9a-f]{64}$/.test(book.result)&&Object.keys(book.actions).length===arms.length);
  const boards={};
  for(const k of arms){
    requireTest(book.actions[k].length===n);
    boards[k]=cycles.map(i=>paths(k,i));
  }
  requireTest(used.size===Object.keys(book.coarse).length&&refined.size===Object.keys(book.fine).length);
  requireTest(cycles.every(i=>boards.league[i][1].word===boards.simultaneous[i][1].word));
  const standings={};
  for(const key of [...arms,"initial"])standings[key]=terminals(key);
  const primary=compare("league","local"),limits=book.main.integer_limits;
  for(const k of ["wins","ties","losses","credit"])requireTest(primary[k]===book.main[k]);
  requireTest(limits.length===2&&limits.every(integer)&&limits[0]<=limits[1]);
  requireTest(book.main.success===(primary.credit>0&&limits[0]>0&&standings.league[0]>standings.initial[0]));
  return {boards,arms,labels,order,compare,success,standings,coarse,joint,n,cycles,
      nominated:{league:nominees("league"),local:nominees("local")},primary:book.main};
};
