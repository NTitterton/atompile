/* Two Cuts. Rebuild in stock order so a browser export can reproduce tooth_recipe.py.
   Screen coordinates use float32. Exports retain the source doubles. */
"use strict";
window.carveWheel = function(data) {
  const assert=(ok)=>{ if(!ok) throw Error("Incomplete Two Cuts geometry"); };
  const little=new Uint8Array(new Uint16Array([1]).buffer)[0]===1;
  function decode(text,Type) {
    const bytes=Uint8Array.from(atob(text),c=>c.charCodeAt(0));
    const n=Type.BYTES_PER_ELEMENT;
    if(n>1 && !little) for(let i=0;i<bytes.length;i+=n)bytes.subarray(i,i+n).reverse();
    return new Type(bytes.buffer);
  }
  function stock(row,n,count) {
    const z=decode(row.z,Uint8Array),xyz=decode(row.xyz,Float64Array),bonds=decode(row.bonds,Uint16Array);
    assert(z.length===n&&xyz.length===n*3&&bonds.length===count*2&&xyz.every(Number.isFinite));
    return {z,xyz,bonds,ids:Int32Array.from(z,(_,i)=>i)};
  }
  assert(data.version===1&&data.ring.length===16&&data.core.length===1744&&data.positions.length===16);
  const driver=stock(data.driver,4518,6567), body=stock(data.stock,11882,18241);
  const caps=new Map(data.caps.map(([a,b,x,y,z])=>[a*65536+b,[x,y,z]]));
  assert(caps.size===data.caps.length);
  const mass=z=>z.reduce((s,n)=>s+(n===6?12011:1008),0),driverMass=mass(driver.z);
  const marked=new Int8Array(body.z.length).fill(-1);
  data.tips.forEach((pairs,i)=>pairs.forEach((p,d)=>p.forEach(v=>{
    assert(marked[v]===-1&&body.z[v]===6);
    marked[v]=4*i+d;
  })));
  // Every directed bond is cut at most once. For pass two, use original
  // carbon ids for the lookup and the surviving indices for the output.
  function stage(src,del,step) {
    const [count,nCaps]=data.stages[step],e=src.bonds;
    const seen=new Uint8Array(body.z.length);
    for(const v of del){
      assert(body.z[v]===6&&!seen[v]);
      seen[v]=1;
    }
    const gone=new Uint8Array(src.z.length);
    let k=0;
    for(let i=0;i<src.ids.length;i++)if(seen[src.ids[i]]) {gone[i]=1;k++;}
    assert(k===del.length);
    for(let i=0;i<e.length;i+=2) {
      const u=e[i],v=e[i+1];
      if(src.z[u]===1 && gone[v])gone[u]=1;
      if(src.z[v]===1 && gone[u])gone[v]=1;
    }
    const map=new Int32Array(src.z.length).fill(-1);
    const ids=new Int32Array(count).fill(-1),z=new Uint8Array(count),xyz=new Float64Array(3*count);
    let n=0;
    for(let i=0;i<src.z.length;i++)if(!gone[i]) {
      ids[n]=src.ids[i];z[n]=src.z[i];
      xyz[3*n]=src.xyz[3*i];xyz[3*n+1]=src.xyz[3*i+1];xyz[3*n+2]=src.xyz[3*i+2];
      map[i]=n++;
    }
    assert(n+nCaps===count);
    const frontier=[],bonds=new Uint16Array(e.length+2*nCaps);
    let m=0;
    for(let i=0;i<e.length;i+=2){
      const u=e[i],v=e[i+1];
      if(gone[u]!==gone[v])frontier.push(gone[u]?v*65536+u:u*65536+v);
      else if(!gone[u]){
        bonds[m++]=map[u];bonds[m++]=map[v];
      }
    }
    assert(frontier.length===nCaps);
    frontier.sort((a,b)=>a-b);
    for(const key of frontier){
      const a=key>>>16,b=key&65535,point=caps.get(src.ids[a]*65536+src.ids[b]);
      assert(point&&src.z[a]===6&&src.z[b]===6);
      xyz.set(point,3*n);z[n]=1;
      bonds[m++]=map[a];bonds[m++]=n++;
    }
    return {z,xyz,bonds:bonds.slice(0,m),ids};
  }
  function assemble(word){
    assert(typeof word==="string"&&word.length===16&&/^[0123]+$/.test(word));
    const gone=Array.from(word,(d,i)=>data.ring[i][d]).flat();
    const part=stage(stage(body,gone,0),data.core,1);
    assert(part.z.length===9362&&part.bonds.length===27578&&mass(part.z)+driverMass===data.pair_mDa);
    const pairs=Array.from({length:16},()=>[]);
    for(const [k,v] of part.ids.entries()){
      if(v<0||marked[v]<0)continue;
      const d=marked[v],i=d>>2;
      assert(Number(word[i])===(d&3));
      pairs[i].push(k);
    }
    assert(pairs.every(p=>p.length===2));
    return {...part,pairs,word};
  }
  function pose(part,j) {
    const follower=part!==driver,[c,s]=data.positions[j].rotation[Number(follower)];
    const q=part.xyz,xyz=new Float64Array(q.length);
    for(let i=0;i<q.length;i+=3){
      xyz[i]=q[i]*c-q[i+1]*s+(follower?81.5:0);
      xyz[i+1]=q[i]*s+q[i+1]*c;
      xyz[i+2]=q[i+2]-(follower?5.75:0);
    }
    return xyz;
  }
  function table(r){
    const positions_angstrom=[],bond_index=[];
    for(let i=0;i<r.xyz.length;i+=3)positions_angstrom.push([r.xyz[i],r.xyz[i+1],r.xyz[i+2]]);
    for(let i=0;i<r.bonds.length;i+=2)bond_index.push([r.bonds[i],r.bonds[i+1]]);
    return {atomic_numbers:Array.from(r.z),positions_angstrom,bond_index};
  }
  const credit="Edited from Tom Moore, Diamond Machine Parts (MIT). Edits by Nick Titterton under CC BY 4.0.";
  const license="https://creativecommons.org/licenses/by/4.0/";
  const origin="https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3";
  function geometry(part,j,item,answer,kind) {
    assert(item.drawing.replace("X",answer[0]).replace("Y",answer[1])===part.word);
    const name=item.id+"-"+answer+"-opening-"+j;
    if(kind==="xyz"){
      const lines=[driver.z.length+part.z.length,name+" | "+part.word+" | angstrom | nominal mesh before seating | driver first 4518 | "+credit+" "+license+" "+origin+" "+data.cad_notice.replace(/\s+/g," ").trim()];
      for(const r of [driver,part]){
        const xyz=pose(r,j);
        r.z.forEach((z,i)=>lines.push([z===6?"C":"H",xyz[3*i],xyz[3*i+1],xyz[3*i+2]].join(" ")));
      }
      return lines.join("\n")+"\n";
    }
    assert(kind==="json");
    return JSON.stringify({name,id:item.id,drawing:item.drawing,answer,completed:part.word,pair_mDa:data.pair_mDa,
      source_sha256:data.source,recipe_sha256:data.recipe,stock_sha256:data.stock.sha256,driver_sha256:data.driver.sha256,
      coordinates:"Local coordinates in angstrom. Zero-based bonds per part. Each rotation is [cos, sin] about z, applied before translation. Nominal mesh before seating.",
      nominal:{...data.positions[j],translation_A:[[0,0,0],[81.5,0,-5.75]]},
      driver:table(driver),follower:table(part),tips_intact_h16:Array.from(part.word,(d,i)=>data.tips[i][d]),
      attribution:credit,data_license:license,cad_origin:origin,cad_notice:data.cad_notice})+"\n";
  }
  return {driver,body,assemble,pose,geometry};
};
