/* Reconstruct selected H16 wheels from unchanged stock coordinates and exact hydrogen caps. */
"use strict";
window.nanoCarbon = function(data, scene, extraCaps=[]) {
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
  function reconstruct(cut,fill,level) {
    if (!Array.isArray(cut) || !Array.isArray(fill) ||
        !(cut.length===5 && fill.length===1 && level===24 ||
          cut.length===6 && fill.length===2 && [16,20,24].includes(level)))
      throw Error("Unexpected edit count");
    const restored=fill.flatMap(k=>data.fill[k]), removed=cut.flatMap(k=>data.cut[k]);
    const count=data.atoms+24-level;
    const gone = new Set(data.old);
    for (const id of restored) if (!gone.delete(id)) throw Error("Missing opening");
    for (const id of removed) {
      if (gone.has(id) || stock.z[id]!==6) throw Error("Repeated cut");
      gone.add(id);
    }
    if (gone.size!==data.old.length+level || (fill.length===1 && restored.length!==8)) throw Error("Different edit");
    return assemble(gone, removed, restored, count);
  }

  // Arbitrary equal-length exchanges retain the four-cut inventory.
  // Sites refer to the intact mask 963 wheel, before any renumbering.
  function lineage(absent, removed, restored) {
    const gone=new Set(absent);
    if (gone.size!==absent.length || gone.size!==data.old.length+24 ||
        absent.some(k=>stock.z[k]!==6) || removed.length!==restored.length ||
        removed.length>10 || removed.length===1 ||
        new Set(removed).size!==removed.length || new Set(restored).size!==restored.length ||
        removed.some(k=>!gone.has(k)) || restored.some(k=>gone.has(k)||stock.z[k]!==6))
      throw Error("Unexpected exchange");
    return assemble(gone, removed, restored, data.atoms);
  }
  // First move trades two exposed chains for one fill. Later exchanges
  // preserve that wheel's composition. All ids refer to the unedited H16.
  function split(absent, cuts, restored, loss) {
    if (!Array.isArray(absent) || !Array.isArray(cuts) || !Array.isArray(restored) ||
        ![0,1,2].includes(loss) || ![1,2].includes(cuts.length) ||
        [...cuts,restored].some(p=>!Array.isArray(p)||p.length<2||p.length>10))
      throw Error("Unexpected split paths");
    const gone=new Set(absent), removed=cuts.flat(), gap=cuts.length===2?loss:0;
    if (gone.size!==absent.length || gone.size!==data.old.length+24+loss ||
        removed.length-restored.length!==gap ||
        new Set(removed).size!==removed.length || new Set(restored).size!==restored.length ||
        [...absent,...restored].some(k=>!Number.isInteger(k)||stock.z[k]!==6) ||
        removed.some(k=>!Number.isInteger(k)||!gone.has(k)) || restored.some(k=>gone.has(k)))
      throw Error("Changed split composition");
    return assemble(gone, removed, restored, data.atoms-2-loss);
  }
  // The first split adds one missing carbon site to the 24 already cut.
  // It also removes two H. The second split removes another two H.
  function descendant(absent,cuts,restored,loss) {
    const start=loss===-1;
    if(!Array.isArray(absent)||!Array.isArray(cuts)||!Array.isArray(restored)||
       (start ? cuts.length!==0||restored.length!==0 :
         ![7,10,14].includes(loss)||![1,2].includes(cuts.length))||
       (!start&&[...cuts,restored].some(path=>!Array.isArray(path)||path.length<2||path.length>10)))
      throw Error("Unexpected support exchange");
    const gone=new Set(absent),removed=cuts.flat();
    if(gone.size!==absent.length||gone.size!==data.old.length+25+(start?0:loss)||
       removed.length-restored.length!==(cuts.length===2?loss:0)||
       new Set(removed).size!==removed.length||new Set(restored).size!==restored.length||
       [...absent,...restored].some(k=>!Number.isInteger(k)||stock.z[k]!==6)||
       removed.some(k=>!Number.isInteger(k)||!gone.has(k))||restored.some(k=>gone.has(k)))
      throw Error("Changed lighter wheel");
    return assemble(gone,removed,restored,data.atoms-(start?3:5+loss));
  }
  function assemble(gone, removed, restored, count) {
    const remap = new Int32Array(stock.z.length).fill(-1);
    const e = stock.bonds, open=[], edges=[];
    for (let a=0;a<e.length;a+=2) {
      const u=e[a], v=e[a+1];
      if (stock.z[u]===1 && gone.has(v)) gone.add(u);
      if (stock.z[v]===1 && gone.has(u)) gone.add(v);
    }
    const z=new Uint8Array(count), xyz=new Float64Array(3*count);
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
    if(n!==count) throw Error("Incomplete wheel");
    const groups=data.rim.map(ids=>ids.map(k=>remap[k]));
    if(groups.some(g=>g.length<1 || g.includes(-1))) throw Error("Missing loaded carbon");
    return {z,xyz,bonds:Uint16Array.from(edges),restored,removed,groups,
      highlight:new Set(restored.map(k=>remap[k])), focus:restored.length ? centre(restored) : null};
  }
  function save(key,kind,p,details) {
    const link=document.createElement("a");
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
        ...details,removed_h16:p.removed,restored_h16:p.restored,
        driver_sha256:data.driver_sha256,
        driver:table(driver),follower:table(p),attribution:acknowledgement,
        data_license:"https://creativecommons.org/licenses/by/4.0/",license:url,cad_notice:data.cad_notice,
        cad_origin:"https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3"
      };
      text=JSON.stringify(output)+"\n";
    }
    link.href=URL.createObjectURL(new Blob([text],{type:kind==="xyz"?"text/plain":"application/json"}));
    link.download=key+"."+kind;
    document.body.append(link);link.click();link.remove();
    setTimeout(()=>URL.revokeObjectURL(link.href),15000);
  }
  const stock={z:unpack(data.stock.z,Uint8Array), xyz:unpack(data.stock.xyz,Float64Array), bonds:unpack(data.stock.bonds,Uint16Array)};
  const caps=new Map([...data.caps,...extraCaps].map(([a,b,x])=>[a*65536+b,x]));
  const driver=original();
  return {position, centre, reconstruct, lineage, split, descendant, save, driver};
};
