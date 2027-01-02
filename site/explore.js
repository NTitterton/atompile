(() => {
  "use strict";

  const get=id=>document.getElementById(id);
  const input=get("search");
  const pick=get("choose");
  const reset=get("resetSearch");
  const topics=[...get("topics").querySelectorAll("button")];
  const groups=[...document.querySelectorAll("section[data-topic]")];
  const results=get("results");
  const normal=value=>value.toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f]/g,"")
    .replace(/[^a-z0-9]+/g," ").trim();
  const terms=new Map();
  for(const block of groups){
    const title=block.querySelector("h2").textContent;
    for(const item of block.querySelectorAll("li")){
      const text=[title,item.textContent,item.dataset.terms].join(" ");
      terms.set(item,normal(text));
    }
  }

  function filter(save=true){
    const words=normal(input.value).split(/ +/);
    let found=0, possible=0;
    const counts={};
    for(const block of groups){
      const id=block.dataset.topic;
      let n=0;
      for(const item of block.querySelectorAll("li")){
        item.hidden=!words.every(word=>terms.get(item).includes(word));
        if(!item.hidden)n++;
      }
      possible+=n;
      counts[id]=n;
      block.hidden=!n||(pick.value!=="all"&&pick.value!==id);
      if(!block.hidden)found+=n;
    }
    counts.all=possible;
    for(const button of topics){
      button.setAttribute("aria-pressed",String(button.dataset.id===pick.value));
      button.querySelector("span").textContent=counts[button.dataset.id];
    }
    results.querySelector(".no-results").hidden=found!==0;
    get("count").textContent=found===1?"1 page":found+" pages";
    reset.disabled=!input.value&&pick.value==="all";
    if(save){
      const state=new URLSearchParams();
      if(pick.value!=="all")state.set("topic",pick.value);
      if(input.value)state.set("q",input.value);
      const hash="#"+state;
      if(hash!==location.hash){
        // File URLs allow fragment changes. Filtering works without history access too.
        try {history.replaceState(null,"",hash);}
        catch { /* Some embedded viewers disable history. */ }
      }
    }
  }

  function recover(){
    if(location.hash==="#search"||location.hash==="#results")return;
    const query=new URLSearchParams(location.hash.slice(1));
    const id=query.get("topic");
    pick.value=topics.some(button=>button.dataset.id===id)?id:"all";
    input.value=(query.get("q")||"").slice(0,input.maxLength);
    filter(false);
  }

  function startOfList(){
    const top=document.querySelector(".lookup");
    if(top.getBoundingClientRect().top<=1){
      const y=results.getBoundingClientRect().top-top.offsetHeight-14;
      if(y<0)window.scrollBy(0,y);
    }
  }

  for(const btn of topics){
    btn.addEventListener("click",()=>{
      pick.value=btn.dataset.id;
      filter();
      startOfList();
    });
  }
  input.addEventListener("input",()=>{filter(); startOfList();});
  pick.addEventListener("change",()=>{filter(); startOfList();});
  reset.addEventListener("click",()=>{
    input.value="";
    pick.value="all";
    filter();
    input.focus({preventScroll:true});
    startOfList();
  });
  document.querySelector(".to-top").addEventListener("click",event=>{
    event.preventDefault();
    window.scrollTo(0,0);
    input.focus({preventScroll:true});
  });
  input.addEventListener("keydown",event=>{
    if(event.key==="Enter"){
      const hit=results.querySelector("section:not([hidden]) li:not([hidden]) a");
      if(hit){event.preventDefault(); hit.focus();}
    }
  });
  window.addEventListener("hashchange",recover);
  window.addEventListener("pageshow",recover);
  document.querySelector(".lookup").hidden=false;
  get("topics").hidden=false;
  reset.hidden=false;
  recover();

  // Project only carbon centers and carbon-carbon bonds from the public reference pose.
  const data=window.nanoGallery;
  if(!data)return;
  function read(text,type){
    const bytes=Uint8Array.from(atob(text),x=>x.charCodeAt(0));
    if(type===1)return bytes;
    const view=new DataView(bytes.buffer);
    return Array.from({length:bytes.length/type},(_,i)=>
      type===2?view.getUint16(2*i,true):view.getFloat64(8*i,true));
  }
  const xyz=read(data.xyz,8),z=read(data.z,1);
  for(const link of document.querySelectorAll(".portrait")){
    const part=data.designs[link.dataset.part].follower;
    const indices=read(part.indices,2);
    const bonds=read(part.bonds,2);
    const atoms=indices.filter(i=>z[i]===6);
    if(atoms.length!==part.carbon)throw Error("Missing carbon atoms");
    link.querySelector("small").textContent=atoms.length.toLocaleString("en-US")+" carbons";
    const canvas=link.querySelector("canvas"),ctx=canvas.getContext("2d");
    if(!ctx)continue;
    const center=canvas.width/2;
    const span=data.pose.span_A;
    const x=i=>xyz[3*i]-span, y=i=>xyz[3*i+1];
    const scale=center/58;
    ctx.setTransform(scale,0,0,-scale,center,center);
    ctx.strokeStyle=ctx.fillStyle=getComputedStyle(link).getPropertyValue("--tint").trim();
    ctx.lineCap="round";
    ctx.lineWidth=.88;
    ctx.globalAlpha=.66;
    ctx.beginPath();
    for(let k=0;k<bonds.length;k+=2){
      const a=indices[bonds[k]],b=indices[bonds[k+1]];
      if(z[a]===6&&z[b]===6){
        ctx.moveTo(x(a),y(a));
        ctx.lineTo(x(b),y(b));
      }
    }
    ctx.stroke();
    ctx.globalAlpha=.92;
    for(const i of atoms){
      ctx.beginPath();
      ctx.arc(x(i),y(i),.67,0,2*Math.PI);
      ctx.fill();
    }
  }
})();
