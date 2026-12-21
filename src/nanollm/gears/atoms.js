// Orthographic, per-pixel sphere renderer shared by the local players.
// Both views provide the canvas pair, view angles, rotors, mount and label helpers.
let pixels,depth,bg,buffer,scale,atomIds;
function resize(){
  const factor=Math.min(2,Math.max(1.5,window.devicePixelRatio||1));
  scene.width=Math.max(1,Math.round(scene.clientWidth*factor));
  scene.height=Math.max(1,Math.round(scene.clientHeight*factor));
  plot.width=Math.max(1,Math.round(plot.clientWidth*factor));
  plot.height=Math.max(1,Math.round(plot.clientHeight*factor));
  const w=scene.width,h=scene.height;
  depth=new Float32Array(w*h);
  atomIds=new Uint32Array(w*h);
  buffer=ctx.createImageData(w,h);pixels=buffer.data;bg=new Uint8ClampedArray(pixels.length);
  for(let y=0,u=0;y<h;y++)for(let x=0;x<w;x++,u+=4){
    const light=Math.max(0,1-((x/w-.44)**2+(y/h-.43)**2)*2.35);
    bg[u]=11+12*light;bg[u+1]=22+19*light;bg[u+2]=30+19*light;bg[u+3]=255;
  }
  paint();
}
function pick(x,y){
  const box=scene.getBoundingClientRect();
  const i=Math.floor((x-box.left)*scene.width/box.width);
  const j=Math.floor((y-box.top)*scene.height/box.height);
  if(i<0||j<0||i>=scene.width||j>=scene.height)return 0;
  return atomIds[i+j*scene.width];
}
function draw(frame,options={}){
  const w=scene.width,h=scene.height;
  const c=Math.cos(angle),s=Math.sin(angle),ct=Math.cos(tilt),st=Math.sin(tilt);
  const ra=rotors[0].radius,rb=rotors[1].radius;
  const rig=options.rig;
  const width=rig?rig.width:ra+rb+run.span;
  const focus=options.focus;
  const center=rig?rig.x:focus?focus.center[0]:focal?run.span*ra/(ra+rb):(run.span+rb-ra)*.5;
  const cy=focus?focus.center[1]:0,cz=rig?rig.z:focus?focus.center[2]:run.axial*.5;
  scale=rig?Math.min(w/rig.width,h/rig.height)*zoom:focus?Math.min(w,h)/18*zoom:Math.min(w/(width*1.08),h/(2.67*Math.max(ra,rb)))*(focal?2.9:1)*zoom;
  const nm=scale*10/(w/scene.clientWidth);
  const amount=nm>440?.1:nm>150?.25:nm>85?.5:nm<29?2:1;
  text("length",amount+" nm");
  $("scale").style.width=(amount*nm)+"px";
  pixels.set(bg);depth.fill(-1e5);atomIds.fill(0);
  const marked=[];
  for(let r=0;r<rotors.length;r++){
    const rotor=rotors[r], a=rotor.xyz;
    const turn=frame[1+r]+angle,cs=Math.cos(turn),sn=Math.sin(turn);
    const dx=(rig?rig.centers[r][0]:r*run.span)-center;
    const tx=dx*c+cy*s,ty=dx*s-cy*c;
    const tz=(rig?rig.centers[r][2]:r*run.axial)-cz;
    const offset=rig?rig.offsets[r]:r?rotors[0].count+1:1;
    for(let i=0;i<a.length;i+=5){
      const id=offset+i/5,atom=a[i+3],hydrogen=atom!==6;
      const cap=atom===-1 && options.caps;
      const active=focus&&focus.ids[r]===id;
      const x=cs*a[i]-sn*a[i+1]+tx;
      const y=sn*a[i]+cs*a[i+1]+ty;
      const z=a[i+2]+tz;
      const px=w*.5+scale*x,py=h*.5-scale*(y*ct+z*st),pz=scale*(z*ct-y*st);
      // Keep a cross-section through the selected contact. Clip foreground sites
      // so both partners remain visible while rotating the cutaway.
      if(focus&&!active&&(pz/scale>.35||x*x+y*y+z*z>100))continue;
      const radius=scale*(hydrogen?(cap?.73:.61):.884);
      if(px+radius<0||px-radius>w||py+radius<0||py-radius>h)continue;
      const rad2=radius*radius,inv=1/radius;
      const l=Math.max(0,Math.ceil(px-radius)),u=Math.min(w-1,Math.floor(px+radius));
      const top=Math.max(0,Math.ceil(py-radius)),bottom=Math.min(h-1,Math.floor(py+radius));
      if(active||options.selected===id)marked.push([px,py,radius]);
      const ao=(cap||active?1:a[i+4]*clamp(.935+.007*pz/scale,.64,1.12))*(focus&&!active?.68:1);
      const red=(cap?252:r===2?(hydrogen?235:174):hydrogen?(r?197:255):r?79:248)*ao;
      const green=(cap?89:r===2?(hydrogen?222:149):hydrogen?(r?244:227):r?198:152)*ao;
      const blue=(cap?180:r===2?255:hydrogen?(r?247:187):r?188:66)*ao;
      for(let yy=top;yy<=bottom;yy++){
        const dy=yy-py,rr=rad2-dy*dy;
        let j=yy*w+l;
        for(let xx=l;xx<=u;xx++,j++){
          const dx=xx-px,d2=rr-dx*dx;
          if(d2<=0)continue;
          const dz=Math.sqrt(d2),zp=pz+dz;
          if(zp<=depth[j])continue;
          depth[j]=zp;
          atomIds[j]=id;
          const diff=Math.max(0,(-.49*dx-.63*dy+.60*dz)*inv);
          const shine=Math.max(0,(-.27*dx-.35*dy+.897*dz)*inv);
          const spec2=shine*shine,spec4=spec2*spec2,spec8=spec4*spec4;
          const gleam=spec8*spec8*spec8*69+Math.max(0,.7-dz*inv)*16;
          const power=.39+.72*diff;
          const k=j*4;
          pixels[k]=red*power+gleam;
          pixels[k+1]=green*power+gleam;
          pixels[k+2]=blue*power+gleam+5;
        }
      }
    }
  }
  ctx.putImageData(buffer,0,0);
  for(const [x,y,r] of marked){
    ctx.beginPath();ctx.arc(x,y,r+4,0,Math.PI*2);
    ctx.lineWidth=5;ctx.strokeStyle="#122c3e";ctx.stroke();
    ctx.lineWidth=2.4;ctx.strokeStyle="#f8fa91";ctx.stroke();
  }
}
