/* Orthographic sphere impostors. A camera change never changes the stored assembly. */
(() => {
  "use strict";

  // Camera axes, in world coordinates. Positive depth is closer to the eye.
  function basis(tilt, turn, roll) {
    const [c, s] = [Math.cos(roll), Math.sin(roll)];
    const [a, b] = [Math.cos(tilt), Math.sin(tilt)];
    const [u, v] = [Math.cos(turn), Math.sin(turn)];
    return [
      c*u + s*b*v, -s*u + c*b*v, a*v,
      s*a, c*a, -b,
      s*b*u - c*v, c*b*u + s*v, a*u
    ];
  }

  const vertex = `#version 300 es
    precision highp float;
    layout(location=0) in vec4 atom;
    layout(location=1) in vec3 color;
    uniform vec2 pixelSize;
    uniform vec3 center;
    uniform mat3 camera;
    uniform vec4 angles;
    uniform int driverCount;
    uniform float shaft;
    out vec2 uv;
    flat out vec3 albedo;
    flat out float z;
    flat out float radius;
    void main(){
      vec3 point=atom.xyz;
      if (driverCount >= 0) {
        bool inputGear=gl_InstanceID<driverCount;
        vec2 spin=inputGear?angles.xy:angles.zw;
        vec2 axis=vec2(inputGear?0.:shaft,0.);
        point.xy=mat2(spin.x,spin.y,-spin.y,spin.x)*(point.xy-axis)+axis;
      }
      vec3 p=(point-center)*camera;
      uv=vec2((gl_VertexID & 1)*2-1,(gl_VertexID >> 1)*2-1);
      radius=atom.w;
      z=p.z;
      albedo=color;
      gl_Position=vec4((p.xy+radius*uv)*pixelSize,-z/150.,1.);
    }`;

  const fragment = `#version 300 es
    precision highp float;
    in vec2 uv;
    flat in vec3 albedo;
    flat in float z;
    flat in float radius;
    out vec4 shaded;
    void main(){
      float r2=dot(uv,uv);
      if (r2>1.) discard;
      vec3 n=vec3(uv,sqrt(max(0.,1.-r2)));
      gl_FragDepth=.5-(z+radius*n.z)/300.;
      vec3 lamp=normalize(vec3(-.55,.72,.64));
      float diffuse=max(0.,dot(lamp,n));
      vec3 h=normalize(lamp+vec3(0,0,1));
      float sky=.38+.08*n.y+.08*n.z;
      float sheen=.37*pow(max(0.,dot(h,n)),17.)+.07*pow(1.-n.z,3.);
      vec3 value=albedo*(sky+diffuse*vec3(.72,.65,.59))+sheen;
      shaded=vec4(value,1.);
    }`;

  // Ambient occlusion in a small screen-space neighbourhood. The depth map stores
  // the actual curved surface. The radius is in angstroms, including at high zoom.
  const passVertex = `#version 300 es
    out vec2 uv;
    void main(){
      uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
      gl_Position=vec4(uv*2.-1.,0.,1.);
    }`;

  const passFragment = `#version 300 es
    precision highp float;
    in vec2 uv;
    uniform sampler2D paint;
    uniform highp sampler2D distanceMap;
    uniform vec2 pixelSize;
    out vec4 result;
    void main(){
      vec4 ink=texture(paint,uv);
      if(ink.a<.5){ result=vec4(0);return; }
      float z=texture(distanceMap,uv).r;
      float occluded=0.;
      vec2 axis=vec2(0.,.39);
      mat2 spin=mat2(-.7374,.6755,-.6755,-.7374);
      for(int i=0;i<12;i++){
        float radius=.90+.74*float(i);
        float other=texture(distanceMap,uv+axis*radius*pixelSize*.5).r;
        float dz=300.*(z-other);
        occluded+=smoothstep(.09,.84,dz)*(1.-smoothstep(3.,11.,dz));
        axis=spin*axis;
      }
      float light=1.-.043*occluded;
      result=vec4(ink.rgb*light,1.);
    }`;

  function gpuRenderer(canvas, gl) {
    function program(a, b) {
      const p = gl.createProgram();
      for (const [type, src] of [[gl.VERTEX_SHADER, a], [gl.FRAGMENT_SHADER, b]]) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, src);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
          throw new Error(gl.getShaderInfoLog(shader));
        }
        gl.attachShader(p, shader);
        gl.deleteShader(shader);
      }
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      return p;
    }

    const spheres = program(vertex, fragment);
    const light = program(passVertex, passFragment);
    const buffer = gl.createBuffer();
    const frame = gl.createFramebuffer();
    const color = gl.createTexture();
    const depth = gl.createTexture();
    const vao = gl.createVertexArray();
    let last, w = 0, h = 0;
    const field = (p, name) => gl.getUniformLocation(p, name);
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    for (const i of [0, 1]) {
      gl.vertexAttribPointer(i, i ? 3 : 4, gl.FLOAT, false, 28, i * 16);
      gl.enableVertexAttribArray(i);
      gl.vertexAttribDivisor(i, 1);
    }
    gl.bindVertexArray(null);
    gl.useProgram(light);
    gl.uniform1i(field(light, "paint"), 0);
    gl.uniform1i(field(light, "distanceMap"), 1);

    function resize(tex, unit, slot, internal, format, kind) {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, kind, null);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, slot, gl.TEXTURE_2D, tex, 0);
    }

    return (atoms, axes, center, scale, count, angles) => {
      if (gl.isContextLost()) return;
      gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
      if (canvas.width !== w || canvas.height !== h) {
        w = canvas.width;
        h = canvas.height;
        resize(color, 0, gl.COLOR_ATTACHMENT0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
        resize(depth, 1, gl.DEPTH_ATTACHMENT, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT);
        if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
          throw new Error("No depth texture");
        }
        gl.viewport(0, 0, w, h);
      }
      const dx = 2 * scale / w, dy = 2 * scale / h;
      gl.useProgram(spheres);
      gl.bindVertexArray(vao);
      if (last !== atoms) {
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferData(gl.ARRAY_BUFFER, atoms, gl.STATIC_DRAW);
        last = atoms;
      }
      gl.enable(gl.DEPTH_TEST);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.uniform2f(field(spheres, "pixelSize"), dx, dy);
      gl.uniform3fv(field(spheres, "center"), center);
      gl.uniform1i(field(spheres, "driverCount"), angles ? count : -1);
      gl.uniform1f(field(spheres, "shaft"), data.pose.span_A);
      if (angles) gl.uniform4fv(field(spheres, "angles"), angles);
      gl.uniformMatrix3fv(field(spheres, "camera"), false, axes);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, atoms.length / 7);
      gl.bindVertexArray(null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.disable(gl.DEPTH_TEST);
      gl.useProgram(light);
      gl.uniform2f(field(light, "pixelSize"), dx, dy);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };
  }

  function spriteRenderer(canvas) {
    const ctx = canvas.getContext("2d");
    const sprites = new Map();

    function sphere(r, g, b) {
      const key = [r,g,b].join(",");
      if (sprites.has(key)) return sprites.get(key);
      const disc = document.createElement("canvas");
      disc.width = disc.height = 48;
      const paint = disc.getContext("2d");
      const tint = (k, base) => "rgb(" + [r,g,b].map(v => Math.min(255, Math.round(k*v*255+base))).join(",") + ")";
      const light = paint.createRadialGradient(16,15,1,24,24,24);
      light.addColorStop(0, tint(1.16,64));
      light.addColorStop(.3, tint(1.05,8));
      light.addColorStop(.8, tint(.58,1));
      light.addColorStop(1, tint(.35,0));
      paint.fillStyle = light;
      paint.beginPath();
      paint.arc(24,24,24,0,Math.PI*2);
      paint.fill();
      sprites.set(key, disc);
      return disc;
    }

    return (atoms, a, center, scale, count, angles) => {
      const batch = [];
      const w = canvas.width, h = canvas.height;
      ctx.clearRect(0, 0, w, h);
      for (let i = 0; i < atoms.length; i += 7) {
        let x = atoms[i], y = atoms[i+1];
        if (angles) {
          const driver = i < count*7;
          const axis = driver ? 0 : data.pose.span_A;
          const c = angles[driver ? 0 : 2], s = angles[driver ? 1 : 3];
          const dx = x - axis;
          x = dx*c - y*s + axis;
          y = dx*s + y*c;
        }
        x -= center[0];
        y -= center[1];
        const z = atoms[i+2]-center[2];
        const r = scale*atoms[i+3];
        const sx = w/2 + scale*(a[0]*x+a[1]*y+a[2]*z);
        const sy = h/2 - scale*(a[3]*x+a[4]*y+a[5]*z);
        if (sx+r<0 || sy+r<0 || sx-r>w || sy-r>h) continue;
        batch.push([a[6]*x+a[7]*y+a[8]*z, i, sx-r, sy-r, 2*r]);
      }
      batch.sort((x, y) => x[0]-y[0]);
      for (const [, i, x, y, d] of batch) {
        ctx.drawImage(sphere(atoms[i+4], atoms[i+5], atoms[i+6]), x, y, d, d);
      }
    };
  }

  function decode(text, Kind) {
    const bytes = Uint8Array.from(atob(text), ch => ch.charCodeAt(0));
    const width = Kind.BYTES_PER_ELEMENT;
    if (width > 1 && new Uint8Array(new Uint16Array([1]).buffer)[0] !== 1) {
      for (let i=0; i<bytes.length; i+=width) bytes.subarray(i, i+width).reverse();
    }
    return new Kind(bytes.buffer);
  }

  // No network or parsing of external files. Keep source geometry as binary64
  // independently of the streamlined float32 buffer for the screen.
  const data = window.nanoGallery;
  // The repair drawings reuse the original atom table. Only new sites were packed again.
  const extra = window.nanoRepairs;
  const designs = {...data.designs, ...extra.designs};
  function concatenate(field, Type, width) {
    const common = decode(data[field], Type);
    const added = decode(extra[field], Type);
    if (common.length !== width * extra.base) throw Error("Wrong gallery reference");
    const combined = new Type(common.length+added.length);
    combined.set(common);
    combined.set(added,common.length);
    return combined;
  }
  const z = concatenate("z", Uint8Array, 1);
  const xyz = concatenate("xyz", Float64Array, 3);
  if (xyz.length !== 3*z.length) throw Error("Incomplete coordinate table");
  const ids = part => decode(part.indices, Uint16Array);
  const edges = part => decode(part.bonds, Uint16Array);
  const positions = {
    pair: {center:[50,2,-3], tilt:.57, turn:-.16, roll:.36, w:173, h:121},
    face: {center:[81.5,0,-5.75], tilt:0, turn:0, roll:0, w:114, h:114},
    slice: {center:[81.5,0,-5.75], tilt:0, turn:0, roll:0, w:114, h:114},
    teeth: {center:[31,0,-3], tilt:.16, turn:.10, roll:0, w:50, h:36}
  };

  const palettes = {
    driver: [[.12,.27,.83], [.45,.67,1]],
    follower: [[.97,.28,.085], [1,.64,.31]],
    element: [[.16,.21,.26], [.90,.93,.96]]
  };

  function points(part, driver, view, byElement) {
    const colors = palettes[byElement ? "element" : (driver ? "driver" : "follower")];
    const result = [];
    for (const i of ids(part)) {
      const h = z[i] === 1;
      if (view === "slice" && Math.abs(xyz[i*3+2]-data.pose.axial_A) > 3.5) continue;
      result.push(xyz[i*3], xyz[i*3+1], xyz[i*3+2], h ? .73 : .99, ...colors[Number(h)]);
    }
    return result;
  }

  class Viewer {
    constructor(node, onScale) {
      this.node = node;
      this.onScale = onScale;
      this.view = "pair";
      this.canvas = document.createElement("canvas");
      this.canvas.setAttribute("aria-hidden", "true");
      this.node.append(this.canvas);
      this.frame = 0;
      this.zoom = 1;
      this.gl = this.canvas.getContext("webgl2", {
        antialias:false, alpha:true, powerPreference:"low-power", preserveDrawingBuffer:false
      });
      try {
        if (!this.gl) throw new Error("WebGL unavailable");
        this.render = gpuRenderer(this.canvas, this.gl);
      } catch {
        this.simple();
      }
      this.canvas.addEventListener("webglcontextlost", event => {
        event.preventDefault();
        this.simple();
        this.redraw();
      }, {once:true});
      this.bind();
      this.layout = new ResizeObserver(() => this.redraw());
      this.layout.observe(node);
      this.reset();
    }

    simple() {
      const next = this.canvas.cloneNode(false);
      this.canvas.replaceWith(next);
      this.canvas = next;
      this.gl = null;
      this.render = spriteRenderer(this.canvas);
    }

    bind() {
      const host = this.node;
      let previous;
      host.addEventListener("pointerdown", e => {
        if (e.button || previous) return;
        previous = e;
        host.setPointerCapture(e.pointerId);
      });
      host.addEventListener("pointermove", e => {
        if (!previous || previous.pointerId !== e.pointerId) return;
        this.turn += (e.clientX-previous.clientX)*.009;
        this.tilt += (e.clientY-previous.clientY)*.009;
        previous = e;
        this.redraw(true);
      });
      host.addEventListener("lostpointercapture", e => {
        if (previous && e.pointerId === previous.pointerId) {
          previous = null;
          this.redraw();
        }
      });
      host.addEventListener("keydown", e => {
        const step = e.shiftKey ? .45 : .12;
        if (e.ctrlKey || e.metaKey || e.altKey) return;
        switch (e.key) {
          case "ArrowUp": this.tilt -= step; break;
          case "ArrowDown": this.tilt += step; break;
          case "ArrowLeft": this.turn -= step; break;
          case "ArrowRight": this.turn += step; break;
          case "+": case "=": this.magnify(1); break;
          case "-": this.magnify(-1); break;
          case "Home": case "0": this.reset(); break;
          default: return;
        }
        e.preventDefault();
        this.redraw();
      });
    }

    select(key, mode=this.view, element=this.byElement) {
      if (mode !== this.view) {
        this.view = mode;
        this.reset();
      }
      this.byElement = !!element;
      this.key = key;
      const part = designs[key].follower;
      const left = mode === "pair" || mode === "teeth" ? points(data.driver, true, mode, element) : [];
      this.driverCount = left.length/7;
      this.atoms = new Float32Array(left.concat(points(part, false, mode, element)));
      this.redraw();
    }

    // Angles are independent rotations from the common XYZ pose. Resetting
    // the camera leaves the time untouched. A null sample restores that pose.
    pose(sample, moving=false) {
      this.angles = sample ? [
        Math.cos(sample[1]), Math.sin(sample[1]), Math.cos(sample[2]), Math.sin(sample[2])
      ] : null;
      this.redraw(moving);
    }

    reset() {
      const p = positions[this.view];
      this.turn = p.turn;
      this.tilt = p.tilt;
      this.zoom = 1;
      this.redraw();
    }

    magnify(sign) {
      this.zoom = Math.max(.6, Math.min(4, this.zoom * (sign>0 ? 1.25 : .8)));
      this.redraw();
    }

    redraw(moving=false) {
      this.moving = moving;
      if (!this.frame) this.frame = requestAnimationFrame(() => {
        this.frame = 0;
        const w = this.node.clientWidth, h = this.node.clientHeight;
        if (!w || !h || !this.atoms) return;
        const density = this.moving ? 1 : Math.min(2.5, Math.max(1.65, window.devicePixelRatio || 1));
        const r = Math.min(density, 2560/Math.max(w,h), Math.sqrt(2900000/(w*h)));
        const width = Math.round(w*r), height = Math.round(h*r);
        if (this.canvas.width !== width) this.canvas.width = width;
        if (this.canvas.height !== height) this.canvas.height = height;
        const a = basis(this.tilt, this.turn, positions[this.view].roll);
        const p = positions[this.view];
        const ratio = Math.min(width/p.w, height/p.h) * this.zoom;
        try {
          this.render(this.atoms, a, p.center, ratio, this.driverCount, this.angles);
        } catch (error) {
          if (!this.gl) throw error;
          this.simple();
          this.redraw();
          return;
        }
        this.onScale(ratio * w/width, this.zoom, this.atoms.length / 7);
      });
    }
  }

  window.nanoView = {Viewer, ids, edges, z, xyz, designs};
})();
