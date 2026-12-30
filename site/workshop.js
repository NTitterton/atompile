// No external dependencies or server. Package the verified coordinates, not a screen export.
(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const gallery = window.nanoGallery;
  const view = window.nanoView;
  const drawing = $("drawing");
  const subject = $("subject");
  const records = gallery.designs;
  const format = new Intl.NumberFormat("en-US");
  const number = (value, digits=3) => value.toLocaleString("en-US", {
    minimumFractionDigits:digits, maximumFractionDigits:digits
  });
  const source = "https://github.com/NTitterton/atompile";
  const labels = {
    "free-92":"Free 92", "ring-94":"Ring 94", "reference":"Solid interior",
    "spring-ring":"Spring ring", "spiral.000":"Spiral", "fork.000":"Fork", "vault.000":"Vault"
  };
  for (const shape of ["free", "ring"]) {
    for (const cap of [90,92,94,96,98]) {
      labels[shape+"-"+cap] = (shape === "free" ? "Free " : "Ring ") + cap;
    }
  }
  for (const mode of ["indexed","uniform"]) {
    for (const [base, name] of [["free-92","Free 92"],["ring-94","Ring 94"],["search-296","Search 296"]]) {
      labels[base+"-"+mode] = name+" · "+mode;
    }
  }
  const groups = [
    ["Interior search", ["free-92","ring-94","free-90","ring-90","ring-92","free-94","free-96","ring-96","free-98","ring-98"]],
    ["Controls", ["reference","spring-ring"]],
    ["Tooth patterns", ["free-92-indexed","free-92-uniform","ring-94-indexed","ring-94-uniform","search-296-indexed","search-296-uniform"]],
    ["New geometries", ["spiral.000","vault.000","fork.000"]]
  ];
  const keys = groups.flatMap(([, k]) => k);
  const service = groups[0][1];
  const encoder = new TextEncoder();
  const crcTable = Uint32Array.from({length:256}, (_, seed) => {
    let crc = seed;
    for (let i=0; i<8; i++) crc = (crc>>>1) ^ (crc&1 ? 0xedb88320 : 0);
    return crc;
  });

  // ZIP "store" format with fixed timestamps and ASCII file names.
  function bundle(entries) {
    const parts = [], directory = [];
    let offset = 0, size = 0;
    const le = n => [n & 255, (n>>>8)&255];
    const word = n => [...le(n),...le(n>>>16)];
    for (const [path, contents] of entries) {
      const name = encoder.encode(path);
      const data = encoder.encode(contents);
      let crc = -1;
      for (const byte of data) crc = (crc>>>8) ^ crcTable[(crc^byte)&255];
      const header = [
        ...le(20),...le(0),...le(0),...le(0),...le(33),
        ...word(~crc),...word(data.length),...word(data.length),...le(name.length),...le(0)
      ];
      const local = Uint8Array.from([...word(0x04034b50), ...header, ...name]);
      const index = Uint8Array.from([
        ...word(0x02014b50),...le(20),...header,...le(0),...le(0),
        ...le(0),...word(0),...word(offset),...name
      ]);
      parts.push(local, data);
      directory.push(index);
      offset += local.length + data.length;
      size += index.length;
    }
    const count = entries.length;
    return new Blob([...parts, ...directory, Uint8Array.from([
      ...word(0x06054b50),...word(0),...le(count),...le(count),...word(size),...word(offset),...le(0)
    ])], {type:"application/zip"});
  }

  function exportGeometry(key) {
    const {follower, ...record} = records[key];
    const count = gallery.driver.atoms + follower.atoms;
    const atoms = [count, key+" | S8 + H16 | angstroms | reference pose | see NOTICE.txt"];
    const bonds = ["i\tj"];
    let offset = 0;
    for (const part of [gallery.driver,follower]) {
      for (const i of view.ids(part)) {
        const n = i*3;
        atoms.push([view.z[i]===6 ? "C":"H", view.xyz[n], view.xyz[n+1], view.xyz[n+2]].join(" "));
      }
      const edges = view.edges(part);
      for (let j=0; j<edges.length; j+=2) {
        bonds.push((edges[j]+offset)+"\t"+(edges[j+1]+offset));
      }
      offset += part.atoms;
    }
    const details = {
      id:key, driver_atoms:gallery.driver.atoms, follower_atoms:follower.atoms,
      coordinate_units:"angstrom", pose:gallery.pose, ...record,
      study_url:source+"/blob/main/docs/"+record.study+".md",
      sources:gallery.sources, original_cad:gallery.cad
    };
    const notice = [
      "S8 driver first, then H16 follower. Coordinates are in angstroms.",
      "Bonds use zero-based XYZ row indices. Edges specify adjacency, with no bond orders.",
      "Common viewing pose with zero driver turn. No relaxation, velocities or applied forces.",
      "The full geometry is included regardless of the camera, slice or element setting.",
      "Tooth program 963 names one repeated mask. Sixteen digits index masks 451, 707, 835, 899.",
      "Static results apply to a separate isolated-follower test. Empty means not tested here.",
      "The first two digits of a case name identify opposite sectors. The sign specifies sense.",
      "Angles use millidegrees in the direction of the push. Invalid cases get no credit.",
      "See the study URL in machine.json for conditions, code, source data and scope.",
      "",
      "Edited and placed parts, data and annotations: Nick Titterton, 2026.",
      "New data CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ · "+source,
      "Derived from Tom Moore’s Diamond Machine Parts, with tooth and interior edits as indicated.",
      gallery.cad,"",gallery.notice
    ];
    const file = bundle([
      ["assembly.xyz",atoms.join("\n")+"\n"],["bonds.tsv",bonds.join("\n")+"\n"],
      ["machine.json",JSON.stringify(details, null, 2)+"\n"],["NOTICE.txt",notice.join("\n")]
    ]);
    const button = document.createElement("a");
    const url = URL.createObjectURL(file);
    button.href = url;
    button.download = "nanollm-"+key+".zip";
    document.body.append(button);
    button.click();
    button.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }

  const viewer = new view.Viewer($("viewport"), (pixels, zoom, count) => {
    const nm = [5,2,1,.5,.2].find(n => n * 10 * pixels <= 110) || .1;
    $("bar-length").style.width = (pixels*10*nm)+"px";
    $("bar-text").textContent = nm+" nm";
    $("zoom-in").disabled = zoom >= 4;
    $("zoom-out").disabled = zoom <= .6;
    $("viewport").setAttribute("aria-description", format.format(count)+" atoms visible before occlusion and cropping.");
  });
  for (const [label, names] of groups) {
    for (const field of [drawing, subject]) {
      const group = document.createElement("optgroup");
      group.label = label;
      for (const key of names) {
        if (field === drawing || records[key].static.length) group.append(new Option(labels[key], key));
      }
      if (group.childElementCount) field.append(group);
    }
  }

  const extras = {
    "reference":"A solid interior with trimmed teeth. This is the 136,335.168 Da mass reference for the shape search.",
    "spring-ring":"A calibration wheel with repeated holes. Its earlier deflection helped set the lowest test load.",
    "free-92":"The search left nine uneven openings. This was the lightest of ten candidates to pass every static test at 1,070 pN nm.",
    "ring-94":"Repeated circular cuts. This was the lightest regular candidate to pass every static test at 1,070 pN nm.",
    "free-98":"A heavier candidate with an unresolved unloaded state. All three static comparisons are invalid.",
    "spiral.000":"Curved openings follow the radius. The first eligible spiral in a new family of exchange problems.",
    "vault.000":"Varying cuts through the depth of the rim create arches. The first eligible vault in the geometry test.",
    "fork.000":"Supports branch toward the rim. The first eligible fork in a new family of exchange problems."
  };

  function describe(key) {
    if (extras[key]) return extras[key] + (records[key].static.length ? "" : " Geometry only here.");
    const [name, budget, program] = key.split("-");
    if (program) {
      const teeth = program === "uniform" ? "One cut repeats on every tooth." : "Sixteen teeth use four different cuts.";
      return teeth+" Swapping the pattern keeps the mass fixed on this interior. The static test uses 1,070 pN nm.";
    }
    return (name === "ring" ? "The search repeated a circular cut." : "The search could move individual carbon sites.") +
      " The pair had a budget of "+budget+"% of the solid reference mass, with the same shaft, teeth and outer diameter.";
  }

  let current = "free-92", inspecting = false;
  function redraw() {
    const mode = $("camera").querySelector('[aria-pressed="true"]').dataset.view;
    const elements = $("elements").checked;
    viewer.select(current, mode, elements);
    const wheel = mode === "face" || mode === "slice";
    const colors = elements ? "Carbon in charcoal, hydrogen in white." :
      (wheel ? "Orange follower." : "Blue driver, orange follower.");
    const label = {
      pair:"Reference pose.", face:"Follower only.",
      slice:"Central slice, 0.7 nm thick.", teeth:"Close-up at the reference pose."
    };
    $("legend").textContent = colors+" "+label[mode];
    $("legend").hidden = !inspecting;
  }

  function show(key, detail, focus=false) {
    current = key;
    inspecting = detail;
    const row = records[key];
    const count = format.format(gallery.driver.atoms+row.follower.atoms);
    drawing.value = key;
    $("intro").hidden = detail;
    $("inspector").hidden = !detail;
    $("camera").hidden = !detail;
    $("machines").setAttribute("aria-labelledby",detail ? "shape" : "title");
    $("caption").textContent = describe(key);
    $("inspect-result").hidden = row.static.length === 0;
    $("counter").textContent = String(keys.indexOf(key)+1).padStart(2,"0")+" / "+keys.length;
    $("shape").textContent = labels[key];
    $("material").textContent = count+" atoms";
    $("mass").textContent = number(row.mass_mDa/1000)+" Da";
    $("atoms").textContent = count;
    $("bonds").textContent = format.format(gallery.driver.edges+row.follower.edges);
    $("source").href = source+"/blob/main/docs/"+row.study+".md";
    if (row.static.length) {
      subject.value = key;
      table();
    }
    redraw();
    if (focus) {
      window.scrollTo(0,0);
      if (detail) drawing.focus({preventScroll:true});
      else document.querySelector(".brand").focus({preventScroll:true});
    }
  }

  function select(key) {
    show(key, true);
    try {
      history.replaceState(null, "", "#gear-"+key);
    } catch (error) {
      if (error.name !== "SecurityError") throw error;
    }
  }
  function route(focus) {
    const key = location.hash.slice(6);
    if (location.hash.startsWith("#slice-") && keys.includes(location.hash.slice(7))) {
      for (const item of document.querySelectorAll("[data-view]")) {
        item.setAttribute("aria-pressed", String(item.dataset.view === "slice"));
      }
      $("elements").checked = false;
      viewer.reset();
      show(location.hash.slice(7), true, focus);
    } else if (location.hash.startsWith("#gear-") && keys.includes(key)) {
      show(key, true, focus);
    } else if (location.hash === "#inspect") {
      show(current, true, focus);
    } else if (location.hash === "#top" || !location.hash) {
      for (const item of document.querySelectorAll("[data-view]")) {
        item.setAttribute("aria-pressed", String(item.dataset.view === "pair"));
      }
      $("elements").checked = false;
      viewer.reset();
      show("free-92", false, focus);
    }
  }
  $("download").onclick = () => exportGeometry(current);
  $("prev").onclick = () => select(keys[(keys.indexOf(current)+keys.length-1)%keys.length]);
  $("next").onclick = () => select(keys[(keys.indexOf(current)+1)%keys.length]);
  drawing.onchange = () => select(drawing.value);
  $("zoom-in").onclick = () => viewer.magnify(1);
  $("zoom-out").onclick = () => viewer.magnify(-1);
  $("reset-view").onclick = () => viewer.reset();
  $("elements").onchange = redraw;
  for (const button of document.querySelectorAll("[data-view]")) {
    button.onclick = () => {
      for (const item of document.querySelectorAll("[data-view]")) item.setAttribute("aria-pressed", String(button===item));
      redraw();
    };
  }

  let load = 1070;
  function node(kind, cls, text) {
    const el = document.createElement(kind);
    el.className = cls;
    if (text !== undefined) el.textContent = text;
    return el;
  }
  const rowAtLoad = key => records[key].static.find(s => s.nominal_pN_nm === load);
  function table() {
    const key = subject.value;
    if (!rowAtLoad(key)) load = 1070;
    const chosen = rowAtLoad(key);
    const restricted = records[key].static.length === 1;
    for (const btn of document.querySelectorAll("[data-load]")) {
      const value = Number(btn.dataset.load);
      btn.disabled = !records[key].static.some(q => q.nominal_pN_nm === value);
      btn.setAttribute("aria-pressed", String(value===load));
    }
    const cases = Object.entries(chosen.cases);
    const ceiling = Math.max(50, 10*Math.ceil((Math.max(...cases.map(([,v]) => v.valid ? v.along_mdeg : 0))+2)/10));
    const pc = n => (100*n/ceiling)+"%";
    const chart = $("forces");
    chart.replaceChildren();
    chart.style.setProperty("--start",pc(20));
    chart.style.setProperty("--end",pc(40));
    const summary = chosen.zero === "resolved" ? chosen.successes+" of 8 passed" : "Unresolved reference";
    $("verdict").textContent = summary+" · "+number(records[key].mass_mDa/1000)+" Da";
    for (const [id, q] of cases) {
      const mark = node("div","line "+(q.passed ? "pass" : "fail"));
      const track = node("span","track");
      track.setAttribute("aria-hidden","true");
      if (q.valid) {
        track.style.setProperty("--pos",pc(q.along_mdeg));
        track.append(node("i",""));
      }
      const status = !q.valid ? "Invalid" : (q.passed ? "Passed" : (!q.returns ? "Unverified" : (q.along_mdeg<20 ? "Too stiff" : "Too soft")));
      mark.append(
        node("span","angle",id.slice(0,2)+" "+(id[2]==="+" ? "+" : "−")),
        track,
        node("span","measure",q.valid ? number(q.along_mdeg,2) : "—"),
        node("span","sense",status)
      );
      chart.append(mark);
    }
    $("notes").textContent =
      (chosen.zero!=="resolved" ? "The unloaded reference was unresolved. No comparison earns credit." :
        "Twist in millidegrees, on a scale from 0 to "+ceiling+". The shaded band spans 20 to 40. The signs indicate opposite pushes.") +
      (restricted ? " This tooth pattern was tested at one load." : "");
    $("subject-link").href = "#gear-"+key;
    $("subject-link").textContent = "Inspect "+labels[key];
    const winners = service.filter(k => rowAtLoad(k)?.successes===8);
    winners.sort((a,b) => records[a].mass_mDa - records[b].mass_mDa);
    $("lightest").disabled = !winners.length;
    $("lightest-label").textContent = !winners.length ? "No qualifying candidate" :
      (winners[0]===key ? "Lightest of 10 candidates" : "Find the lightest passing pair");
    $("lightest").disabled = !winners.length || winners[0]===key;
    $("lightest").onclick = () => {
      subject.value = winners[0];
      table();
    };
  }

  for (const button of document.querySelectorAll("[data-load]")) {
    button.onclick = () => { load = Number(button.dataset.load); table(); };
  }
  subject.onchange = table;
  function benchmark() {
    const results = [
      [960, 241, 42, 86, 175],
      [960, 450, 267, 196, 245],
      [512, 512, 501, 504, 491]
    ];
    const [n, solvable, ...scores] = results[$("task").selectedIndex];
    const bars = $("bars");
    bars.replaceChildren();
    scores.forEach((value,i) => {
      const row = node("div","meter",["GPT-OSS base","Supervised","After self-play"][i]);
      const track = node("div","rail");
      const bar = node("div",value===Math.max(...scores) ? "winner" : "");
      bar.style.width = (100*value/n)+"%";
      track.append(bar);
      row.append(node("span","",value+" / "+n), track);
      bars.append(row);
    });
    $("model-detail").textContent = "A grid search found a passing placement for "+solvable+" of these "+n+" requests. Each bar uses all requests as its denominator.";
  }


  // Three fixed central slices. Use the same vertical interval and orientation as
  // the interactive view. Draw back to front with a depth cue for the cut surfaces.
  for (const link of document.querySelectorAll("[data-section]")) {
    const canvas = link.querySelector("canvas");
    const ctx = canvas.getContext("2d");
    const order = Array.from(view.ids(records[link.dataset.section].follower))
      .filter(i => Math.abs(view.xyz[3*i+2]-gallery.pose.axial_A) <= 3.5)
      .sort((i,j) => view.xyz[3*i+2]-view.xyz[3*j+2]);
    ctx.translate(canvas.width/2,canvas.height/2);
    ctx.scale(canvas.width/113,-canvas.width/113);
    for (const i of order) {
      const h = view.z[i] === 1;
      const x = view.xyz[3*i]-gallery.pose.span_A, y = view.xyz[3*i+1];
      const light = Math.max(0,view.xyz[3*i+2]-gallery.pose.axial_A+3.5);
      ctx.fillStyle = "hsl("+ (h ? 24 : 12) +" 85% "+(19+light*4.8+(h ? 20 : 0))+"%)";
      ctx.beginPath();
      ctx.arc(x, y, h ? .73 : .99, 0, Math.PI*2);
      ctx.fill();
      ctx.fillStyle = "rgba(255,255,245,.3)";
      ctx.beginPath();
      ctx.arc(x-.25, y+.28, .27, 0, Math.PI*2);
      ctx.fill();
    }
  }

  for (const link of document.querySelectorAll('a[href^="#"]')) {
    link.addEventListener("click", event => {
      if (!event.metaKey && !event.ctrlKey && !event.shiftKey && link.hash === location.hash) {
        if (/^#(inspect$|top$|gear-|slice-)/.test(link.hash)) {
          event.preventDefault();
          route(true);
        }
      }
    });
  }
  $("task").onchange = benchmark;
  benchmark();
  show("free-92",false);
  route(false);
  window.addEventListener("hashchange", () => route(true));
})();
