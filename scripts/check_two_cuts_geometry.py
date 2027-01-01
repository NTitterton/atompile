"""Cross-check every offline Two Cuts answer against the CPU atom builder.

This runs the file-based geometry library in a browser with a temporary page
and an offline browser context. No motion is evaluated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from atompile import brake_design as b
from atompile import tooth_recipe as t
from atompile.fetch import digest
from nanollm.workshop import inspection_archive as ia

if __package__:
    from .workshop import gallery_two_cuts as g
else:
    from workshop import gallery_two_cuts as g

OUTPUT = Path("reports/gallery-two-cuts-check.json")
SOURCE = Path("site/carve.js")

# Layout follows Structure.signature. No conversion of coordinate precision.
SETUP = """() => {
    const data=window.nanoBlanks;
    const lab=window.carveWheel(data);
    if (new Uint8Array(new Uint16Array([1]).buffer)[0]!==1)throw Error("Use a little-endian browser");
    async function sha(part){
        const n=part.z.length,e=part.bonds.length;
        const bytes=new Uint8Array(2*n+24*n+8*e);
        bytes.set(new Uint8Array(Int16Array.from(part.z).buffer),0);
        bytes.set(new Uint8Array(part.xyz.buffer),2*n);
        const view=new DataView(bytes.buffer);
        for(let i=0;i<e;i++)view.setUint32(26*n+8*i,part.bonds[i],true);
        const digest=await crypto.subtle.digest("SHA-256",bytes);
        return Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,"0")).join("");
    }
    window.compute=async names=>{
        const scores=[];
        for(const name of names)scores.push(await sha(lab.assemble(name)));
        return scores;
    };
    return Promise.all([sha(lab.driver),sha(lab.body)]);
}"""


def cross(page, lab, split, rows):
    seen = {}
    for i, item in enumerate(rows):
        if item["id"] != g.p.ident(split, i):
            raise ValueError("Bad question ID")
        for w in b.choices(item["drawing"]):
            seen.setdefault(w, None)
    ordered = sorted(seen)
    if len(ordered) != b.DRAWINGS[split]:
        raise ValueError("Bad drawing count")
    for start in range(0, len(ordered), 24):
        group = ordered[start : start + 24]
        got = page.evaluate("words=>window.compute(words)", group)
        for name, stamp in zip(group, got, strict=True):
            part = lab.follower(name)
            if part.signature() != stamp or lab.driver.mass_mDa + part.mass_mDa != t.MASS:
                raise ValueError("Different geometry for " + name)
            seen[name] = stamp
        if start % 480 == 0 or start + 24 >= len(ordered):
            print(split, start + len(group), "of", len(ordered), flush=True)
    return dict(
        drawings=len(ordered),
        questions=len(rows),
        answers=len(rows) * 16,
        pairs=len(set(seen.values())),
        signatures=hashlib.sha256(b.encode(seen)).hexdigest(),
    )


def proof():
    g.check()
    spec = json.loads(g.REPORT.read_bytes())
    if (
        spec["sha256"] != digest(g.OUTPUT)
        or spec["program"] != digest(Path(g.__file__))
        or spec["sources"] != g.PINS
    ):
        raise ValueError("Different source")
    spec_file = g.OUTPUT.read_bytes()
    data = json.loads(spec_file[len(g.PREFIX) : -2])
    lab, *_ = ia.stock()
    if data["panels"] != g.questions(b.read(b.PLAN, g.PINS[str(b.PLAN)])):
        raise ValueError("Different questions")
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as pw:
        root = Path(folder)
        (root / "blanks.js").write_bytes(spec_file)
        (root / "carve.js").write_bytes(SOURCE.read_bytes())
        entry = root / "test.html"
        entry.write_text(
            '<!doctype html><title>Local geometry</title><script src="blanks.js"></script><script src="carve.js"></script>'
        )
        browser = pw.chromium.launch(
            headless=True, args=["--disable-dev-shm-usage", "--renderer-process-limit=1"]
        )
        try:
            page = browser.new_page(offline=True)
            page.goto(entry.as_uri())
            if page.evaluate(SETUP) != [t.S8, t.H16]:
                raise ValueError("Different stock")
            report = {k: cross(page, lab, k, data["panels"][k]) for k in g.SPLITS}
        finally:
            browser.close()
    return dict(
        version=1,
        program=digest(Path(__file__)),
        source=digest(SOURCE),
        receipt=digest(g.REPORT),
        recipe=t.PIN,
        driver=t.S8,
        stock=t.H16,
        panels=report,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    raw = b.encode(proof())
    if args.verify:
        if OUTPUT.is_symlink() or OUTPUT.read_bytes() != raw:
            raise ValueError("Different proof")
    else:
        with OUTPUT.open("xb") as f:
            f.write(raw)
    print(raw.decode())


if __name__ == "__main__":
    main()
