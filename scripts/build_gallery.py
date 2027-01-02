"""Build the offline project site from an explicit set of checked-in files."""

from __future__ import annotations

import argparse
import hashlib
import io
import posixpath
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/NTitterton/atompile"
LANDING = "site/index.html"
ASSETS = (
    "site/machines.js",
    "site/motion.js",
    "site/repairs.js",
    "site/launches.js",
    "site/shifts.js",
    "site/prepared.js",
    "site/chains.js",
    "site/cut-loads.js",
    "site/cuts.js",
    "site/cuts.css",
    "site/deflection.js",
    "site/deflection.css",
    "site/released.js",
    "site/returns.css",
    "site/returns.js",
    "site/mounts.js",
    "site/mounts.css",
    "site/fixtures.js",
    "site/carbon.js",
    "site/span.js",
    "site/span.css",
    "site/bridges.js",
    "site/lineage.js",
    "site/lineage.css",
    "site/lineages.js",
    "site/split.css",
    "site/split.js",
    "site/splits.js",
    "site/split-results.js",
    "site/second-split.css",
    "site/second-records.js",
    "site/second-design.js",
    "site/shaft-map.css",
    "site/shaft-map.js",
    "site/shaft-samples.js",
    "site/restore.js",
    "site/restore.css",
    "site/supports.js",
    "site/alignment.js",
    "site/alignment.css",
    "site/renderer.js",
    "site/teeth.css",
    "site/tooth-camera.js",
    "site/cut-results.css",
    "site/cut-results.js",
    "site/cut-credit.js",
    "site/brake-record.js",
    "site/brake-example-data.js",
    "site/brake-example.js",
    "site/brake-example.css",
    "site/cut-trials.js",
    "site/eight-moves.css",
    "site/eight-moves.js",
    "site/eight-frames.js",
    "site/eight-records.js",
    "site/six-teeth.css",
    "site/six-teeth.js",
    "site/tooth-effects.js",
    "site/tooth-records.js",
    "site/cut-steps.js",
    "site/fine-trials.js",
    "site/rim-order.css",
    "site/rim-order.js",
    "site/rim-fields.js",
    "site/teeth.js",
    "site/carve.js",
    "site/braking.js",
    "site/brakes.js",
    "site/brakes.css",
    "site/sweep.js",
    "site/sweeps.js",
    "site/sweep.css",
    "site/blanks.js",
    "site/workshop.js",
    "site/style.css",
    "site/explore.css",
    "site/explore.js",
    "examples/assembly/flex.png",
)
PAGES = (
    LANDING,
    "site/alignment.html",
    "site/cuts.html",
    "site/deflection.html",
    "site/returns.html",
    "site/mounts.html",
    "site/two-cuts.html",
    "site/cut-results.html",
    "site/eight-moves.html",
    "site/six-teeth.html",
    "site/brake-example.html",
    "site/cold-loads.html",
    "site/one-sweep.html",
    "site/repairs.html",
    "site/bridges.html",
    "site/lineages.html",
    "site/splits.html",
    "site/second-split.html",
    "site/explore.html",
    "examples/armchair-8/bearing.html",
    "examples/assembly/body.html",
    "examples/assembly/carbon-map.html",
    "examples/assembly/chains.html",
    "examples/assembly/choices.html",
    "examples/assembly/contact.html",
    "examples/assembly/crossover.html",
    "examples/assembly/drives.html",
    "examples/assembly/evolution.html",
    "examples/assembly/five-teeth.html",
    "examples/assembly/flex.html",
    "examples/assembly/installations.html",
    "examples/assembly/learned.html",
    "examples/assembly/limits.html",
    "examples/assembly/live-gear.html",
    "examples/assembly/paths.html",
    "examples/assembly/patterns.html",
    "examples/assembly/permanent.html",
    "examples/assembly/qualification.html",
    "examples/assembly/rebuild.html",
    "examples/assembly/repairs.html",
    "examples/assembly/retry.html",
    "examples/assembly/return.html",
    "examples/assembly/search.html",
    "examples/assembly/settling.html",
    "examples/assembly/sharing.html",
    "examples/assembly/shims.html",
    "examples/assembly/speed.html",
    "examples/assembly/teeth.html",
    "examples/backdrive/assembly.html",
    "examples/beam/gears.html",
    "examples/benchmark/cut-walk-measured.html",
    "examples/benchmark/cut-walk.html",
    "examples/benchmark/first-miss-measured.html",
    "examples/benchmark/first-miss.html",
    "examples/benchmark/guess-torque.html",
    "examples/benchmark/models.html",
    "examples/benchmark/practice.html",
    "examples/benchmark/review.html",
    "examples/benchmark/six-orders.html",
    "examples/bevel/drive.html",
    "examples/bevel/motor.html",
    "examples/bevel/pitch.html",
    "examples/bevel/selected.html",
    "examples/bevel/shaft.html",
    "examples/contacts/forces.html",
    "examples/contacts/moving.html",
    "examples/data/breakdown.html",
    "examples/data/elements.html",
    "examples/data/formulas.html",
    "examples/data/inputs.html",
    "examples/data/matched.html",
    "examples/data/pairs.html",
    "examples/data/self-play.html",
    "examples/data/tables.html",
    "examples/drive/cycles.html",
    "examples/drive/lab.html",
    "examples/drive/practice.html",
    "examples/drive/turns-validation.html",
    "examples/drive/turns.html",
    "examples/idler/train.html",
    "examples/large/assembly.html",
    "examples/large/governor.html",
    "examples/large/motor.html",
    "examples/large/reducer.html",
    "examples/library/lookup.html",
    "examples/library/motor.html",
    "examples/placement/drift.html",
    "examples/retrofit/h16-s16/comparison.html",
    "examples/retrofit/s8-h16/comparison.html",
)
TERMS = (
    "LICENSE",
    "NOTICE.md",
    "third_party/Diamond_Machine_Parts.LICENSE",
    "third_party/Apache-2.0.txt",
    "weights/NOTICE.md",
)
START = """nanoLLM · Atomic machines

Extract the whole archive, then open index.html in a modern web browser.
Select Guide or open explore.html to search all 88 other pages. Try “bevel”,
“torque” or “nanotube”. The three carbon drawings open the 3D viewer.
No web service, login, model download or connection is needed for the interactive examples.
The pages use JavaScript. For a software renderer use a browser without WebGL.
Drag, or focus the atomic drawing and use the arrow keys, +, - and Home.

Select Inspect the gears for camera controls, measured starts and exports.
Play opens a recorded launch. Switch between From rest and In motion to change the start.
Reference pose returns to the exact geometry in the download.
The Equal mass section locates three carbon exchanges and their load and launch results.
Try half a degree opens alignment.html with all 448 launches. Select a position and
choose Go to peak to see the gears at the largest force on the supports.
See where the gears bend opens deflection.html. Select Slice to inspect the follower
carbon with the largest shift. Switch between Isolated and Held without moving the camera.
Replay opens the original rigid trajectory at the first interval's support peak.
Compare four gears on the same shafts opens mounts.html. Pick a setting and a
direction, then change the driven gear. Save a release pose or all 2,496 results.
Where should the carbon go? opens repairs.html. Choose A through D on each
wheel and score both repairs. Change the load to see which rim atoms carry it.
Save the full assembly with XYZ or add individual bonds with JSON.
Six cuts, two bridges opens bridges.html. Choose a mass, a method and one
of eight directions to compare estimates with a force test. Save an image,
XYZ coordinates or the JSON with bonds and measurements.
A wheel evolves opens lineages.html. Trace an exchange history from the
starting wheel. Pick a carbon layout to download its bonds and coordinates,
or compare the spring estimates to the available force measurements.
Two cuts, one bridge opens splits.html. Explore 4,760 routes, select a
load or launch test where available and export the exact atoms.
How light can it go? opens second-split.html. Compare 18 nominations at
three masses, follow each route and inspect all eight signed loads.
Follow one tooth after release opens returns.html. Switch between Loaded and Released.
Choose Patch to see the same 169 atoms on five paths, or select Site to follow bonds.
The CSV records the whole wheel in the state you see, including bare forces.
Cut the weight opens cuts.html. Choose a number to restore or remove a chain.
Compare loads shows the spring estimates and force results for all 207 balanced
wheels. Browse by mass and signed passes or save all 1,656 tests in a CSV.
Save drawing exports the selected pair. Show original only changes the view.

From AtomBench, open one-sweep.html to repair a gear within 128 tests.
Compare your play log with eleven saved teams. Save an image or all atoms.
In cold-loads.html, compare four equal-mass wheels as the brake changes.
Select a start to see both time steps, inspect the changed atoms on a tooth
and save the positions, bonds or all 5,120 measurements.
From AtomBench, open two-cuts.html. Keep one carbon pair on each of two
teeth or choose an opening to inspect. Save answers before closing. The
command-line scorer takes full JSONL submissions for one role at a time.
Once you have played, cut-results.html compares your answer sheet against
GPT-OSS. Inspect five passes or failures for each start and export the panel.
Which cut wins? opens brake-example.html. Explore one complete simulation
or open a local JSON file from play_brakes.py. Compare all openings and
check any start. The work credit always includes zeros for failures.
Open the finer steps comparison to see where the winner switches on a drawing.
Check both motors together or each on its own. Export all 480 comparisons.
Open six-teeth.html to toggle edits and compare exactly which starts survive.
Open eight-moves.html to compare eight designers across whole gears.
Replay the edits, inspect each tooth and save CSV scores or XYZ atoms.
Open the other AtomBench exercises under examples/benchmark/.
models.html compares the original and trained models on nine additional events.
Go to the draft picker to inspect a repair or download all 2,048 answers for a comparison.
first-miss.html lets you try a test order. Compare it with the recorded results
in first-miss-measured.html. An invalid measurement has two scoring options.
cut-walk-measured.html reveals all eight recorded tests after each committed swap.
cut-walk.html lets you exchange carbon paths and save a route using spring estimates.
guess-torque.html compares a push with the same heated gear moving freely.
six-orders.html shows the choices of 28 players, before and after moving the answers.

From AtomPile, Choose original files opens examples/data/inputs.html.
Pick an archive or a whole source. Save a list for AtomPile and check
the storage estimate. Downloading the originals is a separate step.

Links to GitHub and Hugging Face need a connection. Links within the gallery
open the included viewers. HTML examples intended for practice contain public answers.
See NOTICE.md and third_party/ for credits. The original CAD is by Tom Moore.
All measurements are simulations. The camera is independent of the exported pose.
"""


def destination(path):
    return path.removeprefix("site/")


def source(key):
    """Allow data under the project root only. No implicit inclusion by glob or link."""
    name = ROOT / key
    if ".." in Path(key).parts or name.resolve() != name or not name.is_relative_to(ROOT):
        raise ValueError(f"Unexpected source {key}")
    return name.read_bytes()


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.items = []

    def handle_starttag(self, tag, attrs):
        for k, value in attrs:
            if k in {"srcset", "poster", "action", "srcdoc"}:
                raise ValueError(f"Unreviewed dependency {tag}.{k}")
            if value and k in {"src", "href"}:
                self.items.append((tag == "a" and k == "href", value))


def links(body):
    parser = Links()
    parser.feed(body)
    parser.close()
    return parser.items


def page(path, ref):
    body = source(path).decode("utf-8")
    linked = set()
    for anchor, link in links(body):
        url = urlsplit(link)
        if link.startswith("#"):
            continue
        if url.scheme or url.netloc:
            if not anchor or url.scheme != "https" or not url.netloc:
                raise ValueError(f"Nonlocal dependency {path} {link[:90]}")
            continue
        if not re.fullmatch(r"[a-zA-Z0-9_./-]+", url.path) or url.path.startswith("/"):
            raise ValueError(f"Unexpected URL {path} {link[:90]}")
        key = posixpath.normpath(posixpath.join(posixpath.dirname(path), url.path))
        tail = link[len(url.path) :]
        if key in PAGES or key in ASSETS:
            linked.add(key)
            updated = posixpath.relpath(
                destination(key), posixpath.dirname(destination(path)) or "."
            )
        elif (
            anchor
            and key.endswith((".md", ".json"))
            and not key.startswith("../")
            and (ROOT / key).is_file()
        ):
            updated = f"{GITHUB}/blob/{ref}/{key}"
        else:
            raise ValueError(f"Unlisted dependency {path} {link[:90]}")
        if updated != url.path:
            for quote in ('"', "'"):
                for attr in ("href=", "src="):
                    # Preserve all authored example data and scripts.
                    base = attr + quote
                    body = body.replace(base + link + quote, base + updated + tail + quote)
    for kind in ("blob", "tree"):
        body = body.replace(f"{GITHUB}/{kind}/main/", f"{GITHUB}/{kind}/{ref}/")
    local = {destination(k) for k in linked}
    for _, link in links(body):
        url = urlsplit(link)
        if url.scheme or link.startswith("#"):
            continue
        if (
            posixpath.normpath(posixpath.join(posixpath.dirname(destination(path)), url.path))
            not in local
        ):
            raise ValueError(f"Link rewrite failed in {path}")
    return body.encode("utf-8"), linked


def build(ref="main"):
    if not re.fullmatch(r"main|[0-9a-f]{40}|v[0-9]+\.[0-9]+\.[0-9]+", ref):
        raise ValueError("Use main, a full commit ID or a version tag")
    todo = {LANDING}
    entries = {}
    while todo:
        key = todo.pop()
        if destination(key) in entries:
            continue
        if key in PAGES:
            data, linked = page(key, ref)
            todo.update(linked)
        else:
            data = source(key)
            if key in (
                "site/workshop.js",
                "site/alignment.js",
                "site/cuts.js",
                "site/carbon.js",
                "site/sweep.js",
            ):
                data = data.replace(b"/blob/main/", f"/blob/{ref}/".encode())
        entries[destination(key)] = data
    if set(entries) != {destination(k) for k in (*PAGES, *ASSETS)}:
        raise ValueError("Unreachable gallery asset")
    for name in TERMS:
        entries[name] = source(name)
    entries["START.txt"] = (START + "\n" + GITHUB + "/tree/" + ref + "\n").encode("utf-8")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zf:
        for name, raw in sorted(entries.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            zf.writestr(info, raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return out.getvalue()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--revision", default="main", help="GitHub revision for online study links")
    cli.add_argument("--verify", action="store_true", help="Rebuild and compare an existing zip")
    args = cli.parse_args()
    if args.output.suffix != ".zip":
        cli.error("Use a .zip file")
    data = build(args.revision)
    if args.verify:
        if args.output.read_bytes() != data:
            cli.error("Archive differs")
    else:
        with args.output.open("xb") as stream:
            stream.write(data)
    print(hashlib.sha256(data).hexdigest(), len(data), args.output.name)


if __name__ == "__main__":
    main()
