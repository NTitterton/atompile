"""Test the portable gallery in a clean directory, away from the simulator or a web service."""

import io
import posixpath
import shutil
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from scripts import build_gallery as site


def test_release(tmp_path, monkeypatch):
    # Stage a stand-alone set of inputs. Include one unlisted file to catch accidental recursion.
    orig = site.ROOT
    for key in (*site.PAGES, *site.ASSETS, *site.TERMS):
        source = orig / key
        (tmp_path / key).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, tmp_path / key)
        if key not in site.PAGES:
            continue
        for _, link in site.links(source.read_text()):
            url = urlsplit(link)
            if url.scheme or not url.path.endswith((".md", ".json")):
                continue
            local = posixpath.normpath(posixpath.join(posixpath.dirname(key), url.path))
            assert local and not local.startswith(("/", "../")) and (orig / local).is_file()
            target = tmp_path / local
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
    monkeypatch.setattr(site, "ROOT", tmp_path)
    (tmp_path / "site/unpublished.txt").write_text("missing from the zip")
    archive = site.build("v1.0.0")
    assert site.build("v1.0.0") == archive
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(set(z.namelist()))
        assert set(z.namelist()) == {
            "START.txt",
            *site.TERMS,
            *(site.destination(f) for f in (*site.ASSETS, *site.PAGES)),
        }
        landing = z.read("index.html")
        assert b"examples/assembly/paths.html" in landing
        assert b"/tree/v1.0.0/examples/assembly" in landing
        assert b"/tree/main/" not in landing and b"/blob/main/" not in landing
        assert b"/blob/v1.0.0/docs/release-1.0.md" in landing
        for href in (
            "https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0-atombench",
            "https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0",
            "https://huggingface.co/nicktitterton/nanollm/tree/v1.0.0",
            "https://github.com/NTitterton/atompile/releases/download/v1.0.0/atombench.pyz",
        ):
            assert f'href="{href}"'.encode() in landing
        assert b"blob/v1.0.0/docs/" in z.read("workshop.js")
        assert z.read("repairs.js") == site.source("site/repairs.js")
        assert b'src="repairs.js"' in z.read("index.html")
        assert b"blob/v1.0.0/docs/trim-exchange.md" in z.read("index.html")
        assert len(site.PAGES) == 89
        assert b'href="explore.html"' in landing and b"explore.js" not in landing
        assert b"explore.html" in z.read("START.txt")
        guide = z.read("explore.html")
        assert b"../examples/" not in guide and guide.count(b"<li ") == 88
        assert (
            b'href="six-teeth.html"' in guide
            and b'href="examples/armchair-8/bearing.html"' in guide
        )
        assert b'src="explore.js"' in guide and b'href="explore.css"' in guide
        assert b'href="flex.png"' in z.read("examples/assembly/flex.html")
        assert z.read("examples/assembly/flex.png") == site.source("examples/assembly/flex.png")
        for part in ("explore.js", "explore.css"):
            assert z.read(part) == site.source("site/" + part)
        assert b'href="returns.html"' in landing and b"released.js" not in landing
        assert b'href="mounts.html"' in landing and b"fixtures.js" not in landing
        assert b"mounts.html" in z.read("START.txt")
        mounts = z.read("mounts.html")
        assert b'src="fixtures.js"' in mounts and b'src="mounts.js"' in mounts
        assert mounts.index(b"mounts.js") < mounts.index(b"renderer.js")
        assert b"machines.js" not in mounts and b"repairs.js" not in mounts
        assert z.read("fixtures.js") == site.source("site/fixtures.js")
        assert b'href="repairs.html"' in landing and b"supports.js" not in landing
        assert b"repairs.html" in z.read("START.txt")
        choices = z.read("repairs.html")
        assert b'src="supports.js"' in choices and b'src="restore.js"' in choices
        assert (
            choices.index(b"supports.js")
            < choices.index(b"carbon.js")
            < choices.index(b"restore.js")
        )
        assert b"blob/v1.0.0/reports/paired-supports.json" in choices
        assert z.read("supports.js") == site.source("site/supports.js")
        assert b"blob/v1.0.0/third_party" in z.read("carbon.js")
        assert b'href="cold-loads.html"' in landing and b"braking.js" not in landing
        assert b"cold-loads.html" in z.read("START.txt")
        cold = z.read("cold-loads.html")
        assert (
            cold.index(b"blanks.js")
            < cold.index(b"carve.js")
            < cold.index(b"braking.js")
            < cold.index(b"brakes.js")
        )
        assert b"blob/v1.0.0/reports/gallery-cold-loads.json" in cold
        assert z.read("braking.js") == site.source("site/braking.js")
        assert b"braking.js" not in z.read("two-cuts.html")
        assert b'href="one-sweep.html"' in landing and b"sweeps.js" not in landing
        assert b"one-sweep.html" in z.read("START.txt")
        sweep = z.read("one-sweep.html")
        assert (
            sweep.index(b"blanks.js")
            < sweep.index(b"carve.js")
            < sweep.index(b"sweeps.js")
            < sweep.index(b"sweep.js")
        )
        assert b"blob/v1.0.0/reports/gallery-sweep.json" in sweep
        assert b"blob/v1.0.0/docs/repair-budget.md" in z.read("sweep.js")
        assert z.read("sweeps.js") == site.source("site/sweeps.js")
        assert b"sweeps.js" not in z.read("two-cuts.html")
        assert b'href="lineages.html"' in landing and b"lineages.js" not in landing
        assert b"lineages.html" in z.read("START.txt")
        trail = z.read("lineages.html")
        assert (
            trail.index(b"supports.js")
            < trail.index(b"carbon.js")
            < trail.index(b"lineages.js")
            < trail.index(b"lineage.js")
        )
        assert b"blob/v1.0.0/reports/evolving-paths.json" in trail
        assert z.read("lineages.js") == site.source("site/lineages.js")
        assert b'href="splits.html"' in landing and b"splits.js" not in landing
        assert b"splits.html" in z.read("START.txt")
        turns = z.read("splits.html")
        assert (
            turns.index(b"supports.js")
            < turns.index(b"carbon.js")
            < turns.index(b"splits.js")
            < turns.index(b"split-results.js")
            < turns.index(b"split.js")
        )
        assert b"blob/v1.0.0/docs/split-paths.md" in turns
        assert z.read("splits.js") == site.source("site/splits.js")
        assert z.read("split-results.js") == site.source("site/split-results.js")
        assert b"split-results.js" not in z.read("lineages.html")
        assert b'href="second-split.html"' in landing
        assert b'href="second-split.html"' in turns
        assert b"second-split.html" in z.read("START.txt")
        revisit = z.read("second-split.html")
        assert b'href="splits.html"' in revisit
        assert (
            revisit.index(b"supports.js")
            < revisit.index(b"carbon.js")
            < revisit.index(b"second-records.js")
            < revisit.index(b"second-design.js")
            < revisit.index(b"split.js")
        )
        assert b"split-results.js" not in revisit and b"splits.js" not in revisit
        assert b"blob/v1.0.0/docs/second-split.md" in revisit
        for component in ("second-design.js", "second-records.js", "second-split.css"):
            assert component.encode() not in landing + turns
            assert z.read(component) == site.source("site/" + component)
        for name in ("shaft-samples.js", "shaft-map.js", "shaft-map.css"):
            assert name.encode() in turns and name.encode() not in landing
            assert z.read(name) == site.source("site/" + name)
        assert b"span.js" not in trail
        assert b'href="bridges.html"' in landing and b"bridges.js" not in landing
        assert b"bridges.html" in z.read("START.txt")
        spans = z.read("bridges.html")
        assert (
            spans.index(b"supports.js")
            < spans.index(b"carbon.js")
            < spans.index(b"bridges.js")
            < spans.index(b"span.js")
        )
        assert b"blob/v1.0.0/reports/two-bridges.json" in spans
        assert z.read("bridges.js") == site.source("site/bridges.js")
        assert b"restore.js" not in spans
        assert b'href="two-cuts.html"' in landing and b"blanks.js" not in landing
        assert b"two-cuts.html" in z.read("START.txt")
        exercise = z.read("two-cuts.html")
        assert (
            exercise.index(b"renderer.js")
            < exercise.index(b"blanks.js")
            < exercise.index(b"carve.js")
            < exercise.index(b"tooth-camera.js")
            < exercise.index(b"teeth.js")
        )
        assert b"blob/v1.0.0/reports/gallery-two-cuts-check.json" in exercise
        assert b"blob/v1.0.0/examples/benchmark/README.md#two-cuts" in exercise
        assert z.read("blanks.js") == site.source("site/blanks.js")
        assert b"carbon.js" not in exercise
        assert b'href="cut-results.html"' in landing
        assert b"cut-results.html" in z.read("START.txt")
        scored = z.read("cut-results.html")
        assert b'href="two-cuts.html"' in scored
        assert (
            scored.index(b"blanks.js")
            < scored.index(b"carve.js")
            < scored.index(b"tooth-camera.js")
            < scored.index(b"cut-trials.js")
            < scored.index(b"cut-credit.js")
            < scored.index(b"fine-trials.js")
            < scored.index(b"cut-steps.js")
            < scored.index(b"rim-fields.js")
            < scored.index(b"rim-order.js")
            < scored.index(b"cut-results.js")
        )
        assert b"teeth.js" not in scored
        assert b'href="eight-moves.html"' in landing
        assert b'href="eight-moves.html"' in scored
        assert b"eight-moves.html" in z.read("START.txt")
        whole = z.read("eight-moves.html")
        assert b'href="cut-results.html"' in whole
        assert (
            whole.index(b"blanks.js")
            < whole.index(b"carve.js")
            < whole.index(b"tooth-camera.js")
            < whole.index(b"eight-records.js")
            < whole.index(b"eight-frames.js")
            < whole.index(b"eight-moves.js")
        )
        assert b"teeth.js" not in whole and b"cut-trials.js" not in whole
        assert b"blob/v1.0.0/docs/eight-moves.md" in whole
        assert b'href="six-teeth.html"' in landing
        assert b'href="six-teeth.html"' in whole
        assert b"six-teeth.html" in z.read("START.txt")
        subsets = z.read("six-teeth.html")
        assert b'href="eight-moves.html"' in subsets
        assert b"blob/v1.0.0/docs/restore-symmetry.md" in subsets
        assert b'src="teeth.js"' not in subsets and b"cut-trials.js" not in subsets
        assert (
            subsets.index(b"blanks.js")
            < subsets.index(b"carve.js")
            < subsets.index(b"tooth-camera.js")
            < subsets.index(b"cut-credit.js")
            < subsets.index(b"brake-record.js")
            < subsets.index(b"tooth-records.js")
            < subsets.index(b"tooth-effects.js")
            < subsets.index(b"six-teeth.js")
        )
        for component in ("six-teeth.js", "six-teeth.css", "tooth-records.js", "tooth-effects.js"):
            assert component.encode() not in landing + exercise + scored + whole
            assert z.read(component) == site.source("site/" + component)
        for component in (
            "eight-records.js",
            "eight-frames.js",
            "eight-moves.js",
            "eight-moves.css",
        ):
            assert component.encode() not in landing + exercise + scored
            assert z.read(component) == site.source("site/" + component)
        assert b'href="brake-example.html"' in landing
        assert b'href="brake-example.html"' in scored
        assert b"brake-example.html" in z.read("START.txt")
        story = z.read("brake-example.html")
        assert b'href="cut-results.html"' in story
        assert (
            story.index(b"tooth-camera.js")
            < story.index(b"cut-credit.js")
            < story.index(b"brake-record.js")
            < story.index(b"brake-example-data.js")
            < story.index(b"brake-example.js")
        )
        assert b"cut-trials.js" not in story and b"teeth.js" not in story
        assert b"blob/v1.0.0/reports/brake-example.json" in story
        assert b"blob/v1.0.0/scripts/workshop/play_brakes.py" in story
        for component in (
            "brake-example-data.js",
            "brake-record.js",
            "brake-example.css",
            "brake-example.js",
        ):
            assert component.encode() not in landing + exercise + scored
            assert z.read(component) == site.source("site/" + component)
        assert b"blob/v1.0.0/docs/rim-survey.md#what-did-the-shortlist-miss" in scored
        assert b"blob/v1.0.0/docs/brake-players.md" in scored
        assert b"blob/v1.0.0/docs/fine-cuts.md#does-the-advantage-survive" in scored
        for dependency in (
            "cut-trials.js",
            "cut-credit.js",
            "cut-results.js",
            "cut-steps.js",
            "fine-trials.js",
            "rim-order.js",
            "rim-order.css",
            "rim-fields.js",
        ):
            assert dependency.encode() not in landing + exercise
            assert z.read(dependency) == site.source("site/" + dependency)
        assert b"returns.html" in z.read("START.txt")
        returned = z.read("returns.html")
        assert b'src="released.js"' in returned and b'src="returns.js"' in returned
        assert b"shifts.js" not in returned and b"launches.js" not in returned
        assert b"blob/v1.0.0/docs/load-steps.md" in returned
        assert b'href="cuts.html#cuts-4-7-14-15"' in returned
        assert z.read("released.js") == site.source("site/released.js")
        for name in (
            "cut-walk",
            "cut-walk-measured",
            "first-miss",
            "first-miss-measured",
            "models",
            "guess-torque",
            "six-orders",
        ):
            file = f"examples/benchmark/{name}.html"
            assert f'href="{file}"'.encode() in landing
            assert f"{name}.html".encode() in z.read("START.txt")
            assert b"default-src 'none'" in z.read(file)
            assert b"/blob/main/" not in z.read(file)
            if name != "guess-torque":
                # Rewriting online links must leave every observation and logit intact.
                def payload(html):
                    return html.split(b'<script type="application/json"', 1)[1].split(
                        b"</script>", 1
                    )[0]

                assert payload(z.read(file)) == payload(site.source(file))
        entry = "examples/data/inputs.html"
        assert f'href="{entry}"'.encode() in landing
        assert entry.encode() in z.read("START.txt")
        saved = z.read(entry)
        marker = b'<script type="application/json" id="inventory">'
        assert saved.count(marker) == 1 and b"default-src 'none'" in saved
        assert saved.split(marker)[1] == site.source(entry).split(marker)[1]
        assert f"{site.GITHUB}/blob/main/".encode() not in saved
        assert b"github.com/facebookresearch/fairchem/blob/main/" in saved
        assert b"blob/v1.0.0/docs/data.md" in saved
        assert b'href="cuts.html"' in landing and b"chains.js" not in landing
        cuts = z.read("cuts.html")
        assert b'src="chains.js"' in cuts and b'src="cuts.js"' in cuts
        assert b"launches.js" not in cuts and b"shifts.js" not in cuts
        assert b"blob/v1.0.0/docs/gallery-cuts.md" in cuts
        assert b"blob/v1.0.0/docs/four-cuts.md" in z.read("cuts.js")
        assert b"blob/v1.0.0/third_party/" in z.read("cuts.js")
        assert b"/blob/main/" not in z.read("cuts.js")
        assert z.read("chains.js") == site.source("site/chains.js")
        assert b'src="cut-loads.js"' in cuts and b"cut-loads.js" not in landing
        assert z.read("cut-loads.js") == site.source("site/cut-loads.js")
        assert b"blob/v1.0.0/docs/all-cuts.md" in z.read("cuts.js")
        assert b"1,656 tests" in z.read("START.txt")
        assert b"cuts.html" in z.read("START.txt")
        assert b'href="deflection.html"' in landing and b"shifts.js" not in landing
        bending = z.read("deflection.html")
        assert b'src="shifts.js"' in bending and b'src="deflection.js"' in bending
        assert b"launches.js" not in bending and b'href="alignment.html"' in bending
        assert b'href="deflection.html"' in z.read("alignment.html")
        assert b"blob/v1.0.0/docs/gallery-deflection.md" in bending
        assert z.read("shifts.js") == site.source("site/shifts.js")
        assert b'src="prepared.js"' in bending
        assert z.read("prepared.js") == site.source("site/prepared.js")
        assert b'href="alignment.html"' in landing and b"launches.js" not in landing
        launch = z.read("alignment.html")
        assert b'src="launches.js"' in launch and b'src="alignment.js"' in launch
        assert b'href="alignment.css"' in launch and b'href="index.html#repair"' in launch
        assert b"blob/v1.0.0/docs/gallery-alignment.md" in launch
        assert b"blob/v1.0.0/docs/angle-tolerance.md" in z.read("alignment.js")
        assert b"/blob/main/" not in z.read("alignment.js")
        assert z.read("launches.js") == site.source("site/launches.js")
        for p in site.PAGES:
            name = site.destination(p)
            for clickable, link in site.links(z.read(name).decode()):
                if link.startswith("#"):
                    continue
                url = urlsplit(link)
                if url.scheme:
                    assert clickable and url.scheme == "https"
                else:
                    target = posixpath.normpath(posixpath.join(posixpath.dirname(name), url.path))
                    assert target in z.namelist()
        for f in site.TERMS:
            assert z.read(f) == (orig / f).read_bytes()


def test_reject_source_injection(monkeypatch, tmp_path):
    for ref in ("../example", "v1", "main/", "main?"):
        with pytest.raises(ValueError):
            site.build(ref)
    monkeypatch.setattr(site, "ROOT", tmp_path)
    p = tmp_path / "example.html"
    for url in ("https://example.org/app.js", "//example.org/tracker", "../local-data", "bad.html"):
        p.write_text(f'<script src="{url}"></script>')
        with pytest.raises(ValueError):
            site.page(p.name, "main")
    if hasattr(Path, "symlink_to"):
        (tmp_path / "linked").symlink_to(p)
        with pytest.raises(ValueError):
            site.source("linked")
