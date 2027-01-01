"""Audit the release counters without downloading example rows, weights or raw inputs."""

import json

import pytest

from scripts import edition_sizes as sizes


def test_input_sources():
    d = sizes.inputs()
    assert (d["bytes"], d["objects"], d["sources"]) == (2268438651571, 2404, 61)
    assert (d["retained"], d["examined"]) == (36028913, 632130285)
    assert d["retained"] + d["sampled_out"] + d["invalid"] == d["examined"]


def test_pins_offline(monkeypatch, capsys):
    monkeypatch.setattr(
        sizes, "metadata", lambda url: pytest.fail("Offline report contacted the Hub")
    )
    d = sizes.report()
    assert d["live_references"] is None
    assert d["tags"] == dict(
        dataset=dict(editions=6, files=5343, bytes=47001991636),
        model=dict(editions=7, files=148, bytes=453083184),
    )
    main = [r for r in d["editions"] if r["kind"] == "dataset" and r["ref"] == "main"]
    assert len(main) == 1 and main[0]["bytes"] == d["main_bytes"] == 42847697183
    earlier = json.loads((sizes.REPORTS / "hub-v1.json").read_text())["snapshots"]
    extra = json.loads((sizes.REPORTS / "hub-experiments.json").read_text())["snapshots"]
    assert earlier.keys().isdisjoint(extra)
    for kind in sizes.REPOS:
        public = [v for v in (earlier | extra).values() if v["repo_type"] == kind]
        assert d["branches"][kind]["bytes"] == sum(q["bytes"] for q in public)
        assert d["branches"][kind]["editions"] == len(public)
    sizes.render(d)
    text = capsys.readouterr().out
    assert "5.70%" in text and "--check-hub" in text


def test_online_comparison(monkeypatch):
    rows = sizes.report()["editions"]
    gets = []

    def fetch(url):
        gets.append(url)
        assert url.startswith("https://huggingface.co/api/")
        matches = [row for row in rows if url.endswith("/" + sizes.REPOS[row["kind"]] + "/refs")]
        return {
            key: [
                dict(name=v["ref"], targetCommit=v["revision"])
                for v in matches
                if v["reference"] == ref
            ]
            for key, ref in (("branches", "branch"), ("tags", "tag"))
        }

    monkeypatch.setattr(sizes, "metadata", fetch)
    assert sizes.report(True)["live_references"] == len(rows)
    assert len(set(gets)) == len(gets) == 2
    missed = rows[0] | dict(revision="0" * 40)
    with pytest.raises(ValueError, match="changed"):
        sizes.check_refs([missed], fetch)
    with pytest.raises(ValueError, match="changed"):
        sizes.check_refs([rows[-1] | dict(ref="unknown-tag")], fetch)
    with pytest.raises(ValueError, match="repository"):
        sizes.check_refs([rows[0] | dict(kind="unknown")], fetch)
