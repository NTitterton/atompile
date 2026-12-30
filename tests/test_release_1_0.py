"""Tag and lineage checks, with anonymous Hub and offline restore test doubles."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace as Row

import pytest

from atompile.fetch import digest


@pytest.fixture
def release(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("release_1_0")


def sample(release):
    refs, _ = release.old.inventory()
    extra = {**refs["machines"], "revision": "e" * 40, "branch": "atombench"}
    refs = {**refs, "atombench": extra}
    snapshots = {k: release.entry(k, v) for k, v in refs.items()}
    for i, k in enumerate(sorted(release.PRIMARY)):
        snapshots[k].update(revision=str(i) * 40, manifest=str(i) * 64)
    return dict(version=release.VERSION, snapshots=snapshots), refs


def test_release_editions(release):
    book, refs = sample(release)
    rows = release.validate(book, refs)
    assert len({(v["repo_id"], v["tag"]) for v in rows.values()}) == 13
    for k in ("nanollm", "atompile"):
        assert rows[k]["tag"] == "v1.0.0"
    assert rows["nanollm-force"]["tag"] == "v1.0.0-force"
    assert rows["atombench"]["tag"] == "v1.0.0-atombench"


@pytest.mark.parametrize(
    "name,key,value",
    [
        ("atompile", "tag", "main"),
        ("nanollm", "revision", "0" * 40),
        ("nanollm-assembly", "manifest", "3" * 64),
        ("atombench", "bytes", 100),
        ("atompile", "files", 5007.0),
        ("sft", "repo_type", "model"),
        ("atompile", "bytes", 1),
        ("carbon", "revision", "changed"),
        ("atompile", "repo_id", "another-repo"),
        ("atompile", "branch", "main"),
    ],
)
def test_untrusted_records(release, name, key, value):
    book, refs = sample(release)
    book["snapshots"][name][key] = value
    with pytest.raises(ValueError):
        release.validate(book, refs)


def test_missing_edition_and_extra_version(release):
    book, refs = sample(release)
    with pytest.raises(ValueError):
        release.validate({**book, "version": "1.0"}, refs)
    del book["snapshots"]["atombench"]
    with pytest.raises(ValueError):
        release.validate(book, refs)


def test_tag_namespace_and_anonymous_reads(release):
    book, _ = sample(release)
    rows = book["snapshots"]
    lookups = []
    entries = {}
    for typ in ("dataset", "model"):
        entries[typ] = Row(
            tags=[
                Row(name=v["tag"], target_commit=v["revision"])
                for v in rows.values()
                if v["repo_type"] == typ
            ],
            branches=[],
        )

    def list_refs(*, repo_id, repo_type, token):
        assert token is False
        lookups.append(repo_id)
        return entries[repo_type]

    api = Row(list_repo_refs=list_refs)
    release.check_tags(rows, api)
    assert len(set(lookups)) == len(lookups) == 2
    data = entries["dataset"]
    data.branches.append(Row(name="v1.0.0"))
    with pytest.raises(ValueError, match="ambiguous"):
        release.check_tags(rows, api)
    data.branches.clear()
    data.tags[0].target_commit = "c" * 40
    with pytest.raises(ValueError, match="moved"):
        release.check_tags(rows, api)


def test_get_uses_release_commit_and_its_own_pin(release, tmp_path, monkeypatch):
    book, refs = sample(release)
    rows = book["snapshots"]
    calls = []

    def restore(name, out, record, expected, *, workers):
        assert workers == 1 and out == tmp_path
        assert record["archive"] == rows[name]["revision"] != refs[name]["archive"]
        assert expected == dict(
            sha256=rows[name]["manifest"], files=rows[name]["files"], bytes=rows[name]["bytes"]
        )
        calls.append(name)
        return expected

    monkeypatch.setattr(release, "inventory", lambda: (rows, refs, {}))
    monkeypatch.setattr(release.old, "restore", restore)
    monkeypatch.setattr(
        sys, "argv", ["cmd", "--out", str(tmp_path), "--get", "nanollm", "nanollm", "atombench"]
    )
    release.main()
    assert calls == ["nanollm", "atombench"]
    for args in (["--get"], ["--get", "unknown"], ["--get", "--check-hub"], ["--get", "../file"]):
        monkeypatch.setattr(sys, "argv", ["cmd", *args])
        with pytest.raises(SystemExit) as err:
            release.main()
        assert err.value.code == 2
    assert calls == ["nanollm", "atombench"]


def test_card_license_and_payload_comparison(release, tmp_path):
    name = "atombench"
    base = "1" * 40
    current = "2" * 40
    h = "3" * 64
    old_card = b"original"
    new_card = b"---\nlicense: cc-by-4.0\n---\nhttps://github.com/NTitterton/atompile"
    seen = {}
    trees = {}

    def write(rev, key, body, lfs=None):
        src = tmp_path / rev / key
        src.parent.mkdir(exist_ok=True)
        src.write_bytes(body)
        trees.setdefault(rev, []).append(
            Row(path=key, size=len(body), blob_id=key if key == "payload" else rev + key, lfs=lfs)
        )
        return digest(src)

    for rev, card in ((base, old_card), (current, new_card)):
        record = dict(counts={"inputs": 3}, readme_sha256=write(rev, "README.md", card), files={})
        write(rev, "payload", b"row", Row(sha256=h))
        record["files"]["payload"] = dict(bytes=3, sha256=h)
        if rev == current:
            record["files"]["LICENSE.md"] = dict(bytes=5, sha256=write(rev, "LICENSE.md", b"terms"))
        sha = write(rev, "manifest.json", json.dumps(record).encode())
        seen[rev] = dict(sha256=sha, files=len(trees[rev]), bytes=sum(z.size for z in trees[rev]))
    prior = dict(archive=base, repo_type="dataset")
    new = dict(
        repo_id="nicktitterton/atompile",
        repo_type="dataset",
        tag=release.tag(name),
        revision=current,
        manifest=seen[current]["sha256"],
        files=seen[current]["files"],
        bytes=seen[current]["bytes"],
    )

    def get(*, revision, filename, **opts):
        assert opts["token"] is False and opts["repo_id"] == new["repo_id"]
        return tmp_path / revision / filename

    def info(**opts):
        assert opts["revision"] == release.tag(name) and opts["token"] is False
        return Row(private=False, id=opts["repo_id"], sha=current)

    api = Row(repo_info=info, list_repo_tree=lambda **opts: trees[opts["revision"]])

    def check():
        return release.remote(name, new, prior, seen[base], api, get)

    assert check()["lfs"] == 1
    payload = trees[current][1]
    payload.lfs.sha256 = "a" * 64
    with pytest.raises(ValueError, match="object"):
        check()
    payload.lfs.sha256 = h
    payload.blob_id = "changed"
    with pytest.raises(ValueError, match="contents"):
        check()
    payload.blob_id = "payload"
    (tmp_path / current / "LICENSE.md").write_bytes(b"other")
    with pytest.raises(ValueError, match="LICENSE"):
        check()


def test_release_receipt(release):
    rows, _, _ = release.inventory()
    audit = json.loads((release.REPORTS / "hub-1.0.0-audit.json").read_bytes())
    assert audit["tagged"] is True
    assert set(audit["checks"]) == set(rows)
    assert audit["script"] == digest(Path(release.__file__))
    assert audit["registry"] == digest(release.HUB)
    for name, row in rows.items():
        report = audit["checks"][name]
        assert all(report[k] == row[k] for k in ("revision", "manifest", "files"))
        assert 0 <= report["lfs"] < row["files"]
        assert len(report["card"]) == len(report["license"]) == 64
        assert report["card"] != report["license"]
