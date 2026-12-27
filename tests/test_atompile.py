import gzip
import hashlib
import io
import json
import lzma
import tarfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import cli, selection
from atompile.archives import archive_frames, extxyz
from atompile.catalog import Catalog, Shard, Source
from atompile.curriculum import examples, merge, write
from atompile.fetch import Budget, check_receipt, fetch, fetch_all, multipart_tag, on_disk, verify
from atompile.grids import BOHR_A, HARTREE_EV, probe
from atompile.pipeline import coverage, materialize
from atompile.population import contrast, state_values
from atompile.records import normalized, selected
from atompile.tasks import Example, composition, neighbors, site_prompt, split_for


def shard(data, reader="oc20", checksum=None):
    source = Source("foo", "interfaces", reader, "cc-by-4.0", "https://example.com", "v1", "Credit")
    return Shard(
        source,
        "a.tar",
        len(data),
        checksum or "sha256:" + hashlib.sha256(data).hexdigest(),
        "https://data.caltech.edu/a.tar",
    )


def archive(files, compressed=False):
    dest = io.BytesIO()
    with tarfile.open(mode="w:gz" if compressed else "w:", fileobj=dest) as f:
        for name, body in files:
            item = tarfile.TarInfo(name)
            item.size = len(body)
            f.addfile(item, io.BytesIO(body))
    return dest.getvalue()


def test_installed_catalog_does_not_depend_on_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("sources", "cards"):
        Path(name).mkdir()
    args = cli.parser().parse_args(["list", "--v1"])
    cat = Catalog.load()
    assert len(cat.sources) == 61
    assert len(cat.shards) == 2585
    assert Catalog.load(args.sources).shards == cat.shards
    chosen = selection.read(cat, args.selection)
    assert len(chosen.shards) == 2404
    assert sum(s.size for s in chosen.shards) == 2_268_438_651_571
    with pytest.raises(FileNotFoundError):
        Catalog.load(Path("sources"))


def test_catalog_and_edition_overrides(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parser = cli.parser()
    for name in ("machines", "sft", "preferences", "carbon"):
        argv = [name, "input", "output"]
        default = parser.parse_args(argv).card
        assert default.is_absolute() and default.name == name + ".md"
        assert default.is_file()
        assert parser.parse_args([*argv, "--card", "local.md"]).card == Path("local.md")
    for command in ("list", "fetch", "build", "status"):
        opts = ["--max-gb", "1"] if command == "fetch" else []
        assert parser.parse_args([command, *opts]).selection is None
        argv = ["--sources", "lock", command, *opts, "--selection", "local.json"]
        args = parser.parse_args(argv)
        assert args.selection == Path("local.json")
        assert args.sources == Path("lock")
        with pytest.raises(SystemExit):
            parser.parse_args([*argv, "--v1"])


def test_locked_catalog_roundtrip(tmp_path):
    catalog = Catalog.load()
    assert len(catalog.shards) == 2585
    assert len(catalog.sources) == 61
    assert sum(o.size for o in catalog.shards) == 3357546620070
    assert sum(o.size for o in catalog.select(["pubchemqc"])) == 982670445503
    assert len(list(catalog.select(["interfaces"], first=1))) == 3
    catalog.write(tmp_path)
    assert Catalog.load(tmp_path).shards == catalog.shards
    with pytest.raises(ValueError):
        list(catalog.select(["not-in-catalog"]))
    with pytest.raises(ValueError):
        Catalog([catalog.shards[0]] * 2)
    with pytest.raises(ValueError):
        Shard(
            catalog.shards[0].source,
            "ok/../bad",
            2,
            "md5:" + "1" * 32,
            "https://data.caltech.edu/bad",
        )


def test_populations_check_charge_and_both_partition_signs():
    attrs = dict(
        num_atoms=3,
        charge=0,
        spin=1,
        lowdin_charges=[-0.4, 0.2, 0.2],
        mulliken_charges=[-0.6, 0.3, 0.3],
    )
    q, spin, lo, mu = state_values(attrs, 3)
    assert q == 0 and spin == 1 and abs(sum(lo)) < 1e-8 and abs(sum(mu)) < 1e-8
    with pytest.raises(ValueError, match="Inconsistent"):
        state_values(attrs, 2)
    assert state_values(dict(attrs, charge=1), 3)[-2:] == (None, None)
    row = dict(
        atomic_numbers=[8, 1, 1],
        n_atoms=3,
        pbc=[False] * 3,
        positions_angstrom=[[0, 0, 0], [0.95, 0, 0], [-0.3, 0.9, 0]],
        source="omol25",
        object="fake",
        source_row=4,
        charges_e=lo,
        method="test",
    )
    rng = np.random.default_rng(915)
    out = contrast(row, dict(mulliken_charges_e=mu), rng)
    assert out.task == "population" and out.actions == ("A", "B")
    assert json.loads(out.details)["lowdin_e"][out.actions.index(out.answer)] == 0.2
    assert contrast(row, dict(mulliken_charges_e=[-x for x in mu]), rng) is None


def test_resumption_prefix_and_concurrent_cache(tmp_path):
    payload = b"abcdefghi"
    s = shard(payload)
    requests = []

    def request(req):
        requests.append(req.headers["Range"])
        assert req.headers["Range"] == "bytes=3-8"
        return httpx.Response(206, headers={"Content-Range": "bytes 3-8/9"}, content=payload[3:])

    target = s.local(tmp_path)
    target.parent.mkdir(parents=True)
    target.with_name("a.tar.partial").write_bytes(payload[:3])
    budget = Budget(6, 1)
    with (
        httpx.Client(transport=httpx.MockTransport(request)) as http,
        ThreadPoolExecutor(2) as pool,
    ):
        results = list(pool.map(lambda _: fetch(http, s, tmp_path, budget), range(2)))
    assert all(r.complete for r in results) and len(requests) == 1
    assert target.read_bytes() == payload and budget.written == 6
    prefix = on_disk(s, tmp_path, 4)
    assert prefix != target
    prefix.write_bytes(payload[:4])
    assert not verify(s, prefix, length=4).complete
    target.write_bytes(b"x" * len(payload))
    with pytest.raises(ValueError, match="Corrupt"):
        check_receipt(s, target, rehash=True)


def test_unaligned_resume_rechecks_disk_reserve_and_keeps_partial(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from atompile import fetch as module

    monkeypatch.setattr(module, "BLOCK", 4)
    payload = bytes(range(256)) * 6
    s = shard(payload)
    target = s.local(tmp_path)
    target.parent.mkdir(parents=True)
    part = target.with_name("a.tar.partial")
    part.write_bytes(payload[:3])
    budget = Budget(len(payload) - 3, 100)
    sizes = []

    def disk_usage(directory):
        assert directory == part.parent
        sizes.append(part.stat().st_size)
        return SimpleNamespace(free=100 if len(sizes) == 2 else 10_000)

    def request(req):
        pos = part.stat().st_size
        end = len(payload) - 1
        assert req.headers["Range"] == f"bytes={pos}-{end}"
        return httpx.Response(
            206,
            headers={"Content-Range": f"bytes {pos}-{end}/{len(payload)}"},
            content=payload[pos:],
        )

    monkeypatch.setattr(module.shutil, "disk_usage", disk_usage)
    with httpx.Client(transport=httpx.MockTransport(request)) as http:
        with pytest.raises(ValueError, match="disk space"):
            fetch(http, s, tmp_path, budget)
        assert sizes == [3, 3 + 1024]
        assert not target.exists() and part.read_bytes() == payload[:1027]
        assert not module.receipt_path(target).exists()
        assert budget.transferred == 1024
        assert fetch(http, s, tmp_path, budget).complete
    assert target.read_bytes() == payload
    assert budget.transferred == len(payload) - 3
    assert check_receipt(s, target, rehash=True).complete


def test_transfer_refusals(tmp_path):
    payload = b"12345678"
    s = shard(payload)
    with pytest.raises(ValueError, match="Transfer limit"):
        fetch_all([s], tmp_path, Budget(7, 1), jobs=2)
    with pytest.raises(ValueError, match="disk space"):
        fetch_all([s], tmp_path, Budget(99, 10**22))
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, content=payload))
        ) as h,
        pytest.raises(ValueError, match="range"),
    ):
        fetch(h, s, tmp_path, Budget(5, 1), length=4)
    assert not s.local(tmp_path).exists()


def test_multipart_check(tmp_path):
    f = tmp_path / "body"
    f.write_bytes(b"ab" * 3000000)
    tag = multipart_tag(f)
    assert tag.endswith("-2")
    s = shard(f.read_bytes(), checksum="etag:" + tag)
    assert verify(s, f).complete
    f.write_bytes(b"ab" * 2999999 + b"aa")
    with pytest.raises(ValueError, match="Multipart"):
        verify(s, f, etag=tag)


XYZ = b"""2
Lattice="3 0 0 0 3 0 0 0 10" Properties=species:S:1:pos:R:3:move_mask:L:1:tags:I:1:forces:R:3 energy=-10.3 free_energy=-123 pbc="T T F"
Ni 0 0 0 F 0 -1.0 0.1 0.2
H 1 0 0 T 2 1.0 -0.1 -0.2
"""


def test_oc_reader_pairs_nonadjacent_and_unshifted_energy(tmp_path):
    files = [(f"s/{i}.extxyz.xz", lzma.compress(XYZ)) for i in (3, 4)]
    files.extend(
        (f"s/{i}.txt.xz", lzma.compress(f"random{i},frame22,-8.0\n".encode())) for i in (4, 3)
    )
    data = archive(files, True)
    s = shard(data)
    p = tmp_path / "raw"
    p.write_bytes(data)
    stats = Counter()
    batches = list(archive_frames(s, p, stats, [], every=1, batch_size=2, workers=2))
    records = pa.Table.from_batches(batches).to_pylist()
    assert stats["frames"] == 2 and len(records) == 2
    assert [r["series"] for r in records] == ["random4", "random3"]
    assert records[1]["energy_ev"] == -10.3
    assert records[0]["pbc"] == [True, True, False]
    assert records[0]["movable"] == [False, True] and records[0]["site_tags"] == [0, 2]
    assert records[1]["max_force_ev_a"] == pytest.approx(np.sqrt(1.05))
    with pytest.raises(ValueError):
        extxyz(XYZ.replace(b"tags:I:1", b"bad:I:1"), "foo", 0, mp=False)


def test_mp_assembly_and_sidecar(tmp_path):
    xyz = b"""1
Lattice="4 0 0 0 4 0 0 0 4" Properties=species:S:1:pos:R:3:REF_forces:R:3 mp_id=mp-1 folder=unperturbed REF_energy=-3.2 REF_stress="1 2 3 4 5 6" functional=PBEsol converged=T pbc="T T T"
C 0 0 0 0.03 0 0
"""
    obs = dict(
        mp_id="mp-1",
        min_frequency=-0.1,
        max_frequency=25,
        formula_pretty="C",
        predicted_phonon_stable=True,
    )
    data = archive(
        [
            (
                "mp-1/05_supercell_static/supercells.extxyz.gz",
                gzip.compress(xyz + xyz.replace(b"converged=T", b"converged=F")),
            ),
            ("mp-1/06_harmonic_phonons/summary.json.gz", gzip.compress(json.dumps(obs).encode())),
            (
                "mp-1432/06_harmonic_phonons/summary.json.gz",
                gzip.compress(json.dumps(dict(obs, mp_id="mp-1432")).encode()),
            ),
        ]
    )
    s = shard(data, "phonon")
    raw, dest, work = [tmp_path / x for x in ("raw", "dest", "work")]
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=data))
    ) as h:
        fetch(h, s, raw, Budget(len(data), 0))
    report = materialize(s, raw, dest, work)
    assert report["stats"]["rejected"] == 1 and report["stats"]["frames"] == 1
    assert materialize(s, raw, dest, work) == report
    assert report["stats"]["mp_matched"] == report["stats"]["mp_summaries_only"] == 1
    assert coverage([s], raw, dest, work, verify=True)["totals"]["phonons_rows"] == 2
    result = pq.read_table(dest / report["output"]).to_pylist()[0]
    assert result["stress_native"] == [[1.0, 6.0, 5.0], [6.0, 2.0, 4.0], [5.0, 4.0, 3.0]]
    (dest / report["signal"]["output"]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="Side table"):
        materialize(s, raw, dest, work)


def test_density_probe_and_qm9_units(tmp_path):
    a = np.arange(8, dtype=float)
    item = probe(a, (2, 2, 2), np.eye(3) * 2, [[0, 0, 0], [1, 0, 0]], chgcar=True)
    assert item["integral_e"] == pytest.approx(3.5) and item[
        "midpoint_density_e_a3"
    ] == pytest.approx([0.25])
    with pytest.raises(ValueError):
        probe(a, (3, 2, 2), np.eye(3), [[1, 1, 1]], chgcar=False)
    buf = io.BytesIO()
    np.save(buf, np.full(8, 2 * BOHR_A**3 / 8))
    parts = {
        "centered.xyz": b"2\n\nH 0 1 1\nH 1 1 1\n",
        "box.dat": b"2 0 0 0 2 0 0 0 2",
        "grid_sizes_22.dat": b"2 2 2",
        "energy_22.dat": b"-1.0",
        "rho_22.npy": buf.getvalue(),
    }
    data = archive([("dsgdb9nsd_000001/" + k, b) for k, b in parts.items()], True)
    s = shard(data, "qm9")
    p = tmp_path / "density"
    p.write_bytes(data)
    signals = []
    rec = next(archive_frames(s, p, Counter(), signals, every=1000, batch_size=8)).to_pylist()[0]
    assert rec["energy_ev"] == pytest.approx(-HARTREE_EV)
    assert signals[0]["integral_e"] == pytest.approx(2)


def test_sampling_and_invalid_geometry():
    z = pa.array([[6, 1], [8, 8], [5, 14, 32], [14, 16]])
    mask = selected(np.arange(4), 5, 100, z)
    assert mask[0] and mask[2]
    assert np.array_equal(
        mask,
        np.r_[
            selected(np.arange(2), 5, 100, z.slice(0, 2)),
            selected(np.arange(2, 4), 5, 100, z.slice(2)),
        ],
    )
    stats = Counter()
    raw = {
        "configuration": ["a", "b"],
        "method": "test",
        "positions_angstrom": [[[0, 0, 0]], [[np.nan, 1, 1]]],
        "cell_angstrom": [np.eye(3).tolist()] * 2,
        "pbc": [[True] * 3] * 2,
        "atomic_numbers": [[6], [6]],
        "energy_ev": [np.nan, 0.0],
    }
    out = normalized(shard(b"abc"), np.arange(2), raw, stats)
    assert (
        out.num_rows == 1 and out["energy_ev"][0].as_py() is None and stats["invalid_geometry"] == 1
    )


def test_local_environment_and_rotated_label():
    row = dict(
        positions_angstrom=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        pbc=[True, False, False],
        cell_angstrom=np.diag([4.0, 0.0, 0.0]),
        atomic_numbers=[6, 1, 8],
        source="x",
        object="y",
        source_row=7,
        forces_ev_a=[[0.5, 0, 0], [1.0, 0, 0], [2.0, 0, 0]],
        method="A",
    )
    indices, xyz, r = neighbors(row, 0, cutoff=2.5)
    assert list(indices) == [1, 2] and np.allclose(xyz[0], [-1, 0, 0])
    example = site_prompt(row, np.random.default_rng(12), "force")
    info = json.loads(example.details)
    f = info["target_force_ev_a"]
    assert (
        np.linalg.det(info["basis"]) == 1
        and example.answer == "ABCDEF"[int(np.argmax(abs(np.array(f)))) * 2 + int(min(f) < 0)]
    )
    assert composition([1, 1, 6]) == composition([6, 1, 1, 6, 1, 1])


def test_group_integrity_and_conflicting_prompts(tmp_path):
    g = composition([6])
    split = split_for(g)

    def ex(a, txt, s=split):
        return Example(s, g, "phase", "test", "data", (1,), txt, ("A", "B"), a)

    src = tmp_path / "rows.parquet"
    write([ex("A", "one"), ex("A", "one"), ex("A", "two"), ex("B", "two")], src)
    report = merge([src], tmp_path / "result", tmp_path / "x.json")
    assert report["counts"][split] == 1 and report["counts"]["ambiguous_inputs"] == 1
    assert list(examples(sorted((tmp_path / "result").rglob("*.parquet")))) == [ex("A", "one")]
    write([ex("A", "one"), ex("B", "two", "test")], src)
    with pytest.raises(ValueError, match="Split group"):
        merge([src], tmp_path / "result", tmp_path / "x.json")
