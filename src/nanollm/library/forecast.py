"""Commit complete predictions on a fresh grid before starting the full-cycle tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from safetensors.torch import load_file

from atompile.curriculum import examples, write
from atompile.fetch import GB, digest
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import boundaries
from nanollm.posttrain.text import Encoding
from nanollm.synthesis import final, policy, questions, space, teachers

from . import physical, ranking


def observations(study, domain, workers):
    """Only use the common two-pitch sensor. It cannot select any of the library actions."""
    reqs = physical.operating_tests(study.cfg, physical.read(physical.PREVIOUS))
    root = study.root
    path = root / "questions/test.parquet"
    recipe = path.with_suffix(".json")
    meta = dict(
        lock=digest(root / "locked.json"),
        sensor=[2, 0.02],
        requests=fingerprint([r.record() for r in reqs]),
        physical=teachers.provenance(study.cfg),
        prompt=digest(Path(questions.__file__)),
    )

    def measure(req):
        return questions.Observation("test", req, domain.measure((req, space.CENTER, {}, 2, 0.02)))

    if not recipe.exists():
        if workers == 0:
            raise ValueError("Generate the two-pitch reference after selection")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fresh = list(pool.map(measure, reqs))
        write([r.cache_input(domain) for r in fresh], path)
        teachers.persist(recipe, dict(**meta, sha256=digest(path)))
    if physical.read(recipe) != dict(**meta, sha256=digest(path)):
        raise ValueError("Changed library test input")
    records = [questions.Observation.read(x, domain) for x in examples([path])]
    if (
        any(r.role != "test" for r in records)
        or [r.request for r in records] != reqs
        or {r.window for r in reqs} & {r.window for g in study.groups.values() for r in g.request}
    ):
        raise ValueError("Duplicate or overlapping evaluation grid")
    return path, records


def choose(study, lock, domain, records, forecasts):
    fixed = physical.read(study.root / "supervision/frozen.json")["fixed"]
    out = []
    for i, (r, scores) in enumerate(zip(records, forecasts, strict=True)):
        w = r.request.window
        programs = physical.programs(w, study.archive)
        if len(programs) != study.cfg["size"]:
            raise ValueError("Missing library entry")
        result = ranking.decisions(
            domain.choices(w.pair), programs, scores, fixed[w.pair], lock["recommended"]
        )
        for prog in result["programs"]:
            domain.build(w, prog)
        out.append(dict(index=i, request=r.request.record(), **result))
    return out


def export(decoder, study, lock, adapter, domain):
    files = final.export(decoder, physical.read(physical.PREVIOUS), lock, adapter, domain)
    card = adapter / "library.json"
    teachers.persist(
        card,
        dict(
            format=study.cfg["version"],
            model=lock["model"],
            revision=lock["revision"],
            assembly_sha256=files["assembly.json"],
            archive=study.archive,
            archive_sha256=lock["archive"],
            choice=lock,
            files=files,
            fields=list(space.FIELDS),
            scoring="conditional-product-v1",
            entries=study.cfg["size"],
        ),
    )
    return dict(**files, **{"library.json": digest(card)})


def contract(study, lock, adapter, proposals, prefixes):
    root = study.root
    return dict(
        config=study.cfg,
        lock=lock,
        requests=digest(root / "questions/test.json"),
        scores=digest(root / "test/fields.json"),
        proposed=fingerprint(proposals),
        prefixes=prefixes,
        parity=digest(root / "test-parity.json"),
        adapter=adapter,
        generator=digest(Path(__file__)),
        ranking=digest(Path(ranking.__file__)),
        adjustment=digest(Path(ranking.edit_exposure.__file__)),
    )


def predict(plan, study, lock, args):
    root = study.root
    domain = space.Domain()
    path, records = observations(study, domain, args.workers)
    model = plan.load()
    boundaries.prepare(
        model,
        plan.spec.depth,
        plan.budget,
        path,
        plan.args.cache,
        reserve=args.reserve_gb * GB,
        codec=Encoding(plan.name),
    )
    datasets = plan.open([(path, "test")])
    group = policy.Batch(datasets[0], records, domain, "cuda")
    decoder = plan.decoder(model, [study.datasets[0]])
    checks = boundaries.parity(decoder, datasets, all_batches=True)
    teachers.persist(root / "test-parity.json", checks)
    paths = {
        "restricted": study.origin,
        **{k: final.checkpoint(root, x) for k, x in lock["alternatives"].items()},
    }
    fields = [{} for _ in group.request]
    for key, source in paths.items():
        decoder.restore(load_file(source))
        y = group.snapshot(decoder, 1.0).cpu()
        for req, x, row in zip(group.request, y, fields, strict=True):
            menus = domain.choices(req.window.pair)
            row[key] = [v[list(menu)].tolist() for v, menu in zip(x, menus, strict=True)]
    proposals = choose(study, lock, domain, records, fields)
    decoder.restore(load_file(paths[lock["recommended"]]))
    files = export(decoder, study, lock, args.adapter, domain)
    teachers.persist(root / "test/fields.json", fields)
    teachers.persist(root / "test/actions.json", proposals)
    teachers.persist(
        root / "test/forecast.json", contract(study, lock, files, proposals, datasets[0].signature)
    )
    print(
        "Sealed decisions",
        len(proposals),
        "test batches",
        len(checks),
        "adapter",
        files,
        flush=True,
    )


def verify(study, lock, domain, args):
    root = study.root
    _, records = observations(study, domain, 0)
    fields = physical.read(root / "test/fields.json")
    proposals = choose(study, lock, domain, records, fields)
    stored = physical.read(root / "test/forecast.json")
    files = {
        name: digest(args.adapter / name)
        for name in (
            "adapter_config.json",
            "adapter_model.safetensors",
            "assembly.json",
            "library.json",
        )
    }
    if (
        proposals != physical.read(root / "test/actions.json")
        or stored != contract(study, lock, files, proposals, stored["prefixes"])
        or physical.read(args.adapter / "library.json")["archive"] != study.archive
    ):
        raise ValueError("Changed forecasts or exported adapter")
    return records, proposals, stored
