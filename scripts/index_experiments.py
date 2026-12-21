"""Connect the post-v1 research folders to the audits that produced them."""

import argparse
import json
from pathlib import Path

from atompile import integrity
from atompile.fetch import atomic_json, digest


def read(path):
    return json.loads(path.read_bytes())


def adapter(folder, name, reports, machines, robust):
    study = name.removesuffix("-head")
    ref = reports / (study + "-study.json")
    result = read(ref)
    if (
        result["version"] != integrity.HEADS[name]
        or result["cfg"]["machines"] != machines
        or result["cfg"]["labels"] != robust
        or digest(ref) != digest(folder / "report.json")
        or digest(reports / (study + "-replay.json")) != digest(folder / "replay.json")
        or digest(folder / "selection.json") != result["selection"]
        or read(folder / "settings.json") != result["cfg"].get("protocol", result["cfg"])
        or set(result["export"]["files"]) != {"adapter_config.json", "adapter_model.safetensors"}
        or any(digest(folder / k) != v for k, v in result["export"]["files"].items())
        or (folder / "README.md").read_bytes() != Path("cards", name + ".md").read_bytes()
    ):
        raise ValueError("Different selection, training inputs or checked adapter weights")
    return integrity.verify(folder, sha256=digest(folder / "manifest.json"))


def index(root, reports):
    v1 = reports / "snapshots.json"
    base = read(v1)["snapshots"]
    machines = base["machines"]["sha256"]
    robust = read(reports / "robust.json")
    records = {
        "robust": dict(robust, sha256=robust["supplement"]),
        "robust-cycles": read(reports / "robust-cycles.json")["package"],
        "contact-training": read(reports / "contact-training.json"),
        "moving-contacts": read(reports / "moving-package.json"),
        "matched": read(reports / "matched.json"),
        "cycle-inputs": read(reports / "cycle-inputs.json"),
        "cycle-play": read(reports / "cycle-play.json"),
        "screens": read(reports / "screens.json"),
        "governor": read(reports / "governor.json"),
    }
    out = {}
    for k, record in records.items():
        out[k] = integrity.verify(root / k, sha256=record["sha256"])
        if out[k]["bytes"] != record["bytes"]:
            raise ValueError("Wrong experiment size")
    observed = read(root / "cycle-inputs/provenance/observations.json")
    if (
        records["cycle-inputs"] != {**out["cycle-inputs"], **observed}
        or observed["parent"] != machines
        or observed["proposals"] != read(reports / "league-moves.json")["plan"]["weights"]
        or read(root / "cycle-inputs/provenance/linear.json")
        != read(reports / "portfolio-choices.json")["weights"]
    ):
        raise ValueError("Different base states, proposals or training predictor")
    episodes = root / "cycle-play/provenance"
    audit = read(reports / "cycle-play-audit.json")
    physics = read(episodes / "physics.json")
    proposals = read(episodes / "proposals.json")
    if (
        records["cycle-play"]["parent"] != machines
        or audit["sha256"] != out["cycle-play"]["sha256"]
        or audit["motion_context"] != physics["plan"]["context"]
        or audit["short"] != physics["features"]
        or audit["requests"] != proposals["order"]
        or (audit["episodes"], audit["motions"], audit["grades"], audit["matches"])
        != (4800, 27724, 96000, 120000)
        or read(reports / "league-physics.json") != physics
        or read(reports / "league-moves.json") != proposals
        or read(episodes / "summary.json") != records["cycle-play"]["summary"]
        or read(episodes / "conditions.json")["machines"] != machines
    ):
        raise ValueError("Different Cycle Play proposals, rewards or audit")
    screen = records["screens"]
    contact = read(reports / "contact-fields.json")
    estimates = read(reports / "fast-turns.json")
    provenance = root / "screens/provenance"
    if (
        screen["parent"] != base["atompile"]["sha256"]
        or screen["parent"] != contact["parent"]
        or screen["parent"] != estimates["source"]
        or screen["builder"] != digest(Path("scripts/package_screens.py"))
        or screen["tables"] != {"contacts": contact["sha256"], "estimates": estimates["sha256"]}
        or (screen["positions"], screen["poses"], sum(screen["states"].values()))
        != (7590, 8307000, 151800)
        or read(provenance / "contacts.json") != contact
        or read(provenance / "estimates.json") != estimates
        or digest(provenance / "contacts.json") != estimates["fields"]
        or digest(root / "screens/data/contacts/grid/contact-fields.parquet") != contact["sha256"]
        or digest(root / "screens/data/estimates/grid/fast-turns.parquet") != estimates["sha256"]
    ):
        raise ValueError("Different contact or motion observations")
    drive = records["governor"]
    check = read(reports / "governor-audit.json")
    path = root / "governor/provenance"
    events = read(path / "events.json")
    if (
        drive["source"] != base["atompile"]["sha256"]
        or drive["reader"] != digest(Path("src/nanollm/transmission/governor_data.py"))
        or drive["command"] != digest(Path("scripts/governor_package.py"))
        or drive["events"] != digest(path / "events.json")
        or events != read(reports / "governor-events.json")
        or events["events"] != digest(path / "events.csv")
        or events["events"] != digest(reports / "governor-events.csv")
        or events["method"] != digest(Path("scripts/governor_events.py"))
        or events["source"] != digest(path / "outcomes.json")
        or events["source"] != digest(reports / "starting-speed.json")
        or digest(path / "plan.json") != digest(Path("configs/starting-speed.json"))
        or (drive["sites"], drive["bonds"]) != (414596, 694156)
        or (drive["episodes"], drive["actions"], drive["samples"], drive["steps"])
        != (144, 691200, 691344, 103680000)
        or check
        != dict(
            **out["governor"],
            episodes=drive["episodes"],
            transitions=drive["actions"],
            readings=drive["samples"],
            steps=drive["steps"],
            script=digest(Path("scripts/check_governor.py")),
            passed={"0.005": 36, "0.01": 36},
        )
    ):
        raise ValueError("Different controlled launches, timing or independent grades")
    controls = read(root / "robust-cycles/provenance/protocol.json")
    if (
        robust["machines"] != machines
        or read(root / "robust/provenance/labels.json")["parent"] != machines
        or controls["machines"] != machines
        or controls["source"] != robust["supplement"]
        or read(root / "contact-training/provenance/contact-selection.json")["carbon"]
        != base["carbon"]["sha256"]
        or read(root / "moving-contacts/provenance/study.json")["snapshot"]
        != base["atompile"]["sha256"]
        or read(root / "matched/provenance/selection.json")["config"]["parent"]
        != base["atompile"]["sha256"]
        or read(reports / "matched-audit.json")["sha256"] != out["matched"]["sha256"]
        or read(reports / "matched-physics.json")["sha256"] != out["matched"]["sha256"]
        or read(reports / "matched-physics.json")["parent"] != base["atompile"]["sha256"]
        or read(reports / "moving-audit.json")["sha256"] != out["moving-contacts"]["sha256"]
        or read(reports / "contact-training-audit.json")["manifest"]
        != out["contact-training"]["sha256"]
    ):
        raise ValueError("Different parent or supplement")
    for name in integrity.HEADS:
        out[name] = adapter(root / name, name, reports, machines, robust["supplement"])
    if (
        read(root / "cycle-head/settings.json")["simulator"]
        != read(reports / "robust-cycles.json")["plan"]["context"]
    ):
        raise ValueError("Cycle teacher build differs from the training records")
    return dict(
        format=integrity.EXPERIMENTS,
        v1_index=digest(v1),
        snapshots=out,
        files=sum(v["files"] for v in out.values()),
        bytes=sum(v["bytes"] for v in out.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.resolve().is_relative_to(a.root.resolve()):
        p.error("Keep the index outside the data")
    result = index(a.root, a.reports)
    atomic_json(a.out, result)
    check = integrity.verify_all(a.root, index=a.out)
    print(check["files"], "files", check["bytes"], "bytes", digest(a.out))
