"""Cycle through selected adapters in one 120B process and check against single-model runs."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import inference, interoperability, publication
from nanollm.session import FOLDERS, PROGRAMS, DesignSession


def check_fields(example, receipt, logits):
    """Recompute native top-five moves, conditional probabilities and legal mass."""
    if (
        logits.ndim != 1
        or len(logits) != receipt["vocabulary"]
        or interoperability.fingerprint(example) != receipt["example_sha256"]
    ):
        raise ValueError("Wrong example or vocabulary")
    errors = []
    moves = []
    for field, menu, ids, reference in zip(
        example["fields"],
        example["menus"],
        example["allowed_token_ids"],
        receipt["fields"],
        strict=True,
    ):
        predicted = inference.rank(logits, ids, menu, min(5, len(ids)))
        other = reference["native"]
        if (
            field != reference["field"]
            or reference["choices"] != len(menu)
            or predicted["moves"] != other["moves"]
            or predicted["unconstrained_top_is_legal"] != other["unconstrained_top_is_legal"]
        ):
            raise ValueError(f"Different ranking for {field}")
        for x, y in zip(
            [predicted["legal_mass"], *predicted["probabilities"]],
            [other["legal_mass"], *other["probabilities"]],
            strict=True,
        ):
            if not math.isclose(x, y, rel_tol=0, abs_tol=1e-5):
                raise ValueError(f"Different probabilities for {field}")
            errors.append(abs(x - y))
        moves.append(predicted["moves"][0])
    return moves, max(errors)


def exercise(session, roles, dest):
    """Test the same simulator and recording formats used by the command line."""
    beam = publication.load(Path("configs/beam.json"))
    spec = publication.load(Path("examples/briefs/assembly.json"))
    result = {}
    frame = Path("examples/contacts/h15558-2-damped.xyz")
    result["site"] = session.query(frame, 28, "angle")
    if "force" in roles:
        result["direction"] = session.direction(frame, 28)
    first, _ = session.place("drive", beam)
    result["opening"] = first.best[0]
    if "revision" in roles:
        end, predictions = session.place("drive", beam, revise=True, budget=5)
        expected = [p["moves"][0] for p in predictions]
        if len(set(expected)) != 5 or len(end.history) != 5:
            raise ValueError("Repeated revision move")
        result["revision"] = dict(moves=expected, best=end.best[0])
        if expected[0] != result["opening"]:
            raise ValueError("Different opening in feedback mode")
    if "commission" in roles:
        from nanollm import replay
        from nanollm.transmission import commission
        from nanollm.transmission.commission_design import brief, installation

        folder = session.directory("commission")
        ref = publication.load(folder / "example.json")
        physical = installation(publication.load(Path("examples/commission/motor.json")))
        recorded = replay.record(
            session["commission"],
            "drive",
            brief(physical),
            ref["prompt"],
            [commission.CODES],
            folder / "designer.json",
            dest / "commission.json",
        )
        code = recorded.predict(ref["prompt"], commission.CODES)["moves"][0]
        result["commission"] = dict(
            code=code, program=commission.program(commission.plan(), physical, code)
        )
    for role in ("assembly", *PROGRAMS):
        if role not in roles:
            continue
        out = dest / role
        session.assemble(
            spec,
            out,
            adjust_edit_prior=role == "assembly",
            library=role == "library",
            motor=role == "motor",
            record_to=dest
            / {"assembly": "fields.json", "library": "shortlist", "motor": "steady"}[role],
        )
        saved = publication.load(out / "design.json")
        result[role] = dict(
            codes=saved["codes"],
            coordinates=digest(out / "pair.xyz"),
            bonds=digest(out / "pair.mol"),
        )
        if role == "motor":
            if saved["drive"] != "steady_torque" or saved["motor_sha256"] != digest(
                out / "motor.json"
            ):
                raise ValueError("Missing steady-motor result")
            result[role]["admissible"] = publication.load(out / "motor.json")["admissible"]
        if role == "assembly":
            if saved["codes"] != ["053", "159", "200", "306", "400"]:
                raise ValueError("Changed assembly")
            for key, ext in (("coordinates", "xyz"), ("bonds", "mol")):
                if result[role][key] != digest(Path(f"examples/assembly/adjusted.{ext}")):
                    raise ValueError(f"Changed {key}")
    return result


def run(root, roles, dest, motor_path=None):
    if (
        len(roles) < 2
        or roles[0] != "placement"
        or len(set(roles)) != len(roles)
        or any(k in roles for k in PROGRAMS)
        and "assembly" not in roles
    ):
        raise ValueError(
            "Choose unique roles starting with placement and include both assembly stages for library"
        )
    if dest and dest.exists():
        raise FileExistsError(dest)
    start = time.monotonic()
    with DesignSession(root, motor_path=motor_path) as session:
        elapsed = time.monotonic() - start
        print("Base and first policy ready in", round(elapsed, 2), "seconds", flush=True)
        handles = {role: session[role] for role in roles}
        samples = {}
        info = {}
        for role in roles:
            directory = session.directory(role)
            assembly = role in ("assembly", *PROGRAMS)
            metadata = publication.load(
                directory / ("assembly.json" if assembly else "designer.json")
            )
            receipt = directory / "forward.json"
            if not receipt.exists():
                receipt = Path(f"reports/reader-{role}.json")
            check = publication.load(receipt)
            path = directory / "example.json"
            codec = handles[role].codec
            sample = (
                publication.load(path)
                if path.exists()
                else publication.proposal_example(assembly, codec, metadata)
            )
            if (
                check["weights"] != metadata["files"]
                or check["revision"] != metadata["revision"]
                or check["selected"] != metadata["choice"]["recommended"]
                or codec.prompt(sample["prompt"]) != sample["input_ids"]
                or [[codec.single(c) for c in m] for m in sample["menus"]]
                != sample["allowed_token_ids"]
            ):
                raise ValueError("Different decoder, vocabulary or export")
            samples[role] = (sample, check)
            info[role] = dict(
                forward=digest(receipt), weights=metadata["files"]["adapter_model.safetensors"]
            )
        first = {}
        checks = []
        order = roles + list(reversed(roles[:-1])) + [roles[-1], "placement"]
        for role in order:
            sample, receipt = samples[role]
            output = handles[role].logits(sample["prompt"])
            winners, delta = check_fields(sample, receipt, output)
            if role in PROGRAMS:
                from nanollm.library.publication import programs

                menu = programs(publication.load(session.directory(role) / "library.json"), sample)
                interoperability.check_joint(menu, receipt["joint"])
                joint = interoperability.joint_readout(sample, output, menu)
                expected = receipt["joint"]["native"]
                delta = max(
                    delta,
                    max(
                        abs(a - b)
                        for a, b in zip(
                            joint["probabilities"], expected["probabilities"], strict=True
                        )
                    ),
                )
                if joint["index"] != expected["index"] or delta > 1e-5:
                    raise ValueError("Program menu or probabilities changed")
                winners = joint["codes"]
            reference = first.setdefault(role, output.detach().clone())
            error = float((output - reference).abs().max())
            if error != 0 or not torch.isfinite(output).all():
                raise ValueError(f"Output changed on revisiting {role}")
            checks.append(
                dict(
                    role=role,
                    winners=winners,
                    max_probability_difference=delta,
                    max_logit_change=error,
                )
            )
            print(role, winners, delta, error, flush=True)
        demos = exercise(session, roles, dest) if dest else {}
        if dest:
            sample, _ = samples["placement"]
            if not torch.equal(handles["placement"].logits(sample["prompt"]), first["placement"]):
                raise ValueError("Parent changed after generating geometry")
    return dict(
        version="designer-session-v1",
        policies=info,
        checks=checks,
        demonstrations=demos,
        load_seconds=elapsed,
        elapsed_seconds=time.monotonic() - start,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--roles", nargs="+", choices=tuple(FOLDERS), default=list(FOLDERS))
    p.add_argument("--examples", type=Path)
    p.add_argument("--motor-path", type=Path)
    p.add_argument("--report", type=Path, default=Path("artifacts/session-check.json"))
    args = p.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    atomic_json(args.report, run(args.root, args.roles, args.examples, args.motor_path))
