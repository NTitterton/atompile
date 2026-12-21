"""An offline comparison of measured contact loads on a common idler."""

from __future__ import annotations

import base64
import json
from html import escape
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.gears.player import compact, sites

from . import dynamics as dyn
from . import export

HERE = Path(__file__).parent


def samples(train, trace, bins=900):
    """Retain sampled extrema for each support and the largest phase excursions."""
    errors, reactions = dyn.diagnostics(train, trace)
    indices = np.argmax(reactions, axis=0)
    maxima = np.array([np.max(reactions[:, j]) for j in range(3)])
    # Keep directions implicit, but check the magnitude of the vector sum.
    f, g = trace[:, 8:11], -trace[:, 15:18]
    denom = np.linalg.norm(f, axis=1) * np.linalg.norm(g, axis=1)
    cos = np.divide(np.sum(f * g, axis=1), denom, out=np.zeros_like(denom), where=denom > 1e-12)
    deg = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    deg[denom <= 1e-12] = -1.0
    cols = np.column_stack((trace[:, :4], reactions, deg, errors, trace[:, 6]))
    jumps = np.stack((np.abs(errors).max(axis=1), *reactions.T), axis=1)
    stride = max(1, len(trace) // bins)
    end = len(trace) // stride * stride
    groups = jumps[:end].reshape(-1, stride, 4)
    base = np.arange(0, end, stride)[:, None]
    choose = np.unique(
        np.concatenate(
            [
                (base + groups.argmax(axis=1)).ravel(),
                base[:, 0],
                np.arange(end, len(trace)),
                [0, len(trace) - 1],
                indices,
                np.abs(errors).argmax(axis=0),
            ]
        )
    )
    events = [int(np.searchsorted(choose, i)) for i in indices]
    if any(cols[choose[event], 4 + j] != maxima[j] for j, event in enumerate(events)):
        raise ValueError("Missing a support maximum")
    return cols[choose], events


def build(roots, labels, report=None):
    if len(roots) != len(labels) or not 1 <= len(roots) <= 12 or len(set(labels)) != len(labels):
        raise ValueError("Name each machine once")
    domain = dyn.Domain()
    records = {}
    machines = []
    duty = None
    evidence = json.loads(report.read_bytes()) if report else None
    for root, label in zip(roots, labels, strict=True):
        train, arrays, trace, doc = export.verify(domain, root)
        settings = (train.duty, doc["protocol"])
        if duty is not None and duty != settings:
            raise ValueError("Use one operating condition and timing in each comparison")
        duty = settings
        sizes = arrays["part_sizes"]
        source = np.split(arrays["source_index"], np.cumsum(sizes)[:-1])
        keys = []
        for rotor, code, index in zip(train.rotors, train.program[:3], source, strict=True):
            key = f"{rotor.key}-{code}"
            if key not in records:
                records[key] = dict(
                    **sites(rotor, index),
                    ids=base64.b64encode((index + 1).astype("<u4").tobytes()).decode(),
                )
            keys.append(key)
        row = dict(
            label=label,
            keys=keys,
            program=train.program,
            centers=train.centers,
            duty=doc["duty"],
            protocol=doc["protocol"],
            initial=arrays["initial_angles_rad"].tolist(),
            atom_count=len(arrays["atomic_numbers"]),
            sha256=digest(root / "transmission.json"),
            measured=doc["simulation"],
        )
        if trace is not None:
            series, jumps = samples(train, trace)
            row.update(samples=compact(series), events=jumps, frames=len(series))
        if evidence:
            choices = evidence["selection"]["programs"]
            matched = [k for k, v in choices.items() if v == list(train.program)]
            if not matched:
                raise ValueError("No held-out evidence for this design")
            label_key = matched[0]
            row["stress"] = evidence["results"]["stages"]["test"][label_key]
            row["stress_label"] = label_key
        machines.append(row)
    return dict(library=records, machines=machines)


def write(roots, labels, output, report=None):
    data = build(roots, labels, report)
    text = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = (HERE / "player.html").read_text()
    notice = Path("third_party/Diamond_Machine_Parts.LICENSE").read_text()
    page = template.replace("@@ATOMS@@", (HERE.parent / "gears/atoms.js").read_text())
    page = page.replace("@@NOTICE@@", escape(notice)).replace("@@DATA@@", text)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    print(output, len(data["machines"]), "trains", len(data["library"]), "parts")
