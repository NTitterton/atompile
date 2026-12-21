"""Use several nanoLLM adapters without reloading the 120B backbone."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from threading import get_ident

import torch

from atompile.fetch import digest
from nanollm.posttrain.inference import Designer, read_factors

FOLDERS = {
    "placement": "nanollm",
    "assembly": "nanollm-assembly",
    "force": "nanollm-force",
    "revision": "nanollm-revision",
    "library": "nanollm-library",
    "motor": "nanollm-motor",
    "commission": "nanollm-commission",
}
PROGRAMS = ("library", "motor")
COMMON = ("model", "revision", "attention", "prompt_template", "token_ids")


def _manifest(folder, role):
    name = "assembly.json" if role in ("assembly", *PROGRAMS) else "designer.json"
    info = json.loads((folder / name).read_bytes())
    if any(
        info["files"][file] != digest(folder / file)
        for file in ("adapter_config.json", "adapter_model.safetensors")
    ):
        raise ValueError(f"Damaged {role} adapter")
    choice = info["choice"]
    if (
        info["model"] != "gpt-oss"
        or choice["model"] != info["model"]
        or choice["revision"] != info["revision"]
        or choice["recommended"] not in choice["alternatives"]
    ):
        raise ValueError("Expected one selected GPT-OSS checkpoint")
    if role in ("assembly", *PROGRAMS):
        if info.get("format") != "assembly-v1" or ("archive" in choice) != (role in PROGRAMS):
            raise ValueError("Wrong assembly role")
        if role in PROGRAMS:
            if ("plan" in choice.get("tables", {})) != (role == "motor"):
                raise ValueError("Wrong motor constraint")
            from .library.design import metadata

            metadata(folder, model=True)
    else:
        expected = {
            "placement": None,
            "force": "local-force-v1",
            "revision": "drive-revision-v1",
            "commission": "commission-v1",
        }
        if choice.get("format") != expected[role]:
            raise ValueError("Wrong adapter role")
    return info


def _selected(metadata):
    choice = metadata["choice"]
    return choice["alternatives"][choice["recommended"]]["sha256"]


class _Policy:
    """A retained handle always activates its own updates before a forward pass."""

    def __init__(self, session, role):
        self._session, self._role = session, role

    @property
    def codec(self):
        return self._session._ready().codec

    def logits(self, prompt):
        return self._session._activate(self._role).logits(prompt)

    def predict(self, prompt, actions, keep=5):
        return self._session._activate(self._role).predict(prompt, actions, keep=keep)


class DesignSession:
    """One local, single-threaded model with a fixed set of lazily loaded task policies.

    Use as a context manager. The directory may contain the full model snapshot
    bundle or the adapter exports. The placement parent must always be present.
    """

    def __init__(self, root="artifacts/snapshots/v1", *, motor_path=None):
        self.root = Path(root)
        self.motor_path = (
            Path(motor_path) if motor_path is not None else self.root / FOLDERS["motor"]
        )
        self._owner = get_ident()
        directory = self.root / FOLDERS["placement"]
        self._info = {"placement": _manifest(directory, "placement")}
        self._model = Designer.open(directory)
        # CPU tensors can alias the live factors. Keep an immutable snapshot of the parent.
        weights = self._model.decoder.weights()
        self._factors = {"placement": {k: v.clone() for k, v in weights.items()}}
        self._active = "placement"

    def _ready(self):
        if self._model is None:
            raise RuntimeError("Closed design session")
        if self._owner != get_ident():
            raise RuntimeError("Use the thread that opened the design session")
        return self._model

    def __enter__(self):
        self._ready()
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self._model is not None:
            self._ready()
            self._model = None
            self._active = None
            self._factors.clear()
            self._info.clear()

    def directory(self, role):
        return self.motor_path if role == "motor" else self.root / FOLDERS[role]

    def __getitem__(self, role):
        model = self._ready()
        if role not in FOLDERS:
            raise KeyError(role)
        if role not in self._info:
            folder = self.directory(role)
            info = _manifest(folder, role)
            if role in PROGRAMS:
                self["assembly"]
            parent = self._info["assembly" if role in PROGRAMS else "placement"]
            origin = info["choice"]["origin" if role in ("assembly", *PROGRAMS) else "source"]
            if origin != _selected(parent) or any(info[k] != parent[k] for k in COMMON):
                raise ValueError(f"{role} does not match its parent checkpoint")
            factors = read_factors(folder, model.model, model.decoder)
            expected = self._factors["placement"]
            if set(factors) != set(expected) or any(
                v.shape != expected[k].shape
                or v.dtype != expected[k].dtype
                or not torch.isfinite(v).all()
                for k, v in factors.items()
            ):
                raise ValueError("Incompatible or nonfinite adapter factors")
            self._factors[role] = factors
            self._info[role] = info
        return _Policy(self, role)

    def _activate(self, role):
        model = self._ready()
        if role != self._active:
            # Never treat a partially written update as active, even after an interrupted copy.
            self._active = None
            model.decoder.restore(self._factors[role])
            self._active = role
        return model

    def query(self, frame, center, task, *, ensemble=False, **options):
        """Ask the placement model a site question in an isolated XYZ molecule."""
        from . import sites

        item = sites.prepare(*sites.read_xyz(Path(frame)), center, task, **options)
        return item.predict(self["placement"], ensemble=ensemble)

    def direction(self, frame, center, *, method="PBE-D3(BJ)/def2-SVP"):
        """Score the six local directions and map the top choice to the file's axes."""
        from . import local_axes
        from .directions.move import describe

        _, _, local, prompt = describe(Path(frame), center, method)
        result = self["force"].predict(prompt, local_axes.ACTIONS, keep=6)
        index = local_axes.ACTIONS.index(result["moves"][0])
        return dict(**result, unit_vector=local.moves[index].tolist())

    def place(self, task, brief, *, budget=1, revise=False, visible=True):
        """Simulate a placement or a sequence of revisions. Return the state and predictions."""
        from .revision import design as revision
        from .search import design

        example = design.as_example(task, brief.get("brief", brief))
        if not revise:
            return design.solve(example, budget, language=self["placement"])

        def propose(history, prompt, legal):
            return self["revision" if history else "placement"].predict(prompt, legal)

        return revision.solve(example, propose, budget=budget, visible=visible)

    def assemble(
        self,
        spec,
        output,
        *,
        budget=1,
        adjust_edit_prior=False,
        library=False,
        motor=False,
        record_to=None,
    ):
        """Build an atomic design using the existing typed simulator and recording readers."""
        from . import replay
        from .library import design as shortlist
        from .synthesis import design, questions, space

        output = Path(output)
        if output.exists():
            raise FileExistsError(output)
        library = library or motor
        if library and adjust_edit_prior:
            raise ValueError("Edit adjustment applies to independent choices only")
        if type(budget) is not int or not 1 <= budget <= (16 if library else 32):
            raise ValueError("Invalid simulation budget")
        role = "motor" if motor else "library" if library else "assembly"
        adapter = self.directory(role)
        policy = self[role]
        request = design.validate(spec)
        domain = space.Domain()
        menus = domain.choices(request.window.pair)
        info = self._info[role]
        if info["fields"] != list(space.FIELDS) or info["choices"][request.window.pair] != [
            list(m) for m in menus
        ]:
            raise ValueError("Changed field choices")
        reference = domain.measure((request, space.CENTER, {}, 2, 0.02))
        prompt = questions.prompt(request, reference)
        with tempfile.TemporaryDirectory() as scratch:
            dest = Path(record_to) if record_to is not None else Path(scratch) / "policy"
            if (
                dest.exists()
                or dest.resolve().is_relative_to(output.resolve())
                or output.resolve().is_relative_to(dest.resolve())
            ):
                raise FileExistsError("Choose separate unused recording and design paths")
            if _manifest(adapter, role) != info:
                raise ValueError("Adapter changed during this session")
            if library:
                dest.mkdir(parents=True)
                shutil.copyfile(adapter / "library.json", dest / "library.json")
                manifest, file = dest / "library.json", dest / "fields.json"
            else:
                manifest, file = adapter / "assembly.json", dest
            replay.record(policy, "assembly", spec, prompt, replay.groups(menus), manifest, file)
            if library:
                return shortlist.compose(spec, output, recorded=dest, budget=budget)
            return design.design(
                spec, output, recorded=dest, budget=budget, adjust_edit_prior=adjust_edit_prior
            )
