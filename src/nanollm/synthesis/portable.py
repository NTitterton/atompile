"""Offline head-to-head simulations using the wheel's two stock rotor files.

One private worker keeps its compiled kernels and its catalog of atom-edited parts
between rounds and requests. Only JSON data crosses the worker boundary.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import weakref
from contextlib import AbstractContextManager, suppress
from dataclasses import asdict
from pathlib import Path

from atompile.fetch import atomic_json, digest
from atompile.resources import DRIVE_PREVIEW
from nanollm import demo

from . import design, space
from .environment import AssemblyDuel, Outcome, View, validate_settings

_START = (
    "import sys; sys.path.insert(0, '.'); from nanollm.synthesis.portable import _serve; _serve()"
)


def _export(game, player, turn, dest):
    audit = game.audit()
    if player not in ("left", "right") or type(turn) is not int or not 0 <= turn < audit["rounds"]:
        raise ValueError("Choose an existing player and a zero-based round")
    entry = audit["episodes"][turn]["attempts"][int(player == "right")]
    codes = space.program_codes(entry["program"])
    pair = design.design(audit["request"], dest, manual=codes, domain=game._domain)
    files = ["pair.json", "design.json", "pair.xyz", "pair.mol", "geometry.npz"]
    if "motor" in audit["settings"]:
        from nanollm.library.motor_deploy import qualify

        qualify(dest)
        files.append("motor.json")
    if pair["source"]["codes"] != codes:
        raise ValueError("The exported design differs from the submitted action")
    notice = demo.NOTICE.name
    shutil.copyfile(demo.NOTICE, dest / notice)
    audit.update(
        player=player,
        round_index=turn,
        codes=codes,
        files={name: digest(dest / name) for name in files + [notice]},
    )
    atomic_json(dest / "match.json", audit)


def _serve():
    settings = json.loads(sys.stdin.readline())
    game = AssemblyDuel(**settings)
    for line in sys.stdin:
        try:
            op, *args = json.loads(line)
            if op == "reset":
                request, seed = args
                initial = game.reset(request, seed=seed)[0]
                value = asdict(initial)
            elif op == "step":
                views, returns, done = game.step(*args)
                value = ([asdict(v.history[-1]) for v in views], returns, done)
            elif op == "audit":
                value = game.audit()
            elif op == "export":
                player, turn = args
                # The destination path is internal. The parent reads it before the next command.
                with tempfile.TemporaryDirectory(dir=".") as tmp:
                    path = Path(tmp) / "design"
                    _export(game, player, turn, path)
                    print(json.dumps({"value": str(path)}), flush=True)
                    if sys.stdin.readline() != "done\n":
                        return
                continue
            else:
                raise ValueError("Unknown simulation command")
            print(json.dumps({"value": value}, allow_nan=False), flush=True)
        except (TypeError, ValueError, RuntimeError, OSError) as exc:
            print(json.dumps({"error": str(exc)}), flush=True)


def _shutdown(proc, tmp):
    try:
        with suppress(BrokenPipeError):
            proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait()
        proc.stdout.close()
    finally:
        tmp.cleanup()


def _last(data):
    return Outcome(**{k: tuple(v) if isinstance(v, list) else v for k, v in data.items()})


class PortableDuel(AbstractContextManager):
    """An AssemblyDuel with private offline CPU build and explicit export after play."""

    def __init__(self, *, rounds=1, workers=2, full_cycle=False, powered=False):
        self._settings = dict(
            rounds=rounds, workers=workers, full_cycle=full_cycle, powered=powered
        )
        # Validate before starting a process or touching temporary storage.
        validate_settings(**self._settings)
        self._proc = None
        self._views = None

    def _start(self):
        tmp = tempfile.TemporaryDirectory(prefix="nanollm-duel-")
        try:
            self._work = Path(tmp.name)
            demo.inputs(self._work, DRIVE_PREVIEW.parents[2])
            demo.kernels(self._work, motor=self._settings["powered"])
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-B", "-c", _START],
                cwd=self._work,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                env={
                    **os.environ,
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "VECLIB_MAXIMUM_THREADS": "1",
                },
            )
        except BaseException:
            tmp.cleanup()
            raise
        self._cleanup = weakref.finalize(self, _shutdown, self._proc, tmp)
        self._send(json.dumps(self._settings))

    def _send(self, message):
        self._proc.stdin.write(message + "\n")
        self._proc.stdin.flush()

    def _call(self, op, *args):
        self._send(json.dumps([op, *args], allow_nan=False))
        raw = self._proc.stdout.readline()
        if not raw:
            self.close()
            raise RuntimeError("The isolated CPU simulator stopped before replying")
        reply = json.loads(raw)
        if "error" in reply:
            raise ValueError(reply["error"])
        return reply["value"]

    def reset(self, request, *, seed=0):
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("Expected a nonnegative 63-bit seed")
        spec = design.validate(request)
        if self._proc is None:
            self._start()
        raw = self._call("reset", spec.record(), seed)
        view = View(raw["prompt"], tuple(tuple(f) for f in raw["fields"]), (), raw["remaining"])
        self._views = (view, view)
        return self._views

    def step(self, left, right):
        if self._views is None or self._views[0].done:
            raise RuntimeError("Reset before submitting a pair of programs")
        for move in (left, right):
            if (
                not isinstance(move, (tuple, list))
                or len(move) != 5
                or not all(
                    code in menu for code, menu in zip(move, self._views[0].fields, strict=True)
                )
            ):
                raise ValueError("Both players must submit five available three-digit codes")
        rows, rewards, done = self._call("step", left, right)
        self._views = tuple(
            View(v.prompt, v.fields, (*v.history, _last(row)), v.remaining - 1)
            for v, row in zip(self._views, rows, strict=True)
        )
        return self._views, tuple(rewards), done

    def _completed(self):
        if self._views is None or not self._views[0].done:
            raise RuntimeError("Finish the match before inspecting or exporting both proposals")

    def audit(self):
        self._completed()
        return self._call("audit")

    def export(self, player, dest, *, round_index=None):
        """Export both graphs and a new nominal full cycle for one completed proposal."""
        self._completed()
        dest = Path(dest)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Use a fresh machine directory")
        if round_index is None:
            round_index = self._settings["rounds"] - 1
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            relative = self._call("export", player, round_index)
            staged = Path(tmp) / "design"
            try:
                source = (self._work / relative).resolve()
                if source.parent.parent != self._work.resolve() or source.name != "design":
                    raise ValueError("Unexpected simulator output location")
                shutil.copytree(source, staged)
            finally:
                self._send("done")
            if dest.exists() or dest.is_symlink():
                raise FileExistsError("Output path was created during export")
            staged.rename(dest)
        return dest

    def close(self):
        if self._proc is not None:
            self._cleanup()
        self._proc = None
        self._views = None

    def __exit__(self, *exc):
        self.close()
