"""Bounded CPU memory for first derivatives of pinned AIMNet2 models on one structure."""

from __future__ import annotations

import ctypes
import importlib.metadata
import os
import shutil
import subprocess
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType

import numpy as np
import torch
from torch.autograd.function import once_differentiable

CODE = Path(__file__).with_suffix(".c")
OPTIONS = (
    "-O3",
    "-std=c11",
    "-ffp-contract=off",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-fPIC",
    "-shared",
)


@lru_cache(maxsize=1)
def library():
    compiler = shutil.which(os.environ.get("CC", "cc"))
    if compiler is None:
        raise RuntimeError("Install a C11 compiler")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "contract.so"
        subprocess.run([compiler, *OPTIONS, CODE, "-o", path], check=True)
        lib = ctypes.CDLL(str(path))
    flags = ("C_CONTIGUOUS", "ALIGNED")
    indices = np.ctypeslib.ndpointer(dtype=np.int32, ndim=2, flags=flags)
    tensor = np.ctypeslib.ndpointer(dtype=np.float32, flags=flags)
    for fn, count in ((lib.environment_sum, 3), (lib.environment_vjp, 5)):
        fn.argtypes = [ctypes.c_int] * 3 + [indices] + [tensor] * count
        fn.restype = ctypes.c_int
    return lib


def _apply(fn, edges, *tensors):
    n, width = edges.shape
    channels = tensors[0].shape[1]
    if fn(n, width, channels, edges.numpy(), *(x.detach().numpy() for x in tensors)):
        raise ValueError("Invalid neighbor matrix")


class Environment(torch.autograd.Function):
    """Sum neighbor features and project adjoints without an [atom, neighbor, channel, bin] array."""

    @staticmethod
    def forward(ctx, a, g, edges):
        if (
            a.ndim != 3
            or g.ndim != 4
            or edges.ndim != 2
            or a.shape[2] != 16
            or g.shape != (*edges.shape, 16, 4)
            or len(a) != len(edges)
            or not 0 < len(a) <= 100_000
            or not 0 < a.shape[1] <= 128
            or not 0 < edges.shape[1] <= 2048
            or any(x.device.type != "cpu" or x.dtype != torch.float32 for x in (a, g))
            or edges.device.type != "cpu"
            or edges.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Expected a single sparse CPU float32 geometry with 16 basis bins")
        if edges.dtype == torch.int64 and (edges.min() < 0 or edges.max() >= len(a)):
            raise ValueError("Invalid neighbor matrix")
        a, g, edges = a.contiguous(), g.contiguous(), edges.int().contiguous()
        out = a.new_zeros((*a.shape, 4))
        _apply(library().environment_sum, edges, a, g, out)
        ctx.save_for_backward(a, g, edges)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        a, g, edges = ctx.saved_tensors
        da, dg = torch.zeros_like(a), torch.zeros_like(g)
        _apply(library().environment_vjp, edges, a, g, grad.contiguous(), da, dg)
        return da, dg, None


def _sparse(module, data, features):
    from aimnet import nbops

    if nbops.get_nb_mode(data) != 1 or not module.d2features or module.training:
        raise ValueError("Expected flattened AIMNet2 inference")
    result = Environment.apply(features, data["g_sv"], data["nbmat"])
    return module._finish_convolution(data, result, 1)


@contextmanager
def bounded(calculator):
    """Use the sparse sum and accumulate the two system-wide charge updates in float64."""
    if importlib.metadata.version("aimnet") != "0.2.6":
        raise RuntimeError("Check the sparse interface against aimnet 0.2.6")
    model = calculator.model
    module = model.conv_a
    if (
        "forward" in vars(module)
        or "_update_q" in vars(model)
        or torch.device(calculator.device).type != "cpu"
    ):
        raise ValueError("Use an unmodified CPU calculator")
    update = model._update_q

    def precise_update(self, data, x, delta_q=True):
        # Preserve AIMNet's charge constraint and its derivative. Summing 10,092 terms
        # directly into float32 bins makes the result depend on the order of atoms.
        if x.dtype != torch.float32:
            raise ValueError("Expected float32 features for the charge iterations")
        data = update(data, x.double(), delta_q=delta_q)
        data["charges"] = data["charges"].float()
        data["a"] = data["a"].float()
        return data

    module.forward = MethodType(_sparse, module)
    model._update_q = MethodType(precise_update, model)
    try:
        yield
    finally:
        del model._update_q
        del module.forward
