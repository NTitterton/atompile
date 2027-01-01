"""Expand one pinned Inkling projection into preallocated BF16 storage."""

import torch
import triton
import triton.language as tl

from nanollm.posttrain.packed import _e2m1


@triton.jit
def _expand(
    w,
    scales,
    factors,
    fp,
    powers,
    dest,
    NV: tl.constexpr,
    GATE: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # All rows have an exact multiple of BLOCK columns. Gate and up rows
    # alternate in the file and occupy consecutive halves in the runtime.
    pid = tl.program_id(0)
    row = pid // (COLS // BLOCK)
    col = (pid % (COLS // BLOCK)) * BLOCK
    original = row * COLS + col
    if GATE:
        row = (row // ROWS) * ROWS + (row % 2) * (ROWS // 2) + (row % ROWS) // 2
    output = row * COLS + col + tl.arange(0, BLOCK)
    if NV:
        i = original // 2 + tl.arange(0, BLOCK // 2)
        byte = tl.load(w + i).to(tl.int32)
        sf = tl.load(scales + i // 8).to(tl.int32)
        step = tl.load(fp + sf)
        factor = tl.load(factors + pid // (ROWS * (COLS // BLOCK)))
        raw = tl.interleave(_e2m1(byte) * step, _e2m1(byte >> 4) * step)
        tl.store(dest + output, raw * factor)
    else:
        j = original + tl.arange(0, BLOCK)
        code = tl.load(w + j).to(tl.int32)
        sf = tl.load(scales + j // 32).to(tl.int32)
        tl.store(dest + output, tl.load(fp + code) * tl.load(powers + sf))


def expand(target, packed, lookup, gate):
    if not target.is_cuda or not target.is_contiguous() or target.dtype != torch.bfloat16:
        raise ValueError("Expected contiguous CUDA BF16 destination")
    n, rows, cols = target.shape
    fp, powers = lookup
    w, s, f = packed
    nv = f is not None
    if (
        type(gate) is not bool
        or cols != (2304 if gate else 1152)
        or rows != 2304
        or not 1 <= n <= 128
        or w.shape != (n, rows, cols // (2 if nv else 1))
        or s.shape != (n, rows, cols // (16 if nv else 32))
        or w.dtype != torch.uint8
        or s.dtype != torch.uint8
        or any(v.shape != (256,) or v.dtype != torch.float32 for v in lookup)
        or nv
        and (f.shape != (n,) or f.dtype != torch.float32)
        or any(
            x.device != target.device or not x.is_contiguous()
            for x in (*packed, *lookup)
            if x is not None
        )
    ):
        raise ValueError("Different expert format")
    block = 256 if gate else 128
    _expand[(target.numel() // block,)](
        w, s, f if nv else fp, fp, powers, target, nv, gate, rows, cols, block, num_warps=2
    )
