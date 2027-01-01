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
        # Preserve the sign of zero even if arithmetic simplifies -0.0 to 0.0.
        # E2M1 and E4M3 use the top bit of each code for the sign. A product
        # takes the XOR of the component signs, including the outer scale.
        raw = tl.interleave(_e2m1(byte & 7) * step, _e2m1((byte >> 4) & 7) * step)
        factor_sign = (factor.to(tl.int32, bitcast=True) >> 16) & 32768
        scale_sign = ((sf & 128) << 8) ^ factor_sign
        sign = tl.interleave(((byte & 8) << 12) ^ scale_sign, ((byte & 128) << 8) ^ scale_sign)
        value = raw * factor
    else:
        j = original + tl.arange(0, BLOCK)
        code = tl.load(w + j).to(tl.int32)
        sf = tl.load(scales + j // 32).to(tl.int32)
        sign = (code & 128) << 8
        value = tl.load(fp + code) * tl.load(powers + sf)
    # Finite FP32 -> BF16, round to nearest with ties going to an even low bit.
    # Explicit rounding gives the same bits in Triton's interpreter and CUDA.
    bits = value.to(tl.int32, bitcast=True) & 2147483647
    magnitude = (bits + 32767 + ((bits >> 16) & 1)) >> 16
    restored = (magnitude | sign).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    tl.store(dest + output, restored)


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
