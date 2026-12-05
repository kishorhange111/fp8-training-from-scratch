"""Real FP8 on tensor cores: the same recipes as :mod:`lowp.scaling`, run by the hardware.

Everything else in this package *simulates* low precision. Values are rounded onto the
format's grid and multiplied in fp32. This module runs FP8 GEMMs for real, with
``torch._scaled_mm`` (cuBLASLt on Ada / Hopper, sm_89+). That allows three checks the
simulation cannot do by itself:

1. **The grids agree.** :func:`to_fp8` is a hardware cast. Dequantised, it must equal
   :func:`lowp.scaling.tensor` bit for bit, because both round to the same E4M3 values.
2. **The accumulator is what differs.** Once the inputs are identical, any gap between a
   hardware FP8 GEMM and the exact product of the same quantised values comes from how
   the tensor core accumulates. DeepSeek-V3 (2024) reports that Hopper's FP8 GEMMs keep
   only about 14 bits in the accumulator, and that the error grows with K.
   :func:`accumulation_error` measures that against a float64 reference, for each output
   path, including ``use_fast_accum``.
3. **Speed.** The bench reports FP8 against bf16 TFLOP/s, with and without the
   amax-and-cast that real training pays on every GEMM.

:class:`FP8Linear` trains with the hybrid recipe that Transformer Engine uses by default:
- the forward GEMM multiplies E4M3 activations by E4M3 weights;
- both backward GEMMs multiply E5M2 gradients by E4M3 operands;
- every operand gets a per-tensor scale from its current amax.

``_scaled_mm`` wants its second operand column-major, and every dimension a multiple
of 16.
"""

from __future__ import annotations

import torch
from torch import nn

E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
FMAX = {E4M3: 448.0, E5M2: 57344.0}


def to_fp8(x: torch.Tensor, dtype=E4M3, axis=None):
    """(fp8 tensor, fp32 scale) with x ≈ fp8 / scale. Per tensor, or per slice along
    ``axis`` (the scale then keeps that dim with size 1). Values saturate at the max."""
    amax = x.abs().amax() if axis is None else x.abs().amax(dim=axis, keepdim=True)
    amax = amax.float().clamp(min=torch.finfo(torch.float32).tiny)
    s = FMAX[dtype] / amax
    return (x.float() * s).clamp(-FMAX[dtype], FMAX[dtype]).to(dtype), s


def fp8_mm(a, sa, b, sb, out_dtype=torch.bfloat16, fast_accum=False):
    """a (M, K) fp8 times b (N, K) fp8, transposed: (a / sa) @ (b / sb)ᵀ.

    The scales may be per tensor (scalars) or row-wise: sa of shape (M, 1) and sb of
    shape (N, 1)."""
    sb_t = sb if sb.dim() == 0 else sb.reshape(1, -1)
    return torch._scaled_mm(
        a,
        b.t(),  # column-major view of (K, N)
        scale_a=(1.0 / sa).float(),
        scale_b=(1.0 / sb_t).float(),
        out_dtype=out_dtype,
        use_fast_accum=fast_accum,
    )


class _FP8Matmul(torch.autograd.Function):
    """y = x wᵀ. Forward: E4M3 × E4M3. Backward: E5M2 gradients × E4M3 operands."""

    @staticmethod
    def forward(ctx, x, w, out_dtype):
        ctx.save_for_backward(x, w)
        ctx.out_dtype = out_dtype
        xq, sx = to_fp8(x)
        wq, sw = to_fp8(w)
        return fp8_mm(xq, sx, wq, sw, out_dtype)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        gq, sg = to_fp8(g, E5M2)
        # dx = g @ w: the second operand must be (N=in, K=out) → wᵀ, contiguous
        wtq, swt = to_fp8(w.t().contiguous())
        dx = fp8_mm(gq, sg, wtq, swt, ctx.out_dtype)
        # dw = gᵀ @ x: reduction over tokens
        gtq, sgt = to_fp8(g.t().contiguous(), E5M2)
        xtq, sxt = to_fp8(x.t().contiguous())
        dw = fp8_mm(gtq, sgt, xtq, sxt, torch.float32)
        return dx.to(x.dtype), dw.to(w.dtype), None


class FP8Linear(nn.Linear):
    """``nn.Linear`` whose three GEMMs run in FP8 on the tensor cores (bias in high precision)."""

    def __init__(self, i, o, bias=True, out_dtype=torch.bfloat16, **kw):
        super().__init__(i, o, bias, **kw)
        self.out_dtype = out_dtype

    def forward(self, x):
        shp = x.shape
        y = _FP8Matmul.apply(x.reshape(-1, shp[-1]), self.weight, self.out_dtype)
        y = y.reshape(*shp[:-1], -1)
        return y + self.bias.to(y.dtype) if self.bias is not None else y


@torch.no_grad()
def accumulation_error(M, N, K, positive=False, device="cuda", seed=0):
    """Relative error of each GEMM path on the same E4M3-quantised operands.

    The reference is the exact float64 product of the E4M3 values, with the scales
    applied afterwards. Every path sees bit-identical inputs, so the error left is
    accumulation, plus output rounding for the bf16-output path."""
    g = torch.Generator(device=device).manual_seed(seed)
    a = torch.randn(M, K, device=device, generator=g)
    b = torch.randn(N, K, device=device, generator=g)
    if positive:  # sums that do not cancel: the worst case for a short accumulator
        a, b = a.abs(), b.abs()
    aq, sa = to_fp8(a)
    bq, sb = to_fp8(b)
    scale = (sa * sb).double()
    ref = (aq.double() @ bq.double().t()) / scale

    def rel(y):
        return float(((y.double() - ref).norm() / ref.norm()).item())

    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False  # a true fp32 baseline
    out = {
        "fp32 GEMM": rel((aq.float() @ bq.float().t()) / scale.float()),
        "fp8 -> fp32": rel(fp8_mm(aq, sa, bq, sb, torch.float32)),
        "fp8 -> fp32, fast accum": rel(fp8_mm(aq, sa, bq, sb, torch.float32, True)),
        "fp8 -> bf16": rel(fp8_mm(aq, sa, bq, sb, torch.bfloat16)),
    }
    torch.backends.cuda.matmul.allow_tf32 = tf32
    return out
