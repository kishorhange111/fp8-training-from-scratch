# fp8-training-from-scratch

[![CI](https://github.com/kishorhange111/fp8-training-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/kishorhange111/fp8-training-from-scratch/actions/workflows/ci.yml)

Low-precision training from scratch: the FP8 / FP6 / FP4 number formats and the scaling
recipes that make them trainable, from per-tensor FP8 to DeepSeek-V3's block scaling and
the OCP MX / NVFP4 microscaling formats of Blackwell GPUs. Everything is written in
PyTorch, and the formats are **bit-exact against PyTorch's own `float8_e4m3fn`,
`float8_e5m2` and `float8_e8m0fnu` casts**.

## Formats ([`formats.py`](src/lowp/formats.py))

One arithmetic quantiser covers every minifloat:
`q(x) = sign · round(|x| / 2^(E − m)) · 2^(E − m)` with `E = max(⌊log₂|x|⌋, 1 − bias)`.
It uses round-half-to-even (or stochastic rounding), and ⌊log₂⌋ comes from `frexp`, so
it is exact. Subnormals fall out of the clamp on E.

| format | role | largest | beyond it |
|---|---|---|---|
| E4M3 (FN) | FP8 forward, DeepSeek-V3 everywhere, MXFP8 | 448 | NaN, no infinities |
| E5M2 | FP8 gradients (the "hybrid" recipe) | 57,344 | ±inf |
| E3M2, E2M3 | MX FP6 | 28, 7.5 | saturate |
| E2M1 | MXFP4 / NVFP4 elements | 6 | saturate |
| E8M0 | MX shared scales (powers of two) | 2^127 | |

The tests compare against PyTorch on every representable value, every rounding tie and
its float32 neighbours, overflow, subnormals, ±0, ±inf, NaN and 200k random inputs. One
detail they pinned down is that PyTorch's E8M0 cast rounds to the *linearly* nearest
power of two, with ties going up, while the OCP MX spec's shared-scale rule is floor. They also caught a change in PyTorch itself: an
overflowing E4M3FN cast returns NaN in 2.12 but saturates to ±448 in 2.15. The
quantiser offers both conventions (`saturate=`), and the test checks whichever one the
installed version follows.

## Scaling recipes ([`scaling.py`](src/lowp/scaling.py))

| recipe | values per scale | scale type | reference |
|---|---|---|---|
| per-tensor, current | whole tensor | fp32 | |
| per-tensor, delayed | whole tensor | fp32, max amax of last 16 steps | Transformer Engine |
| block | 1 × 128 activations, 128 × 128 weights | fp32 | DeepSeek-V3 |
| MX | 32 along the reduction axis | E8M0 (power of two) | OCP MX v1.0 |
| NVFP4 | 16 | E4M3, under one fp32 tensor scale | NVIDIA Blackwell |

## Quantised GEMMs ([`linear.py`](src/lowp/linear.py))

Training a linear layer runs three GEMMs: forward `x Wᵀ` reduces over K, data-grad
`dy W` over N, and weight-grad `dyᵀ x` over tokens. A block scale must be constant along
the reduction axis, so each operand is **quantised separately for each GEMM, along that
GEMM's reduction axis**. W is quantised once along K and once along N, the transposed
copy that MXFP8 training keeps. Optional stochastic rounding of gradients and a random
Hadamard transform of the weight-gradient operands follow the NVFP4 training recipe. A
test checks that each GEMM uses exactly the right per-axis quantisation.

## Results: where the error goes ([`errors.py`](src/lowp/errors.py))

A byte-level GPT (4 layers, d = 128) is trained in fp32 for 300 steps on the source of
Python's standard library. For one batch, every projection's input x, weight W and output
gradient dy is captured: QKV, attention out, MLP up and MLP down in each layer, 16 in all.
Each recipe then recomputes the three GEMMs from its quantised operands. The table gives
the SQNR of the GEMM output against fp32, as the median over the 16 projections with the
worst one in brackets ([results/errors.md](results/errors.md)). 30 dB is about 3%
relative error, and each 6 dB halves it.

| recipe | forward x·Wᵀ | data grad dy·W | weight grad dyᵀ·x |
|---|---|---|---|
| bf16 | 63.6 (61.5) | 61.3 (59.1) | 59.5 (56.5) |
| fp8_tensor | 39.6 (37.1) | 33.4 (31.2) | 31.2 (28.0) |
| fp8_block | 39.7 (37.5) | 37.6 (35.3) | 35.9 (33.0) |
| mxfp8 | 37.1 (35.9) | 35.5 (33.9) | 31.9 (29.5) |
| mxfp4 | 24.0 (22.9) | 22.6 (21.6) | 17.8 (14.4) |
| mxfp4 + RHT | 24.0 (22.9) | 22.6 (21.6) | 20.8 (19.0) |
| nvfp4 | 28.3 (26.1) | 26.1 (23.9) | 22.4 (18.8) |
| nvfp4 + RHT | 28.3 (26.1) | 26.1 (23.9) | 23.8 (21.0) |

- **Gradients are the hard operand.** Their amax / rms reaches 164 in QKV and 22–33 in
  MLP-up, while activations stay between 3 and 15 and weights are Gaussian (about 5).
  So the weight-gradient GEMM, which reduces over tokens with gradients on both sides,
  is the worst for every recipe.
- **Fine-grained E4M3 beats per-tensor E5M2 on gradients.** The usual "hybrid" recipe
  gives gradients E5M2 for range. DeepSeek-V3 instead keeps E4M3's extra mantissa bit
  and gets range from 1 × 128 tiles: +4.2 dB on data-grad and +4.7 dB on weight-grad,
  at the same forward accuracy.
- **Power-of-two scales cost precision.** MXFP8 is 2.6 dB below DeepSeek-style fp32
  block scales on the forward GEMM, because flooring the scale to 2^k leaves up to one
  binade of E4M3's range unused. On gradients its 32-value blocks still beat per-tensor
  E5M2, by 2.1 dB on data-grad.
- **NVFP4 beats MXFP4 by 3.5–4.6 dB.** It uses blocks of 16 instead of 32, and E4M3
  block scales instead of powers of two.
- **The random Hadamard transform helps exactly where the tails are.** Rotating the token
  axis of both weight-gradient operands spreads outliers before quantisation. That gives
  +3.0 dB for MXFP4 (worst layer +4.6) and +1.4 dB for NVFP4, while leaving the other
  two GEMMs unchanged. The product is the same in exact arithmetic, since H is orthogonal.

## Results: training every recipe, three seeds

The same byte-level GPT (4 layers, d = 128, context 128, batch 32) trains for 2,000 steps
under each recipe. Every recipe at a given seed starts from the same initialisation and
sees the same batches, so the paired difference from fp32 isolates the arithmetic. The
runs used an NVIDIA L4 (simulated formats, so the times measure the simulator, not the
format). Full table: [results/train/summary.md](results/train/summary.md).

| recipe | val loss, mean ± sd over 3 seeds | Δ vs fp32, paired |
|---|---|---|
| fp32 | 1.3181 ± 0.0021 | |
| bf16 | 1.3158 ± 0.0023 | −0.0022 ± 0.0030 |
| fp8, per tensor | 1.3252 ± 0.0089 | +0.0072 ± 0.0067 |
| fp8, delayed scaling | 1.3249 ± 0.0032 | +0.0068 ± 0.0015 |
| fp8, 1 × 128 blocks | 1.3223 ± 0.0020 | +0.0042 ± 0.0003 |
| MXFP8 | 1.3241 ± 0.0044 | +0.0061 ± 0.0024 |
| NVFP4 | 1.3928 ± 0.0052 | +0.0747 ± 0.0033 |
| NVFP4 + RHT | 1.3780 ± 0.0029 | +0.0599 ± 0.0050 |
| NVFP4 + stochastic-rounded grads | 1.3890 ± 0.0060 | +0.0709 ± 0.0073 |
| MXFP4 | 1.4962 ± 0.0013 | +0.1782 ± 0.0031 |
| MXFP4 + RHT | 1.4530 ± 0.0139 | +0.1349 ± 0.0131 |
| MXFP4 + stochastic-rounded grads | 1.4941 ± 0.0129 | +0.1760 ± 0.0119 |

- **Every FP8 recipe costs under 0.01 nats, and block scaling is the most consistent.**
  DeepSeek-style 1 × 128 blocks pay +0.0042 with a seed-to-seed spread of 0.0003, while
  per-tensor scaling pays +0.0072 with a spread twenty times larger.
- **FP4 is where the recipe matters.** NVFP4 loses 0.075 and MXFP4 loses 0.178, which
  follows the 3.5–4.6 dB SQNR gap in the per-GEMM table.
- **The Hadamard transform recovers a fifth to a quarter of the FP4 gap**: 0.043 for MXFP4
  and 0.015 for NVFP4. Stochastic rounding of the gradients alone changes nothing
  measurable at this length; its known benefit is against bias that builds up over
  much longer runs.

## Real FP8 on tensor cores ([`hw.py`](src/lowp/hw.py), [`hwbench.py`](src/lowp/hwbench.py))

Everything above simulates the formats. `hw.py` runs FP8 GEMMs on the hardware with
`torch._scaled_mm`, and `FP8Linear` trains with the hybrid recipe (E4M3 forward, E5M2
gradients, per-tensor current scaling). On an NVIDIA L4 (Ada, sm_89), with torch 2.14
([results/hw_L4/summary.md](results/hw_L4/summary.md)):

**The simulator is exact.** The hardware E4M3 and E5M2 casts match the simulated grid on
all 5,242,880 test values, including values pushed into the subnormals, with 0
mismatches. So every SQNR above is what real FP8 hardware would produce.

**The accumulator is what differs, and `use_fast_accum` is the danger.** Every path below
multiplies the same E4M3 operands, so the error is accumulation plus output rounding,
against an exact float64 product (256 × 256 × K):

| K | fp8 → fp32 | fp8 → fp32, fast accum | fp8 → bf16 |
|---|---|---|---|
| | *Gaussian operands* | | |
| 256 | 1.4e-4 | 2.2e-4 | 1.7e-3 |
| 65,536 | 1.4e-4 | 3.7e-3 | 1.7e-3 |
| | *all-positive operands (no cancellation)* | | |
| 256 | 7.7e-4 | 2.3e-3 | 1.9e-3 |
| 4,096 | 7.6e-4 | 7.0e-2 | 1.9e-3 |
| 65,536 | 7.0e-4 | **2.8e-1** | 1.9e-3 |

The default path has a small error that does not grow with K. With fast accumulation,
the error grows with K: 17× from K = 256 to 65,536 on Gaussian inputs, and to 28% on
sums that do not cancel. That is the behaviour DeepSeek-V3 reports for Hopper's FP8
accumulator, and the reason it promotes partial sums to fp32 every 128 elements.

**FP8 GEMMs are 1.3–1.6× faster than bf16, until you count the casts** (TFLOP/s):

| M × N × K | bf16 | fp8 | fp8, fast accum | fp8 + cast, eager | fp8 + cast, compiled |
|---|---|---|---|---|---|
| 4096 × 4096 × 4096 | 83.8 | 107.1 | 115.6 | 25.8 | 92.4 |
| 8192 × 8192 × 8192 | 61.5 | 97.0 | 107.2 | 41.4 | 77.5 |
| 8192 × 3072 × 768 (MLP up) | 49.9 | 72.5 | 81.2 | 39.1 | 48.0 |
| 8192 × 768 × 3072 (MLP down) | 55.4 | 78.2 | 87.8 | 9.9 | 36.6 |

An unfused amax-and-cast of both operands reads and writes them several times, which
costs more than the GEMM saves. `torch.compile` fuses it and wins back most of the gap,
but at GPT-2-small shapes it at best matches bf16, and on the MLP-down shape it is 34% slower.

**Training at GPT-2-small shape** (85.8M parameters, d 768, 12 layers, context 512,
3,000 steps, one seed): bf16 autocast reaches validation loss 0.9050 at 47,922 tokens/s,
and FP8 on the tensor cores reaches 0.8990 at 18,093 tokens/s. The loss matches.
Speed does not, because `FP8Linear` casts six operands per layer in eager mode, plus
transposed copies for the backward GEMMs. That is the same cast overhead as in the
table, and it is why production FP8 (Transformer Engine, torchao) fuses the cast into
the preceding kernel and caches the transposed weight.

## Tests

`pytest -q` runs 35 tests. They check:
- E4M3 and E5M2 quantisation is **bit-identical to PyTorch's casts** (ties, subnormals,
  overflow to NaN / inf, ±0), and E8M0 matches `float8_e8m0fnu`;
- E2M1 / E3M2 / E2M3 round to the nearest representable value, ties go to even, and
  stochastic rounding is unbiased;
- per-tensor scaling maps amax to the format max with at most half an ulp of error;
  block and MX scales confine an outlier to its own tile;
- per-tensor E4M3 absorbs a 10⁴× outlier but collapses at 10⁶×, matching its normal
  range of 2^14.8;
- the MX floor rule can clip a block's maximum, and the ceil variant cannot;
- MX elements and NVFP4's E4M3 block scales lie on their grids;
- delayed scaling saturates when amax grows;
- each GEMM quantises along its own reduction axis;
- the Hadamard transform leaves the fp32 weight gradient unchanged;
- error orders bf16 < FP8 < NVFP4 < MXFP4, and every recipe trains a step.

```
pip install -e ".[dev]" && pytest -q
python -m lowp.errors --out results     # the table above (CPU)
python -m lowp.train --out results      # every recipe; use a GPU
python -m lowp.hwbench --out results/hw # real FP8; needs sm_89+ (L4, RTX 40xx, H100)
python -m lowp.report                   # the summary tables
```
