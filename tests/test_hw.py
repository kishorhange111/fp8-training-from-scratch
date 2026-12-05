import pytest
import torch

from lowp.formats import E4M3 as SIM_E4M3
from lowp.formats import E5M2 as SIM_E5M2
from lowp.hw import E4M3, E5M2, FP8Linear, accumulation_error, fp8_mm, to_fp8
from lowp.scaling import tensor


def _scaled_mm_available():
    try:
        one = torch.tensor(1.0)
        a = torch.zeros(16, 16).to(E4M3)
        torch._scaled_mm(a, a.t(), scale_a=one, scale_b=one, out_dtype=torch.float32)
        return True
    except Exception:
        return False


needs_mm = pytest.mark.skipif(not _scaled_mm_available(), reason="no _scaled_mm on this device")


@pytest.mark.parametrize("hw,sim", [(E4M3, SIM_E4M3), (E5M2, SIM_E5M2)])
def test_hardware_cast_matches_the_simulated_grid_bit_for_bit(hw, sim):
    for i, scale in enumerate([1e-3, 1.0, 1e3]):
        x = torch.randn(256, 256, generator=torch.Generator().manual_seed(i)) * scale
        x[3, 7] = 1e4 * x.abs().max()  # most values pushed toward the subnormals
        q, s = to_fp8(x, hw)
        assert torch.equal(q.float() / s, tensor(x, sim))


def test_rowwise_scales_and_saturation():
    x = torch.randn(32, 64)
    q, s = to_fp8(x, E4M3, axis=1)
    assert s.shape == (32, 1)
    assert torch.allclose(q.float().abs().amax(1), torch.full((32,), 448.0))
    big = torch.tensor([[1e9, -1e9, 1.0, 0.0]])
    q, s = to_fp8(big, E4M3)
    assert q.float().abs().max() == 448.0 and torch.isfinite(q.float()).all()


@needs_mm
def test_fp8_mm_is_the_product_of_the_dequantised_operands():
    a, b = torch.randn(32, 64), torch.randn(48, 64)
    for axis in (None, 1):
        aq, sa = to_fp8(a, axis=axis)
        bq, sb = to_fp8(b, axis=axis)
        ref = (aq.float() / sa) @ (bq.float() / sb).t()
        out = fp8_mm(aq, sa, bq, sb, torch.float32)
        assert torch.allclose(out, ref, rtol=1e-5, atol=1e-5)


@needs_mm
def test_fp8_linear_tracks_the_fp32_layer_and_its_gradients():
    torch.manual_seed(0)
    lin = FP8Linear(128, 64)
    ref = torch.nn.Linear(128, 64)
    ref.load_state_dict(lin.state_dict())
    x = torch.randn(48, 128)
    x1, x2 = x.clone().requires_grad_(), x.clone().requires_grad_()
    y1, y2 = lin(x1), ref(x2)
    g = torch.randn_like(y2)
    (y1.float() * g).sum().backward()
    (y2 * g).sum().backward()
    rel = lambda u, v: float((u.float() - v).norm() / v.norm())
    assert rel(y1, y2) < 0.06  # E4M3 forward: ~3% relative error
    assert rel(x1.grad, x2.grad) < 0.12  # E5M2 gradients: one mantissa bit fewer
    assert rel(lin.weight.grad, ref.weight.grad) < 0.12


@needs_mm
def test_accumulation_error_report_on_cpu_is_tiny_for_fp32_paths():
    r = accumulation_error(32, 32, 512, device="cpu")
    assert r["fp32 GEMM"] < 1e-6 and r["fp8 -> fp32"] < 1e-5
    assert 1e-4 < r["fp8 -> bf16"] < 1e-2  # bf16 output rounding, ~2^-9
