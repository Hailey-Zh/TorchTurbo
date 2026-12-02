"""CSA2 CANN forward and backward against a per-sample FP32 oracle."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41Compressor
from torchturbo.models.deepseek_v41.npu_compressor import compress_csa2


@pytest.mark.parametrize("lengths", [(1, 17, 130, 257), (1023, 1, 1026), (1, 1)])
def test_cann_csa2_matches_packed_fp32_reference(lengths):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("CSA2 CANN test requires an NPU")
    vendor = pytest.importorskip("cann_ops_transformer")

    device = torch.device("npu")
    torch.manual_seed(8097)
    config = SimpleNamespace(
        hidden_size=5120, head_dim=512, qk_rope_head_dim=64, rms_norm_eps=1e-6,
    )
    model = DeepseekV41Compressor(config, compress_ratio=2)
    model.init_weights(0.02)
    model.to(device)
    reference_model = deepcopy(model)
    tokens = sum(lengths)
    x = torch.randn(1, tokens + 3, config.hidden_size, device=device).bfloat16().requires_grad_()
    reference_x = x.detach().clone().requires_grad_()
    mask = torch.tensor(
        [[segment for segment, length in enumerate(lengths, 1) for _ in range(length)] + [0] * 3],
        device=device,
    )
    positions = torch.tensor(
        [[position for length in lengths for position in range(length)] + [0] * 3],
        device=device,
    )

    expected_parts = []
    offset = 0
    for length in lengths:
        stop = offset + length // 2 * 2
        rows = reference_x[0, offset:stop]
        # Match Native's separate cast for each projection and its input-gradient rounding.
        values = F.linear(rows.float(), reference_model.wkv.weight).reshape(-1, 2, config.head_dim)
        scores = F.linear(rows.float(), reference_model.wgate.weight).reshape_as(values)
        expected_parts.append((values * scores.softmax(dim=1)).sum(dim=1))
        offset += length
    pooled = torch.cat(expected_parts).to(x.dtype).float()
    inverse_rms = (pooled.square().mean(dim=-1, keepdim=True) + config.rms_norm_eps).rsqrt()
    expected = (pooled * inverse_rms * reference_model.norm.weight).to(x.dtype).unsqueeze(0)

    actual = compress_csa2(model, x, mask, positions, cann=vendor.compressor)
    assert actual.shape == expected.shape == (1, sum(length // 2 for length in lengths), config.head_dim)
    assert actual.dtype == torch.bfloat16
    upstream = torch.randn_like(expected)
    actual.backward(upstream)
    expected.backward(upstream)

    checks = {
        "output": (actual, expected),
        "input": (x.grad, reference_x.grad),
        "wkv": (model.wkv.weight.grad, reference_model.wkv.weight.grad),
        "wgate": (model.wgate.weight.grad, reference_model.wgate.weight.grad),
        "norm": (model.norm.weight.grad, reference_model.norm.weight.grad),
    }
    for name, (value, target) in checks.items():
        value, target = value.detach().float().cpu(), target.detach().float().cpu()
        assert torch.isfinite(value).all(), name
        relative_error = (value - target).norm() / target.norm().clamp_min(1e-12)
        assert relative_error.item() <= 0.01, f"{name}: relative L2 error {relative_error.item()}"
    assert x.grad[0, tokens:].count_nonzero().item() == 0
