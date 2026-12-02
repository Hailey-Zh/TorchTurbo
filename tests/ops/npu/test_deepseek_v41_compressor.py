"""CANN packed CSA2 forward/backward versus the Native compressor."""

import pytest
import torch

from torchturbo.models.deepseek_v41.configuration_deepseek_v41 import DeepseekV41TextConfig
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41Compressor
from torchturbo.models.deepseek_v41.npu_compressor import select_compressor
from torchturbo.models.deepseek_v41.packed_metadata import PackedAttentionMetadata
from torchturbo.runtime import TurboDevice, get_device_runtime


@pytest.mark.parametrize("lengths", [(9, 7, 1), (1, 1)])
def test_packed_compressor_outputs_and_gradients(lengths):
    runtime = get_device_runtime()
    if runtime.turbo_device is not TurboDevice.NPU:
        pytest.skip("CANN compressor requires the NPU runtime.")
    fused = select_compressor(1024)
    if fused is None:
        pytest.skip("CANN compressor is unavailable.")
    device = runtime.device
    torch.manual_seed(1806)
    config = DeepseekV41TextConfig(hidden_size=1024, head_dim=512, rms_norm_eps=1e-6)
    native = DeepseekV41Compressor(config, 2).to(device)
    native.init_weights(0.02)
    bounds = torch.tensor([0, *lengths], device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    geometry = PackedAttentionMetadata.from_boundaries(bounds, sum(lengths) + 2)
    x = (torch.randn(1, sum(lengths) + 2, 1024, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_()
    actual = fused(native, x, geometry.segment_ids, geometry.position_ids)
    expected = native(x, geometry.segment_ids, geometry.position_ids)
    assert actual.shape == (1, sum(length // 2 for length in lengths), 512)
    torch.testing.assert_close(actual.float(), expected.float(), atol=0.012, rtol=0.025)
    dy = torch.randn_like(actual)
    inputs = (x, native.wkv.weight, native.wgate.weight, native.norm.weight)
    for fused, reference in zip(
        torch.autograd.grad(actual, inputs, dy), torch.autograd.grad(expected, inputs, dy), strict=True,
    ):
        assert torch.isfinite(fused).all()
        rel_l2 = (fused.float() - reference.float()).norm() / reference.float().norm().clamp_min(1e-8)
        assert rel_l2 <= 0.01
