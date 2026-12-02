import pytest

from torchturbo.engine.config import EngineConfig, MixedPrecisionPolicy, OpsConfig
from torchturbo.models.deepseek_v41 import DeepseekV41Config, TurboDeepseekV41ForCausalLM
from torchturbo.models.deepseek_v41.npu import check_fused_ops
from torchturbo.ops import OpPolicy


@pytest.mark.parametrize("value", ["mhc_pre", ["unknown"], ["rms_norm", "rms_norm"]])
def test_fused_ops_selection_is_explicit(value):
    with pytest.raises(ValueError, match="npu_fused_ops"):
        DeepseekV41Config(text_config={"npu_fused_ops": value})


def test_fused_ops_config_roundtrip_and_native_policy(config):
    assert config.text_config.npu_fused_ops == []
    config.text_config.npu_fused_ops = ["rms_norm"]
    loaded = DeepseekV41Config.from_dict(config.to_dict())
    assert loaded.text_config.npu_fused_ops == ["rms_norm"]
    engine_config = EngineConfig(ops=OpsConfig(policy=OpPolicy.NATIVE))
    with pytest.raises(ValueError, match="policy=native"):
        with TurboDeepseekV41ForCausalLM.init_context(loaded, engine_config):
            pytest.fail("Explicit fusion must not be installed with policy=native.")


@pytest.mark.parametrize("model_op,dispatch_op", [("rms_norm", "rms_norm"), ("gated_activation", "swiglu")])
def test_conflicting_dispatcher_override_is_rejected(config, model_op, dispatch_op):
    config.text_config.npu_fused_ops = [model_op]
    engine_config = EngineConfig(ops=OpsConfig(overrides={dispatch_op: "native"}))
    with pytest.raises(ValueError, match=f"overrides.{dispatch_op}"):
        with TurboDeepseekV41ForCausalLM.init_context(config, engine_config):
            pass


def test_fused_mhc_requires_engine_bf16(config):
    config.text_config.npu_fused_ops = ["mhc_post"]
    engine_config = EngineConfig(mixed_precision=MixedPrecisionPolicy.FP32)
    with pytest.raises(ValueError, match="BF16"):
        with TurboDeepseekV41ForCausalLM.init_context(config, engine_config):
            pass


@pytest.mark.parametrize(
    "changes,error", [({"hc_mult": 2}, "hc_mult"), ({"hidden_size": 192}, "hidden_size"),
                      ({"hc_sinkhorn_iters": 10}, "hc_sinkhorn_iters")]
)
def test_mhc_rejects_unsupported_arch22_configuration_before_loading_kernels(changes, error):
    config = DeepseekV41Config(text_config={"npu_fused_ops": ["mhc_pre"], **changes})
    with pytest.raises(ValueError, match=error):
        check_fused_ops(config.text_config)


@pytest.mark.parametrize(
    "hidden_size,disabled,cann_available,expect_cann",
    [(5120, False, True, True), (128, False, True, False), (5120, True, True, False),
     (5120, False, False, False)],
)
def test_csa2_selects_cann_or_native(
    monkeypatch, hidden_size, disabled, cann_available, expect_cann,
):
    import sys
    from types import SimpleNamespace

    from torchturbo.models.deepseek_v41 import npu_compressor

    def vendor_compressor(*args, **kwargs):
        pytest.fail("Provider selection should not execute the kernel.")

    monkeypatch.setenv("TORCH_TURBO_DISABLE_V41_FUSED_COMPRESSOR", "1" if disabled else "0")
    monkeypatch.setitem(
        sys.modules, "cann_ops_transformer",
        SimpleNamespace(compressor=vendor_compressor) if cann_available else None,
    )
    selected = npu_compressor.select_compressor(hidden_size)

    if expect_cann:
        assert selected.func is npu_compressor.compress_csa2
        assert selected.keywords["cann"] is vendor_compressor
    else:
        assert selected is None
