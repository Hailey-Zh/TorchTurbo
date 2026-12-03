"""Check the model-local activation input offload configuration and fallback."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

from torchturbo.engine.config import ActivationCheckpointingConfig, EngineConfig
from torchturbo.models.deepseek_v41 import DeepseekV41Config
from torchturbo.models.deepseek_v41.activation_offload import (
    _save_decoder_input_on_cpu,
    offload_decoder_residual,
)
from torchturbo.models.deepseek_v41.model import TurboDeepseekV41ForCausalLM
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM

from .test_host_engram_engine import make_fixture


def test_activation_offload_configuration_round_trip(tmp_path):
    assert DeepseekV41Config().text_config.ac_offload_input_to_cpu is False
    config = DeepseekV41Config(text_config={"ac_offload_input_to_cpu": True})
    config.save_pretrained(tmp_path)
    reloaded = DeepseekV41Config.from_pretrained(tmp_path)
    assert reloaded.text_config.ac_offload_input_to_cpu is True
    with pytest.raises(ValueError, match="must be a boolean"):
        DeepseekV41Config(text_config={"ac_offload_input_to_cpu": "false"})
    with pytest.raises(NotImplementedError, match="requires the TorchTurbo Engine"):
        DeepseekV41ForCausalLM(reloaded)
    with pytest.raises(NotImplementedError, match="requires the TorchTurbo Engine"):
        AutoModelForCausalLM.from_config(reloaded)


def test_hf_reload_with_offload_disabled(tmp_path):
    make_fixture(tmp_path)
    config = DeepseekV41Config.from_pretrained(tmp_path)
    config.text_config.ac_offload_input_to_cpu = True
    config.save_pretrained(tmp_path)

    reloaded = DeepseekV41Config.from_pretrained(tmp_path)
    reloaded.text_config.ac_offload_input_to_cpu = False
    model = AutoModelForCausalLM.from_pretrained(tmp_path, config=reloaded)
    assert model.layers[1].engram.embed.weight.shape == (67, 4)
    assert not model.config.text_config.ac_offload_input_to_cpu


@pytest.mark.parametrize(("enabled", "reentrant"), [(False, False), (True, True)])
def test_activation_offload_requires_non_reentrant_checkpointing(enabled, reentrant):
    config = DeepseekV41Config(text_config={"ac_offload_input_to_cpu": True})
    engine_config = EngineConfig(
        activation_checkpointing=ActivationCheckpointingConfig(
            enabled=enabled, use_reentrant=reentrant,
        ),
    )
    with pytest.raises(ValueError, match="requires enabled non-reentrant checkpointing"):
        with TurboDeepseekV41ForCausalLM.init_context(config, engine_config):
            pytest.fail("Unsupported activation checkpoint configuration was accepted.")


def test_activation_offload_rejects_a_decoder_missing_checkpointing():
    model = SimpleNamespace(
        config=DeepseekV41Config(text_config={"ac_offload_input_to_cpu": True}),
        layers=nn.ModuleList([nn.Identity()]),
    )
    with pytest.raises(ValueError, match="requires checkpointing every decoder layer"):
        TurboDeepseekV41ForCausalLM.on_parallelized(model, {})


@pytest.mark.parametrize("mutate_residual", [False, True])
def test_offload_hooks_reject_modified_checkpoint_inputs(mutate_residual):
    residual = torch.tensor([1.0], requires_grad=True)
    pre_mix = torch.tensor([2.0])
    with _save_decoder_input_on_cpu(id(residual)):
        output = checkpoint(torch.mul, residual, pre_mix, use_reentrant=False)
    with torch.no_grad():
        modified = residual if mutate_residual else pre_mix
        modified.add_(5)
    with pytest.raises(RuntimeError, match="checkpoint input was modified in place"):
        output.backward()


def test_cpu_residual_wrapper_preserves_checkpoint_and_gradients(monkeypatch):
    from torchturbo.models.deepseek_v41 import activation_offload

    def unexpected_hooks(*args):
        pytest.fail("CPU decoder inputs should not install offload hooks.")

    monkeypatch.setattr(activation_offload, "saved_tensors_hooks", unexpected_hooks)
    layer = nn.Linear(4, 4, bias=False)
    checkpointed = layer.forward
    calls = []

    def with_checkpoint(hidden_states):
        def body(value):
            calls.append(1)
            return checkpointed(value)

        return checkpoint(body, hidden_states, use_reentrant=False)

    layer.forward = with_checkpoint
    offload_decoder_residual(layer)
    hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4).requires_grad_()
    expected = checkpointed(hidden)
    expected_gradients = torch.autograd.grad(expected.sum(), (hidden, layer.weight))
    actual = layer(hidden)
    actual_gradients = torch.autograd.grad(actual.sum(), (hidden, layer.weight))
    assert calls == [1, 1]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_gradients, expected_gradients, rtol=0, atol=0)
