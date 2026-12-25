"""Run C05 forward/backward comparisons on an Ascend device."""

from datetime import timedelta
from types import MethodType
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from torchturbo.models.deepseek_v41.configuration_deepseek_v41 import DeepseekV41TextConfig
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import (
    DeepseekV41DecoderLayer,
    DeepseekV41RMSNorm,
    HcPost,
)
from torchturbo.models.deepseek_v41.npu import (
    _fused_mhc_post,
    _fused_mhc_pre,
    _fused_rms_norm,
    _fused_grouped_activation,
)
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime import TurboDevice, get_device_runtime


@pytest.fixture(autouse=True)
def npu():
    runtime = get_device_runtime()
    if runtime.turbo_device is not TurboDevice.NPU:
        pytest.skip("This test requires the NPU runtime.")
    get_or_create_ops(device_runtime=runtime)
    torch.manual_seed(1806)
    return runtime.device


def _compare(native, fused, inputs, *, outputs_tol, grads_tol):
    def run(operation):
        values = [x.detach().clone().requires_grad_() for x in inputs]
        outputs = operation(*values)
        if isinstance(outputs, torch.Tensor):
            outputs = (outputs,)
        loss = sum(
            (output.float().flatten() * torch.linspace(-0.7, 0.9, output.numel(), device=output.device)).sum()
            for output in outputs
        )
        grads = torch.autograd.grad(loss, values)
        return tuple(output.detach().cpu() for output in outputs), tuple(grad.cpu() for grad in grads)

    ref_outputs, ref_grads = run(native)
    outputs, grads = run(fused)
    for actual, expected in zip(outputs, ref_outputs, strict=True):
        torch.testing.assert_close(actual, expected, **outputs_tol)
    for actual, expected in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(actual, expected, **grads_tol)


@pytest.mark.parametrize("width", [128, 256])
def test_mhc_premix_and_post(npu, width):
    config = DeepseekV41TextConfig(
        hidden_size=width, num_hidden_layers=1, compress_ratios=[0],
        num_attention_heads=2, o_groups=1, n_routed_experts=2, n_shared_experts=1,
        moe_intermediate_size=32,
    )
    layer = DeepseekV41DecoderLayer(config, 0, False)
    residual = torch.randn(1, 7, 4, width, device=npu, dtype=torch.bfloat16) * 0.2
    fn = torch.randn(24, 4 * width, device=npu) * 0.02
    scale = torch.randn(3, device=npu) * 0.2
    bias = torch.randn(24, device=npu) * 0.2
    premix = torch.rand(1, 7, 4, device=npu)
    _compare(layer._hc_pre, lambda *args: _fused_mhc_pre(layer, *args),
             [residual, fn, scale, bias, premix],
             outputs_tol={"rtol": 1e-2, "atol": 3e-3}, grads_tol={"rtol": 3e-2, "atol": 1e-2})
    post = torch.rand(1, 7, 4, device=npu) * 0.2
    comb = torch.rand(1, 7, 4, 4, device=npu) * 0.2
    x = torch.randn(1, 7, width, device=npu, dtype=torch.bfloat16) * 0.2
    module = HcPost()
    _compare(module, lambda *args: _fused_mhc_post(module, *args), [x, residual, post, comb],
             outputs_tol={"rtol": 1e-2, "atol": 3e-3}, grads_tol={"rtol": 2e-2, "atol": 5e-3})


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rms_norm_preserves_fp32_gamma(npu, dtype):
    native = DeepseekV41RMSNorm(128, 1e-6).to(npu)
    with torch.no_grad():
        native.weight.copy_(torch.linspace(0.8, 1.2, 128, device=npu))
    x = torch.randn(2, 5, 128, device=npu, dtype=dtype)
    weight = native.weight.detach()

    def reference(x, gamma):
        norm = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + native.variance_epsilon)
        return (norm * gamma).to(x.dtype)

    def fused(x, gamma):
        from types import SimpleNamespace

        return _fused_rms_norm(SimpleNamespace(weight=gamma, variance_epsilon=native.variance_epsilon), x)

    _compare(reference, fused, [x, weight], outputs_tol={"rtol": 1e-2, "atol": 3e-3},
             grads_tol={"rtol": 2e-2, "atol": 7e-3})


def test_grouped_activation_clamps_before_silu_and_weights_before_cast(npu, monkeypatch):
    from torchturbo.models.deepseek_v41 import DeepseekV41Config
    from torchturbo.models.deepseek_v41.parallel_plan import replace_moe

    dtype = torch.bfloat16
    gate = torch.linspace(-2, 2, 256, device=npu).reshape(2, 128).to(dtype)
    up = torch.linspace(1.5, -1.5, 256, device=npu).reshape(2, 128).to(dtype)
    values = torch.cat((gate, up), dim=-1)
    probs = torch.tensor([[0.37193], [0.79479]], device=npu)
    limit = 0.7

    def reference(x, p):
        a, b = x.float().chunk(2, dim=-1)
        return (F.silu(a.clamp(max=limit)) * b.clamp(-limit, limit) * p).to(x.dtype)

    config = DeepseekV41Config(text_config={
        "hidden_size": 128, "moe_intermediate_size": 128, "n_routed_experts": 2,
        "num_experts_per_tok": 2, "num_attention_heads": 2, "o_groups": 1, "swiglu_limit": limit,
    })
    monkeypatch.setattr(dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    layer = DeepseekV41DecoderLayer(config.text_config, 0, False)
    layer.ffn = replace_moe(layer.ffn, config, {"ep_size": 1, "ep_group": None})
    layer.ffn.experts.activation_func = MethodType(_fused_grouped_activation, layer.ffn.experts)
    _compare(reference, layer.ffn.experts.activation_func_with_probs, [values, probs],
             outputs_tol={"rtol": 0, "atol": 0}, grads_tol={"rtol": 1e-3, "atol": 2e-4})
    a, b = values.float().chunk(2, dim=-1)
    rounded_early = (F.silu(a.clamp(max=limit)) * b.clamp(-limit, limit)).to(dtype)
    assert not torch.equal((rounded_early * probs).to(dtype), reference(values, probs))


def _train_policy(rank, source, enabled, result):
    from torch.distributed.tensor import DTensor

    from torchturbo.engine import TorchTurboEngine
    from torchturbo.engine.config import ActivationCheckpointingConfig, EngineConfig, OpsConfig
    from torchturbo.models.deepseek_v41 import DeepseekV41Config
    from torchturbo.ops import OpPolicy

    def local(value):
        return value.to_local() if isinstance(value, DTensor) else value

    runtime = get_device_runtime()
    torch.manual_seed(1806)
    dist.init_process_group(
        runtime.dist_backend, init_method=result.with_suffix(".pg").as_uri(),
        rank=rank, world_size=1, timeout=timedelta(seconds=120),
    )
    try:
        batch = torch.load(source / "batch.pt", map_location="cpu", weights_only=True)
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(runtime.device)
        selected = DeepseekV41Config.from_pretrained(source)
        policy = OpPolicy.NATIVE if enabled == [] else OpPolicy.AUTO
        engine = TorchTurboEngine(EngineConfig(
            ops=OpsConfig(policy=policy),
            activation_checkpointing=ActivationCheckpointingConfig(enabled=True),
        ))

        if enabled:
            # Isolate individual kernels without changing the model or its numerical reference.
            from torchturbo.ops import OpDispatcher, OpImplKind, OpRegistry, registry

            local_ops = OpRegistry()
            for spec in registry.list():
                if spec.kind is OpImplKind.NATIVE or spec.op_name in enabled:
                    local_ops.register(spec)
            dispatcher = OpDispatcher(device_runtime=runtime, registry=local_ops)
            for name in enabled:
                assert dispatcher.get_impl(name).op_spec().kind is OpImplKind.CUSTOM
            with patch("torchturbo.ops.ops._OPS", dispatcher):
                model = engine.prepare_model(str(source), init_kwargs={"config": selected})
        else:
            model = engine.prepare_model(str(source), init_kwargs={"config": selected})
        model.train()
        if enabled is None and runtime.turbo_device is TurboDevice.NPU:
            assert all(layer._hc_pre.__func__ is _fused_mhc_pre for layer in model.layers)
            assert all(layer.attn.sequence_parallel is None for layer in model.layers)
        optimizer = engine.prepare_optimizer(torch.optim.SGD, lr=0.01, weight_decay=0.0)
        weights = dict(model.named_parameters())
        names = (
            "head.weight", "layers.0.hc_ffn_fn", "layers.1.attn.compressor.wkv.weight",
            "layers.1.ffn.experts.fc1_linear.weight",
        )
        before = tuple(local(weights[name]).detach().cpu().clone() for name in names)
        loss, output = engine.compute_loss(model, batch, return_outputs=True)
        loss.backward()
        grads = tuple(local(weights[name].grad).detach().cpu() for name in names)
        optimizer.step()
        updates = tuple(local(weights[name]).detach().cpu() - old for name, old in zip(names, before, strict=True))
        torch.save((sorted(weights), output.logits.detach().cpu(), loss.detach().cpu(), grads, updates), result)
    finally:
        dist.destroy_process_group()


def _policy_result(source, enabled):
    name = "auto" if enabled is None else "-".join(enabled) or "native"
    result = source.parent / f"{name}.pt"
    # Dispatcher policy is process-wide and must be chosen before Engine initialization.
    mp.spawn(_train_policy, args=(source, enabled, result), nprocs=1)
    return torch.load(result, map_location="cpu", weights_only=True)


def test_fused_model_matches_native_training(npu, tmp_path, record_property):
    from transformers import AutoModelForCausalLM

    from torchturbo.models.deepseek_v41 import DeepseekV41Config

    config = DeepseekV41Config(text_config={
        "vocab_size": 32, "hidden_size": 128, "num_hidden_layers": 3,
        "moe_intermediate_size": 128, "num_attention_heads": 2, "head_dim": 64,
        "qk_rope_head_dim": 32, "q_lora_rank": 128, "o_lora_rank": 32, "o_groups": 1,
        "rms_norm_eps": 1e-6, "n_routed_experts": 2, "num_experts_per_tok": 2,
        "compress_ratios": [0, 2, 2], "kv_source_layer_ids": [1],
        "index_source_layer_ids": [1], "index_n_heads": 2, "index_head_dim": 32,
        "max_position_embeddings": 128,
    })
    torch.manual_seed(1806)
    reference = AutoModelForCausalLM.from_config(config)
    source = tmp_path / "source"
    reference.save_pretrained(source, max_shard_size="512KB")
    ids = torch.tensor([[4, 5, 6, 7, 8, 12, 13, 14]], dtype=torch.long)
    cu = torch.tensor([0, 5, 8], dtype=torch.int32)
    batch = {
        "input_ids": ids, "labels": ids.clone(), "cu_seq_lens_q": cu, "cu_seq_lens_k": cu,
        "max_length_q": 5, "max_length_k": 5,
    }
    torch.save(batch, source / "batch.pt")
    ops = ["rms_norm", "mhc_pre_sinkhorn_premix", "mhc_post", "swiglu"]
    baseline = _policy_result(source, [])
    failures = []
    for enabled in [[op] for op in ops] + [ops, None]:
        try:
            actual = _policy_result(source, enabled)
            assert actual[0] == baseline[0]
        except (AssertionError, mp.ProcessRaisedException, mp.ProcessExitedException) as exc:
            failures.append(f"{enabled}: {exc}")
            continue
        policy = "+".join(enabled) if enabled else "auto"
        for label, index, rtol, atol in (
            ("logits", 1, 5e-2, 1e-2), ("loss", 2, 2e-2, 1e-2),
            ("gradients", 3, 1e-1, 5e-3), ("updates", 4, 1e-1, 5e-5),
        ):
            fused, native = actual[index], baseline[index]
            if index <= 2:
                fused, native = (fused,), (native,)
            errors = []
            for i, (value, ref) in enumerate(zip(fused, native, strict=True)):
                try:
                    if index > 2:
                        assert torch.count_nonzero(ref) > 0
                    torch.testing.assert_close(value, ref, rtol=rtol, atol=atol)
                    errors.append((value.float() - ref.float()).abs().max().item())
                except AssertionError as exc:
                    failures.append(f"{policy} {label}[{i}]: {exc}")
            record_property(f"{policy}.{label}.max_abs", max(errors, default=None))
    assert not failures, "\n".join(failures)
