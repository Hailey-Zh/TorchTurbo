"""TorchTurbo integration for DeepSeek V4.1 text SFT."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Iterator

import torch
from torch import nn
from transformers import AutoModelForCausalLM

from ...engine.checkpoint.distributed import collective_check, rank_zero_call
from ...engine.config import EngineConfig
from ...engine.backends.fsdp2.config import CPUOffloadMode
from ...engine.metrics.flops import BaseModelFlops
from ...logging import get_logger
from ...parallel import FSDPParallelPlan
from ...runtime import get_device_runtime
from ..base import TurboModel
from ..modules.cpu_resident import NodeSharedCPUResidentParameter
from ..registry import register_model
from ..weight_converter import BaseWeightConverter
from .configuration_deepseek_v41 import DeepseekV41Config, DeepseekV41TextConfig
from .modeling_deepseek_v41 import DeepseekV41ForCausalLM
from .packed_metadata import PackedAttentionMetadata
from .parallel_plan import get_parallel_plan

if TYPE_CHECKING:
    from ..modules.attention.ulysses import SequenceParallelInputSlicingSpec


logger = get_logger(__name__)


def _validate_sft_config(text: DeepseekV41TextConfig, engine_config: EngineConfig) -> None:
    # TODO: Support MTP/DSpark training, resume and HF export together.
    # Until then, load the backbone only and omit draft weights and ratios.
    if engine_config.mtp.enabled:
        raise NotImplementedError("DeepSeek V4.1 Native training supports the text backbone only.")
    layers = text.num_hidden_layers
    drafts = text.num_nextn_predict_layers
    count = len(text.compress_ratios)
    if count not in (layers, layers + drafts):
        raise ValueError(
            f"compress_ratios has {count} entries for {layers} decoder layers and {drafts} MTP layers. "
            "Expected one entry per decoder layer, optionally followed by one per MTP layer."
        )
    text.validate_sft_settings()
    # TopKRouter normalizes selected sigmoid/sqrtsoftplus scores, but not pre-softmax routing.
    if text.gate_temp != 1.0:
        raise ValueError("DeepSeek V4.1 training requires gate_temp=1.0.")
    if text.num_experts_per_tok > 1 and text.norm_topk_prob != (text.scoring_func != "softmax"):
        raise ValueError(f"Unsupported norm_topk_prob={text.norm_topk_prob} for {text.scoring_func} routing.")
    if text.routed_scaling_factor == 0:
        raise ValueError("DeepSeek V4.1 training requires a nonzero routed_scaling_factor.")
    moe = engine_config.moe
    if moe.aux_loss_coeff or moe.z_loss_coeff or moe.token_dispatcher != "alltoall" or moe.virtual_expert_load_balance:
        raise ValueError(
            "DeepSeek V4.1 requires alltoall without virtual experts, aux loss or z-loss. "
            f"Received {moe}."
        )
    if text.engram_host_offload:
        if not text.engram_layer_ids:
            raise ValueError("engram_host_offload requires configured Engram layers.")
        offload = engine_config.backend_config.cpu_offload
        if offload.enabled and offload.mode is CPUOffloadMode.FULL:
            raise ValueError("Frozen Host Engram is incompatible with full FSDP CPU offload.")
    logger.info_rank0(
        "DeepSeek V4.1 engram_host_offload=%s train_engram=%s indexer_kl_loss_coeff=%s",
        text.engram_host_offload, text.train_engram, text.indexer_kl_loss_coeff,
    )


class DeepseekV41WeightConverter(BaseWeightConverter):
    """Map TorchTurbo expert and router names to the flat HF checkpoint."""

    def __init__(
        self, model: TurboDeepseekV41ForCausalLM, parallel_context: dict[str, Any], model_path: str,
    ) -> None:
        super().__init__(model, parallel_context, model_path)
        # BaseWeightConverter reads expert dimensions directly from self.config.
        self.config = model.config.text_config
        if self.config.engram_host_offload:
            for layer_id in self.config.engram_layer_ids:
                name = f"layers.{layer_id}.engram.embed.weight"
                if self.get_default_hf_dtype(name) != torch.bfloat16:
                    raise ValueError(f"Frozen Engram {name} requires a BF16 checkpoint tensor.")

    def get_expert_gate_name(self) -> str:
        return "w1"

    def get_expert_up_name(self) -> str:
        return "w3"

    def get_expert_down_name(self) -> str:
        return "w2"

    def get_hf_expert_mlp_name(self) -> str:
        return "ffn"

    def get_hf_gate_bias_name(self) -> str:
        return "gate.bias"


@register_model(
    "deepseek_v41", config_cls=DeepseekV41Config, auto_class=AutoModelForCausalLM
)
class TurboDeepseekV41ForCausalLM(TurboModel, DeepseekV41ForCausalLM):
    def __init__(self, config: DeepseekV41Config) -> None:
        super().__init__(config)
        if config.text_config.engram_host_offload:
            for layer_id in config.text_config.engram_layer_ids:
                engram = self.layers[layer_id].engram
                engram.embed.weight = NodeSharedCPUResidentParameter(
                    engram.embed.weight.detach().bfloat16(), requires_grad=False,
                )

    @classmethod
    @contextmanager
    def init_context(cls, config: DeepseekV41Config, engine_config: EngineConfig) -> Iterator[None]:
        text = config.text_config
        collective_check(lambda: _validate_sft_config(text, engine_config))
        # Source checkpoints may append MTP ratios before base init strips MTP.
        if len(text.compress_ratios) != text.num_hidden_layers:
            text.compress_ratios = text.compress_ratios[:text.num_hidden_layers]
        host_layout = text.engram_layout() if text.engram_host_offload else None
        reference_kl, reference_host, reference_ratios = rank_zero_call(
            lambda: (text.indexer_kl_loss_coeff, host_layout, text.compress_ratios)
        )

        def check_settings():
            if text.indexer_kl_loss_coeff != reference_kl:
                raise ValueError("DeepSeek V4.1 requires the same indexer_kl_loss_coeff on all ranks.")
            if text.compress_ratios != reference_ratios:
                raise ValueError("DeepSeek V4.1 requires the same decoder compress_ratios on all ranks.")
            if host_layout != reference_host:
                raise ValueError("DeepSeek V4.1 requires the same Host Engram layout on all ranks.")

        collective_check(check_settings)
        if text.indexer_kl_loss_coeff:
            raise NotImplementedError("Indexer KL requires the KL training kernels.")
        if engine_config.parallel_plan is not None and engine_config.parallel_plan.sp_size != 1:
            raise NotImplementedError("DeepSeek V4.1 Native training requires SP=1.")
        ac_config = engine_config.activation_checkpointing
        if ac_config.enabled:
            cls._validate_checkpointing(ac_config.use_reentrant)
        with super().init_context(config, engine_config):
            config._attn_implementation = "eager"
            state = cls._force_config_dtype_float32(config.text_config)
            try:
                yield
            finally:
                cls._restore_config_dtype(config.text_config, state)

    @classmethod
    def get_default_parallel_plan(cls, **kwargs: Any) -> FSDPParallelPlan:
        return get_parallel_plan()

    def on_materialized(self) -> None:
        text = self.config.text_config
        if text.engram_host_offload:
            for layer_id in text.engram_layer_ids:
                if self.layers[layer_id].engram.embed.weight.shard_sizes is None:
                    raise RuntimeError("Host Engram requires its BF16 source checkpoint rows.")
            self.engram_hash.build(get_device_runtime().device)
        self._freeze_fixed_parameters()

    def get_weight_converter(
        self, parallel_context: dict[str, Any], model_path: str,
    ) -> DeepseekV41WeightConverter:
        if self.engram_hash is not None:
            self.config._name_or_path = model_path
        return DeepseekV41WeightConverter(self, parallel_context, model_path)

    def get_lm_head(self) -> nn.Module:
        return self.head

    def get_norm(self) -> nn.Module:
        return self.norm

    def get_flops_class(self) -> type[BaseModelFlops]:
        from .mfu import DeepseekV41Flops

        return DeepseekV41Flops

    def get_sequence_parallel_input_slicing_spec(self) -> SequenceParallelInputSlicingSpec:
        """Keep boundary metadata global and slice aligned token inputs."""
        spec = super().get_sequence_parallel_input_slicing_spec()
        sliced_inputs = (*spec.sliced_inputs, ("inputs_embeds", 1))
        return replace(spec, sliced_inputs=sliced_inputs)

    def on_prepare_inputs(
        self,
        inputs: dict[str, Any],
        *,
        source_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        prepared = dict(super().on_prepare_inputs(inputs, source_inputs=source_inputs))
        input_ids = prepared["input_ids"]
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Packed DeepSeek V4.1 inputs must have one token row.")
        cu_q = prepared["cu_seq_lens_q"]
        cu_k = prepared.get("cu_seq_lens_k")
        if any(
            not isinstance(cu, torch.Tensor)
            or cu.ndim != 1
            or cu.numel() < 2
            or cu.dtype != torch.int32
            for cu in (cu_q, cu_k)
        ):
            raise ValueError("Packed query/key boundaries must be one-dimensional int32 tensors.")
        if cu_q.device != cu_k.device or not torch.equal(cu_q, cu_k):
            raise ValueError("Packed text SFT requires identical query/key boundaries.")
        width = input_ids.shape[-1]
        cu_q = cu_q.to(input_ids.device)
        metadata = PackedAttentionMetadata.from_boundaries(cu_q, width)
        max_length = int(cu_q.diff().max())
        if any(prepared.get(key) != max_length for key in ("max_length_q", "max_length_k")):
            raise ValueError("Packed maximum query/key length must match the longest sample.")
        prepared["cu_seq_lens_q"] = prepared["cu_seq_lens_k"] = cu_q
        segments = metadata.segment_ids
        positions = metadata.position_ids
        provided = prepared.get("position_ids")
        if provided is None:
            prepared["position_ids"] = positions
        elif (
            provided.shape != segments.shape
            or provided.device != input_ids.device
            or not torch.equal(provided.masked_fill(segments == 0, 0), positions)
        ):
            raise ValueError("Packed text position IDs must restart at each sample boundary.")
        labels = prepared.get("labels")
        if labels is not None and labels.shape != input_ids.shape:
            raise ValueError("Packed labels must align with input_ids.")
        return prepared
