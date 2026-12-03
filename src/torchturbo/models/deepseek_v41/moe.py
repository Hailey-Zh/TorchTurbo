"""DSV4.1 routing and accumulation on the standard EP dispatcher."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..modules.moe.config_converter import get_base_moe_config
from ..modules.moe.experts import GroupedMLP
from ..modules.moe.moe_layer import MoEConfig, MoELayer, MoESubmodules
from ..modules.moe.module import ModuleSpec
from ..modules.moe.router import TopKRouter
from .configuration_deepseek_v41 import DeepseekV41Config
from .modeling_deepseek_v41 import DeepseekV41MoE, select_experts


class DeepseekV41Router(TopKRouter):
    """Use the checkpoint correction bias only for selection."""

    def __init__(self, config: MoEConfig, native: DeepseekV41MoE) -> None:
        super().__init__(config, layer_number=native.layer_idx)
        self.temperature = native.gate.gate_temp
        self.normalize = native.gate.norm_topk_prob
        self.scale = native.gate.route_scale

    def forward(
        self, input: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = F.linear(input.flatten(0, -2).float(), self.weight.float())
        selected, indices = select_experts(
            logits, self.expert_bias, self.topk, self.score_function,
            self.temperature, self.normalize, self.scale,
        )
        probs = torch.zeros_like(logits).scatter(1, indices, selected)
        routing_map = torch.zeros_like(logits, dtype=torch.bool).scatter(1, indices, True)
        return probs, routing_map, indices


class DeepseekV41GroupedMLP(GroupedMLP):
    """Apply route probabilities before the only rounding between FC1 and FC2."""

    def activation_func_with_probs(
        self, hidden_states: torch.Tensor, probs: torch.Tensor,
    ) -> torch.Tensor:
        gate, up = hidden_states.float().chunk(2, dim=-1)
        if self.swiglu_limit > 0:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return (F.silu(gate) * up * probs).to(hidden_states.dtype)


class DeepseekV41MoELayer(MoELayer):
    """Preserve FP32 routed-plus-shared accumulation through the standard EP exchange."""

    def forward(self, hidden_states: torch.Tensor, valid_tokens: int | None = None) -> torch.Tensor:
        tail = 0
        if valid_tokens is not None:
            tail = hidden_states.size(1) - valid_tokens
            hidden_states = hidden_states[:, :valid_tokens]
        probs, routing_map, indices = self.router(hidden_states)
        dispatcher = self.token_dispatcher
        tokens, probs = dispatcher.dispatch_preprocess(
            hidden_states, routing_map, probs, expert_indices=indices,
        )
        tokens, probs = dispatcher.token_dispatch(tokens, probs)
        tokens, counts, probs = dispatcher.dispatch_postprocess(tokens, probs)
        tokens, _ = self.experts(tokens, counts, probs)
        tokens = dispatcher.combine_preprocess(tokens)
        tokens = dispatcher.token_combine(tokens)
        routed = dispatcher.combine_postprocess(tokens.float())
        output = (routed + self.shared_experts(hidden_states)).to(hidden_states.dtype)
        return F.pad(output, (0, 0, 0, tail)) if tail else output


def replace_moe(
    original_module: DeepseekV41MoE,
    hf_config: DeepseekV41Config,
    ep_info: dict,
    **kwargs,
) -> DeepseekV41MoELayer:
    text = hf_config.text_config
    config = MoEConfig(**get_base_moe_config(
        text, ep_info["ep_size"],
        num_moe_experts=text.n_routed_experts,
        moe_router_topk_scaling_factor=text.routed_scaling_factor,
        moe_router_score_function=text.scoring_func,
        moe_router_pre_softmax=True,
        moe_router_enable_expert_bias=True,
        moe_swiglu_limit=[text.swiglu_limit] * text.num_hidden_layers,
        params_dtype=torch.float32,
    ))
    moe = DeepseekV41MoELayer(
        config=config,
        ep_group=ep_info["ep_group"],
        submodules=MoESubmodules(experts=ModuleSpec(module=DeepseekV41GroupedMLP)),
        layer_number=original_module.layer_idx,
    )
    moe.router = DeepseekV41Router(config, original_module)
    if original_module.gate.bias_vl is not None:
        moe.router.register_buffer("expert_bias_vl", original_module.gate.bias_vl.detach())
    moe.shared_experts = original_module.shared_experts
    return moe
