"""CPU storage for DeepSeek V4.1 decoder checkpoint residuals."""

from contextvars import ContextVar
from functools import wraps
from typing import Any, NamedTuple
from weakref import ReferenceType, ref

import torch
from torch import nn
from torch.autograd.graph import saved_tensors_hooks


engine_ac_offload = ContextVar("deepseek_v41_engine_ac_offload", default=False)


class _SavedDecoderInput(NamedTuple):
    value: torch.Tensor
    version: int
    device: torch.device
    offloaded_source: ReferenceType[torch.Tensor] | None


def _save_decoder_input_on_cpu(residual_id: int) -> saved_tensors_hooks:
    def pack(tensor: torch.Tensor) -> _SavedDecoderInput:
        if id(tensor) == residual_id:
            return _SavedDecoderInput(tensor.detach().cpu(), tensor._version, tensor.device, ref(tensor))
        return _SavedDecoderInput(tensor.detach(), tensor._version, tensor.device, None)

    def unpack(saved: _SavedDecoderInput) -> torch.Tensor:
        # Saved-tensor hooks bypass the default autograd version check.
        # Resident values share the original version counter. Offloaded
        # values retain a snapshot and only a weak reference to the source.
        source = saved.value if saved.offloaded_source is None else saved.offloaded_source()
        if source is not None and source._version != saved.version:
            raise RuntimeError("A DeepSeek V4.1 checkpoint input was modified in place after forward.")
        if saved.offloaded_source is None:
            return saved.value
        return saved.value.to(saved.device)

    return saved_tensors_hooks(pack, unpack)


def offload_decoder_residual(layer: nn.Module) -> None:
    """Wrap the existing non-reentrant checkpoint inside the decoder's FSDP unit."""
    checkpointed_forward = layer.forward

    @wraps(checkpointed_forward)
    def forward(hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if not layer.training or not torch.is_grad_enabled() or hidden_states.device.type == "cpu":
            return checkpointed_forward(hidden_states, *args, **kwargs)

        # The checkpoint saves its positional inputs before installing its
        # own hooks for intermediates. Keep only the residual's identity.
        with _save_decoder_input_on_cpu(id(hidden_states)):
            return checkpointed_forward(hidden_states, *args, **kwargs)

    layer.forward = forward
