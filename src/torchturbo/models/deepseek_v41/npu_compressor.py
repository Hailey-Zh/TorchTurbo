"""Select the optional CANN CSA2 path for BF16 packed training."""

import os
from functools import partial

import torch

from .modeling_deepseek_v41 import DeepseekV41Compressor
from .sequence_parallel import metadata_from_segments


def select_compressor(hidden_size: int):
    """Return a CANN forward when its training shape and dependency are supported."""
    disabled = os.environ.get("TORCH_TURBO_DISABLE_V41_FUSED_COMPRESSOR", "").lower() in ("1", "true", "yes")
    if disabled or not 1024 <= hidden_size <= 10240 or hidden_size % 512:
        return None
    try:
        from cann_ops_transformer import compressor
    except (ImportError, OSError):
        return None
    return partial(compress_csa2, cann=compressor)


def compress_csa2(
    self: DeepseekV41Compressor,
    x: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    cann,
) -> torch.Tensor:
    """Emit pre-RoPE BF16 complete blocks in global packed order."""
    if self.compress_ratio != 2 or x.dtype != torch.bfloat16 or x.size(0) != 1:
        raise ValueError("Fused CSA2 compressor requires a packed BF16 row and compression ratio 2.")
    # The vendor kernel expects the validated packed prefix. Build its metadata
    # on the host, avoiding device index-selection immediately before the call.
    boundaries = metadata_from_segments(attention_mask.cpu()).cu_seqlens
    num_blocks = int((boundaries.diff() // 2).sum())
    if num_blocks == 0:
        return DeepseekV41Compressor.forward(self, x, attention_mask, position_ids)
    valid_tokens = int(boundaries[-1])
    tokens = x[0, :valid_tokens].contiguous()
    from .cann_compressor import compress_cann

    return compress_cann(
        cann, tokens, self.wkv.weight, self.wgate.weight, self.norm.weight,
        boundaries, num_blocks, self.head_dim, self.norm.variance_epsilon,
    ).unsqueeze(0)
