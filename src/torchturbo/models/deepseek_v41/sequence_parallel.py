"""Sequence-parallel data movement for the DSV4.1 TND path."""

from dataclasses import dataclass
from types import MethodType
from typing import Any

import torch
from torch import nn
from torch.distributed import ProcessGroup

from ..modules.attention.ulysses import all_gather_sp_with_grad_reduce
from .packed_metadata import PackedAttentionMetadata


@dataclass(frozen=True)
class SequenceParallelContext:
    group: ProcessGroup | None
    size: int
    rank: int

    def gather(self, rows: torch.Tensor) -> torch.Tensor:
        return all_gather_sp_with_grad_reduce(rows, dim=1, sp_group=self.group, sp_size=self.size)

    def span(self, local_width: int) -> slice:
        start = self.rank * local_width
        return slice(start, start + local_width)


def metadata_from_segments(segments: torch.Tensor) -> PackedAttentionMetadata:
    """Rebuild forward-local metadata from the validated packed input mask."""
    ids, lengths = torch.unique_consecutive(segments[0], return_counts=True)
    lengths = lengths[ids > 0].to(torch.int32)
    cu = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
    if lengths.numel() == 0:
        # The attention boundary accepts a physical placeholder row. Engine
        # SFT input validation still requires at least one packed sample.
        return PackedAttentionMetadata(cu, segments, torch.zeros_like(segments, dtype=torch.long))
    return PackedAttentionMetadata.from_boundaries(cu, segments.size(-1))


def install_sequence_parallel(model: nn.Module, settings: dict[str, Any]) -> None:
    """Install shared read-only SP context after the collective groups exist."""
    context = SequenceParallelContext(
        group=settings["sp_group"], size=settings["sp_size"], rank=settings["sp_rank"],
    )
    if context.size > 1 and context.group is None:
        raise ValueError("DeepSeek V4.1 sequence parallelism requires a process group.")
    model.sequence_parallel = context
    use_fused_indexer = "lightning_indexer" in model.config.text_config.npu_fused_ops
    if use_fused_indexer:
        from .lightning_indexer import select_indexer_blocks
    fused_compressor = None
    if "csa2_compressor" in model.config.text_config.npu_fused_ops:
        from .npu_compressor import select_compressor

        fused_compressor = select_compressor(model.config.text_config.hidden_size)

    for layer in model.layers:
        layer.sequence_parallel = context
        layer.attn.sequence_parallel = context
        layer.attn.pre_attention_ops.sequence_parallel = context
        if fused_compressor is not None and layer.is_kv_source and layer.attn.compress_ratio == 2:
            compressor = layer.attn.compressor
            compressor.forward = MethodType(fused_compressor, compressor)
        if layer.attn.indexer is not None:
            indexer = layer.attn.indexer
            indexer.sequence_parallel = context
            if use_fused_indexer:
                indexer._select_blocks = MethodType(select_indexer_blocks, indexer)
