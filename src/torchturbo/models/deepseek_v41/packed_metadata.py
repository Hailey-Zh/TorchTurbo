"""Global packed attention geometry and its sequence-parallel query shards."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ...utils.flash_attn_utils import cu_seqlens_to_segment_ids
from .packing_utils import packed_compress_kv_ids_and_positions, packed_compress_mask


@dataclass(frozen=True)
class PackedQueryShard:
    token_slice: slice
    cu_seqlens: torch.Tensor
    segment_ids: torch.Tensor
    position_ids: torch.Tensor


@dataclass(frozen=True)
class PackedAttentionMetadata:
    """Forward-local metadata. Global boundaries exclude the alignment tail."""

    cu_seqlens: torch.Tensor
    segment_ids: torch.Tensor
    position_ids: torch.Tensor

    @classmethod
    def from_boundaries(cls, cu_seqlens: torch.Tensor, width: int) -> "PackedAttentionMetadata":
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2 or cu_seqlens.dtype != torch.int32:
            raise ValueError("Packed boundaries must be one-dimensional int32 with at least two entries.")
        if cu_seqlens[0] != 0 or cu_seqlens[-1] > width or torch.any(cu_seqlens[1:] <= cu_seqlens[:-1]):
            raise ValueError("Packed boundaries must increase from zero within the token row.")
        segments = cu_seqlens_to_segment_ids(cu_seqlens, width)
        tokens = torch.arange(width, device=cu_seqlens.device)
        positions = tokens - cu_seqlens[(segments - 1).clamp_min(0)]
        return cls(cu_seqlens, segments, positions.masked_fill(segments == 0, 0))

    def align_inputs_embeds(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """Pad a global [batch, tokens, hidden] tensor before Ulysses slices it."""
        batch_size, width = self.segment_ids.shape
        if inputs_embeds.ndim != 3 or inputs_embeds.size(0) != batch_size:
            raise ValueError("Packed embeddings must have shape [batch, tokens, hidden].")
        token_count = inputs_embeds.size(1)
        if not self.cu_seqlens[-1] <= token_count <= width:
            raise ValueError("Packed embeddings must cover the valid tokens and fit the global token row.")
        if token_count == width:
            return inputs_embeds
        return F.pad(inputs_embeds, (0, 0, 0, width - token_count))

    def query_shard(self, sp_size: int, sp_rank: int) -> PackedQueryShard:
        width = self.segment_ids.size(-1)
        if not 0 <= sp_rank < sp_size or width % sp_size:
            raise ValueError("Query shards require a valid SP rank and an aligned global token row.")
        local_width = width // sp_size
        start = sp_rank * local_width
        span = slice(start, start + local_width)
        local_cu = (self.cu_seqlens - start).clamp(0, local_width).unique_consecutive()
        return PackedQueryShard(
            span, local_cu, self.segment_ids[:, span], self.position_ids[:, span],
        )

    def compressed_kv(self, ratio: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return per-sample offsets and complete block IDs/positions in the global layout."""
        if ratio < 1:
            raise ValueError("The compression ratio must be positive.")
        lengths = self.cu_seqlens.diff() // ratio
        cu = F.pad(lengths.cumsum(0, dtype=self.cu_seqlens.dtype), (1, 0))
        ids, positions = packed_compress_kv_ids_and_positions(self.segment_ids, ratio, self.position_ids)
        return cu, ids, positions

    def check_compressed_indices(self, shard: PackedQueryShard, indices: torch.Tensor, ratio: int) -> None:
        """Check selected global block IDs for a query shard. -1 marks an unused slot."""
        if (
            indices.ndim != 3 or indices.shape[:2] != shard.segment_ids.shape
            or indices.device != self.segment_ids.device or indices.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Compressed indices must be integer [batch, queries, slots] on the metadata device.")
        _, block_ids, block_positions = self.compressed_kv(ratio)
        if torch.any((indices < -1) | (indices >= block_ids.size(-1))):
            raise ValueError("Compressed indices must be in range or -1.")
        if block_ids.size(-1) == 0:
            return
        selected = indices.long().clamp_min(0)
        query_count = shard.segment_ids.size(-1)
        ids = block_ids.unsqueeze(1).expand(-1, query_count, -1).gather(-1, selected)
        positions = block_positions.unsqueeze(1).expand(-1, query_count, -1).gather(-1, selected)
        invisible = packed_compress_mask(shard.segment_ids, ids, positions, ratio, shard.position_ids)
        if torch.any((indices >= 0) & (invisible | (shard.segment_ids.unsqueeze(-1) == 0))):
            raise ValueError("Compressed selection is padded, cross-sample or noncausal.")
