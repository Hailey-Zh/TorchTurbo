"""Packed-sequence helpers for DeepSeek-V4."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.distributed import ProcessGroup

from ..modules.attention.ulysses import all_gather_sp_with_grad_reduce

from ...utils.flash_attn_utils import cu_seqlens_to_segment_ids

from ...utils.functools import cache


@cache
def _packed_compress_block_metadata(
    attention_mask: torch.Tensor,
    ratio: int,
    position_ids: torch.LongTensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build per-row metadata for complete packed compression blocks."""
    bsz, seqlen = attention_mask.shape
    capacity = seqlen // ratio
    if capacity == 0:
        empty = attention_mask.new_empty((bsz, 0))
        empty_positions = position_ids.new_empty((bsz, 0))
        empty_starts = attention_mask.new_empty((bsz, 0), dtype=torch.long)
        empty_valid = torch.empty(
            (bsz, 0), dtype=torch.bool, device=attention_mask.device
        )
        return empty, empty_positions, empty_starts, empty_valid

    token_positions = torch.arange(seqlen, device=attention_mask.device).view(1, -1)
    positive = attention_mask > 0
    segment_starts = positive & torch.cat(
        (
            torch.ones_like(positive[:, :1]),
            attention_mask[:, 1:] != attention_mask[:, :-1],
        ),
        dim=1,
    )
    segment_start_positions = torch.cummax(
        torch.where(segment_starts, token_positions, torch.zeros_like(token_positions)),
        dim=1,
    ).values
    block_end_ids = torch.cat(
        (
            attention_mask[:, ratio - 1 :],
            attention_mask.new_zeros((bsz, ratio - 1)),
        ),
        dim=1,
    )
    block_candidates = (
        positive
        & ((token_positions - segment_start_positions).remainder(ratio) == 0)
        & (block_end_ids == attention_mask)
    )

    block_slots = (block_candidates.cumsum(dim=1) - 1).clamp_(
        min=0, max=capacity - 1
    )
    block_valid = (
        attention_mask.new_zeros((bsz, capacity), dtype=torch.long)
        .scatter_add_(1, block_slots, block_candidates.long())
        .bool()
    )
    block_ids = attention_mask.new_zeros((bsz, capacity)).scatter_add_(
        1,
        block_slots,
        torch.where(block_candidates, attention_mask, 0),
    )
    block_positions = position_ids.new_zeros((bsz, capacity)).scatter_add_(
        1,
        block_slots,
        torch.where(block_candidates, position_ids, 0),
    )
    block_starts = attention_mask.new_zeros(
        (bsz, capacity), dtype=torch.long
    ).scatter_add_(
        1,
        block_slots,
        torch.where(block_candidates, token_positions, 0),
    )

    max_blocks = int(block_valid.sum(dim=1).max().item())
    return (
        block_ids[:, :max_blocks],
        block_positions[:, :max_blocks],
        block_starts[:, :max_blocks],
        block_valid[:, :max_blocks],
    )


def compress_packed_kv(
    kv: torch.Tensor,
    score: torch.Tensor,
    ape: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.LongTensor,
    ratio: int,
    head_dim: int,
    overlap: bool,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Pool all complete packed blocks without per-segment device launches."""
    block_ids, block_positions, block_starts, block_valid = (
        _packed_compress_block_metadata(attention_mask, ratio, position_ids)
    )
    num_blocks = block_ids.size(1)
    if num_blocks == 0:
        return None, block_positions

    block_offsets = torch.arange(ratio, device=kv.device).view(1, 1, -1)
    token_indices = block_starts.unsqueeze(-1) + block_offsets
    flat_indices = token_indices.flatten(1)
    block_kv = kv.gather(
        1, flat_indices.unsqueeze(-1).expand(-1, -1, kv.size(-1))
    ).view(kv.size(0), num_blocks, ratio, kv.size(-1))
    block_score = score.gather(
        1, flat_indices.unsqueeze(-1).expand(-1, -1, score.size(-1))
    ).view(score.size(0), num_blocks, ratio, score.size(-1))
    block_score = block_score + ape

    if overlap:
        same_segment = (
            block_valid[:, 1:]
            & block_valid[:, :-1]
            & (block_ids[:, 1:] == block_ids[:, :-1])
            & (block_starts[:, 1:] == block_starts[:, :-1] + ratio)
        )
        same_segment = torch.cat(
            (torch.zeros_like(block_valid[:, :1]), same_segment), dim=1
        )
        previous_kv = torch.cat(
            (
                torch.zeros_like(block_kv[:, :1, :, :head_dim]),
                block_kv[:, :-1, :, :head_dim],
            ),
            dim=1,
        )
        previous_score = torch.cat(
            (
                torch.full_like(
                    block_score[:, :1, :, :head_dim], float("-inf")
                ),
                block_score[:, :-1, :, :head_dim],
            ),
            dim=1,
        )
        previous_kv = torch.where(
            same_segment[:, :, None, None],
            previous_kv,
            torch.zeros_like(previous_kv),
        )
        previous_score = torch.where(
            same_segment[:, :, None, None],
            previous_score,
            torch.full_like(previous_score, float("-inf")),
        )
        block_kv = torch.cat((previous_kv, block_kv[..., head_dim:]), dim=2)
        block_score = torch.cat(
            (previous_score, block_score[..., head_dim:]), dim=2
        )

    valid = block_valid[:, :, None, None]
    block_kv = torch.where(valid, block_kv, 0)
    block_score = torch.where(valid, block_score, 0)
    compressed = (block_kv * block_score.softmax(dim=2)).sum(dim=2)
    return compressed * block_valid.unsqueeze(-1), block_positions


def packed_compress_kv_ids_and_positions(
    attention_mask: torch.Tensor,
    ratio: int,
    position_ids: torch.LongTensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    block_ids, block_positions, _, _ = _packed_compress_block_metadata(
        attention_mask, ratio, position_ids
    )
    return block_ids, block_positions


def packed_compress_mask(
    attention_mask: torch.Tensor,
    compress_kv_ids: torch.Tensor,
    compress_pos: torch.Tensor,
    ratio: int,
    position_ids: torch.LongTensor,
) -> torch.Tensor:
    current_ids = attention_mask.unsqueeze(-1)
    next_block_pos = ((position_ids.unsqueeze(-1) + 1) // ratio) * ratio
    return (compress_pos >= next_block_pos) | (compress_kv_ids != current_ids)


def _segment_spans(
    row: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    change = torch.nonzero(row[1:] != row[:-1]).flatten() + 1
    boundaries = torch.cat(
        [
            row.new_zeros(1, dtype=torch.long),
            change,
            row.new_tensor([row.numel()], dtype=torch.long),
        ]
    )
    starts, ends = boundaries[:-1], boundaries[1:]
    ids = row[starts]
    positive = ids > 0
    return starts[positive], ends[positive], ids[positive]


@dataclass(frozen=True)
class PackedQueryShard:
    token_slice: slice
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

    def query_shard(self, sp_size: int, sp_rank: int) -> PackedQueryShard:
        width = self.segment_ids.size(-1)
        if not 0 <= sp_rank < sp_size or width % sp_size:
            raise ValueError("Query shards require a valid SP rank and an aligned global token row.")
        local_width = width // sp_size
        start = sp_rank * local_width
        span = slice(start, start + local_width)
        return PackedQueryShard(
            span, self.segment_ids[:, span], self.position_ids[:, span],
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
