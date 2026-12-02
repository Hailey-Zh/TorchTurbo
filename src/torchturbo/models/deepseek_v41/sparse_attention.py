"""DeepSeek V4.1 packed TND layout for the existing CANN MLA provider."""

from collections import defaultdict
from importlib.metadata import entry_points
from typing import NamedTuple

import torch

from ...engine.config import MixedPrecisionPolicy
from ...ops import ops
from .configuration_deepseek_v41 import DeepseekV41TextConfig
from .packed_metadata import PackedAttentionMetadata


class _AttentionPart(NamedTuple):
    query: torch.Tensor
    original: torch.Tensor
    compressed: torch.Tensor | None
    indices: torch.Tensor | None
    residual: int
    query_slice: slice


def check_mla_kernels() -> None:
    """Require the DeepSeek forward and grad wheels, including metadata."""
    import cann_ops_transformer

    vendor_entry_points = entry_points(group="cann_ops_transformer.ops")
    for name, wheel in (
        ("sparse_flash_mla", "cann_ops_transformer_dsv41_smla"),
        ("sparse_flash_mla_grad", "cann_ops_transformer_dsv41_smlag"),
    ):
        if not any(ep.name == name and ep.value.startswith(wheel) for ep in vendor_entry_points):
            raise RuntimeError(f"DeepSeek V4.1 requires the {wheel} vendor wheel.")
        if not all(callable(getattr(cann_ops_transformer, op, None)) for op in (name, f"{name}_metadata")):
            raise RuntimeError(f"DeepSeek V4.1 requires {name} and its metadata kernel.")


def check_mla_config(config: DeepseekV41TextConfig, precision: MixedPrecisionPolicy) -> None:
    """Validate the existing CANN TND provider's DSV4.1 discrete choices."""
    if precision is not MixedPrecisionPolicy.BF16:
        raise ValueError("Fused DeepSeek V4.1 MLA requires BF16 Engine mixed precision.")
    if config.head_dim != 512 or config.sliding_window != 128:
        raise ValueError("Fused MLA requires head_dim=512 and sliding_window=128.")
    if config.num_attention_heads not in (1, 2, 4, 8, 16, 32, 64, 128):
        raise ValueError("Fused MLA received an unsupported query head count.")
    if set(config.compress_ratios) - {0, 1, 2, 4} or config.index_topk > 8192:
        raise ValueError("Fused MLA requires ratios 0, 1, 2, or 4 and top-k at most 8192.")
    check_mla_kernels()


def _cumulative(parts: list[torch.Tensor]) -> torch.Tensor:
    lengths = parts[0].new_tensor([0, *(part.size(0) for part in parts)], dtype=torch.int32)
    return lengths.cumsum(0, dtype=torch.int32)


def _pack(parts: list[torch.Tensor]) -> torch.Tensor:
    return parts[0] if len(parts) == 1 else torch.cat(parts)


class _ContiguousAttentionGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value

    @staticmethod
    def backward(ctx, grad):
        return grad.contiguous()


def packed_sparse_attention(
    q: torch.Tensor,
    original: torch.Tensor,
    compressed: torch.Tensor | None,
    indices: torch.Tensor | None,
    sinks: torch.Tensor,
    scale: float,
    ratio: int,
    metadata: PackedAttentionMetadata,
    sp_rank: int,
) -> torch.Tensor:
    """Run local Q against global original and replicated compressed KV.

    Original KV prefixes and compressed indices are relative to each sample
    in the kernel. The caller retains ownership of sequence collectives.
    """
    sp_size = original.size(1) // q.size(1)
    shard = metadata.query_shard(sp_size, sp_rank)
    if original.shape[:2] != metadata.segment_ids.shape or q.shape[:2] != shard.segment_ids.shape:
        raise ValueError("TND Q and original KV must match the local and global packed widths.")
    has_compressed = compressed is not None and indices is not None and indices.size(-1) > 0
    if has_compressed:
        if ratio not in (1, 2, 4):
            raise ValueError("CANN compressed MLA requires compression ratio 1, 2, or 4.")
        metadata.check_compressed_indices(shard, indices, ratio)
        compressed_cu = metadata.compressed_kv(ratio)[0].tolist()
        if compressed.size(1) != compressed_cu[-1]:
            raise ValueError("Compressed KV must match the global complete-block layout.")
    # Preserve gradient participation even when the local shard has no query
    # or a batch has no visible compressed blocks.
    output = q * 0 + original.reshape(-1)[:0].sum() + sinks[:0].sum()
    if compressed is not None:
        output = output + compressed.reshape(-1)[:0].sum()

    groups: dict[int, list[_AttentionPart]] = defaultdict(list)
    irregular_parts: list[tuple[int, list[_AttentionPart]]] = []
    start = shard.token_slice.start
    cu = metadata.cu_seqlens.tolist()
    for sample, (begin, end) in enumerate(zip(cu[:-1], cu[1:], strict=True)):
        left = max(begin, start) - start
        right = min(end, shard.token_slice.stop) - start
        if left >= right:
            continue
        if not has_compressed:
            groups[0].append(_AttentionPart(
                q[0, left:right], original[0, begin : start + right].unsqueeze(1),
                None, None, 0, slice(left, right),
            ))
            continue

        block_start, block_end = compressed_cu[sample : sample + 2]
        # Pack irregular selections into groups with the same number of
        # selected blocks. Keep the normal causal-prefix progression fused.
        selected = indices[0, left:right]
        valid = selected >= 0
        counts = valid.sum(-1)
        relative = torch.where(valid, selected - block_start, block_end - block_start)
        relative = relative.to(torch.int32).sort(dim=-1).values
        visible = ((shard.position_ids[0, left:right] + 1) // ratio).clamp_max(selected.size(-1))
        chunks = [(0, right - left, selected.size(-1))]
        irregular = not torch.equal(counts, visible)
        if int(visible[-1]) == 0:
            chunks = [(0, right - left, 0)]
        elif irregular:
            count_list = counts.tolist()
            chunks = []
            chunk_start = 0
            for stop in range(1, len(count_list) + 1):
                if stop == len(count_list) or count_list[stop] != count_list[chunk_start]:
                    chunks.append((chunk_start, stop, count_list[chunk_start]))
                    chunk_start = stop

        for chunk_start, stop, topk in chunks:
            chunk_left = left + chunk_start
            chunk_right = left + stop
            prefix = start + chunk_right - begin
            blocks = compressed[0, block_start : block_start + prefix // ratio].unsqueeze(1) if topk else None
            picks = relative[chunk_start:stop, :topk].unsqueeze(1) if topk else None
            if picks is not None:
                picks = picks.masked_fill(picks >= block_end - block_start, -1)
            part = _AttentionPart(
                q[0, chunk_left:chunk_right], original[0, begin : start + chunk_right].unsqueeze(1),
                blocks, picks, prefix % ratio if topk else 0, slice(chunk_left, chunk_right),
            )
            if irregular:
                # Prefixes of one sample overlap. Keep a view per call so
                # varying top-k does not copy O(tokens**2) KV into autograd.
                irregular_parts.append((topk, [part]))
            else:
                groups[topk].append(part)

    outputs, positions = [], []
    for topk, parts in [*groups.items(), *irregular_parts]:
        queries = [part.query for part in parts]
        originals = [part.original for part in parts]
        blocks = [part.compressed for part in parts] if topk else []
        result = ops.sparse_flash_mla(
            _pack(queries), _pack(originals), _pack(blocks) if topk else None,
            _pack([part.indices for part in parts]) if topk else None,
            q.new_tensor([part.residual for part in parts], dtype=torch.int32) if topk else None,
            sinks.contiguous(), scale, ratio if topk else 1, 127, 0,
            cu_seq_lens_q=_cumulative(queries),
            cu_seq_lens_ori_kv=_cumulative(originals),
            cu_seq_lens_cmp_kv=_cumulative(blocks) if topk else None,
            impl="npu_sparse_flash_mla",
        )
        positions.extend(
            torch.arange(part.query_slice.start, part.query_slice.stop, device=q.device)
            for part in parts
        )
        outputs.append(_ContiguousAttentionGradient.apply(result))
    if outputs:
        output = output.index_copy(1, _pack(positions), _pack(outputs).unsqueeze(0))
    return output
