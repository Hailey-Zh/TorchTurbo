"""Optional Ascend training kernels scoped to DeepSeek V4.1."""

import os
from collections import defaultdict
from contextlib import suppress
from types import MethodType
from typing import Any, NamedTuple

import torch
from torch import nn

from ...ops import ops
from .configuration_deepseek_v41 import DeepseekV41TextConfig
from .modeling_deepseek_v41 import (
    DeepseekV41Compressor,
    DeepseekV41Indexer,
    SequenceParallelContext,
)
from .packed_metadata import PackedAttentionMetadata


def _check_mhc_input(x: torch.Tensor) -> None:
    if x.ndim != 4 or x.size(-2) != 4 or x.size(-1) % 128:
        raise ValueError("Fused mHC requires a BSND tensor with N=4 and D divisible by 128.")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Fused mHC residual streams must use BF16 or FP16.")


def _fused_mhc_pre(self, x, fn, scale, base, premix):
    _check_mhc_input(x)
    b, s, n, d = x.shape
    if fn.shape != ((2 + n) * n, n * d) or scale.shape != (3,) or base.shape != ((2 + n) * n,):
        raise ValueError("Fused mHC received incompatible projection, scale or bias shapes.")
    if premix.shape != (b, s, n) or premix.dtype != torch.float32:
        raise ValueError("Fused mHC requires an FP32 delayed mix with shape [B,S,N].")
    hin, post, residual, pre = ops.mhc_pre_sinkhorn_premix(
        x.contiguous(), fn.float().contiguous(), scale.float().contiguous(),
        base.float().contiguous(), premix.contiguous(), self.hc.hc_split_sinkhorn.hc_eps, self.hc.norm_eps,
    )
    return hin, post, residual.reshape(b, s, n, n), pre


def _fused_mhc_post(self, x, residual, post, comb):
    _check_mhc_input(residual)
    b, s, n, d = residual.shape
    if x.shape != (b, s, d) or x.dtype != residual.dtype:
        raise ValueError("Fused mHC post requires matching [B,S,D] sublayer streams.")
    if post.shape != (b, s, n) or comb.shape != (b, s, n, n):
        raise ValueError("Fused mHC post received incompatible mixing coefficient shapes.")
    if post.dtype != torch.float32 or comb.dtype != torch.float32:
        raise ValueError("Fused mHC post requires FP32 mixing coefficients.")
    return ops.mhc_post(residual.contiguous(), comb.contiguous(), x.contiguous(), post.contiguous())


def _fused_rms_norm(self, x):
    return ops.rms_norm(x, self.weight.float(), self.variance_epsilon)


def _fused_swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    gate, up = gate.float(), up.float()
    if limit > 0:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    # Keep expert probabilities in FP32 until FC2.
    return ops.swiglu(torch.cat((gate, up), dim=-1))


def _fused_shared_activation(self, gate, up):
    return _fused_swiglu(gate, up, self.swiglu_limit)


def _fused_grouped_activation(self, hidden_states):
    gate, up = hidden_states.float().chunk(2, dim=-1)
    if hidden_states.numel() == 0:
        # Preserve both gradient paths without launching an empty NPU kernel.
        return gate * up
    return _fused_swiglu(gate, up, self.swiglu_limit)


# Packed sparse MLA

class _AttentionPart(NamedTuple):
    query: torch.Tensor
    original: torch.Tensor
    compressed: torch.Tensor | None
    indices: torch.Tensor | None
    residual: int
    query_slice: slice


def check_mla_config(config: DeepseekV41TextConfig) -> None:
    """Validate the supported DeepSeek V4.1 fused MLA configurations."""
    if config.head_dim != 512 or config.sliding_window != 128:
        raise ValueError("Fused MLA requires head_dim=512 and sliding_window=128.")
    if config.num_attention_heads not in (1, 2, 4, 8, 16, 32, 64, 128):
        raise ValueError("Fused MLA received an unsupported query head count.")
    if set(config.compress_ratios) - {0, 1, 2, 4} or config.index_topk > 8192:
        raise ValueError("Fused MLA requires ratios 0, 1, 2, or 4 and top-k at most 8192.")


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
            raise ValueError("Fused compressed MLA requires compression ratio 1, 2, or 4.")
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
            sinks.contiguous(), scale, ratio if topk else 1,
            ori_win_left=127, ori_win_right=0,
            cu_seq_lens_q=_cumulative(queries),
            cu_seq_lens_ori_kv=_cumulative(originals),
            cu_seq_lens_cmp_kv=_cumulative(blocks) if topk else None,
        )
        positions.extend(
            torch.arange(part.query_slice.start, part.query_slice.stop, device=q.device)
            for part in parts
        )
        outputs.append(_ContiguousAttentionGradient.apply(result))
    if outputs:
        output = output.index_copy(1, _pack(positions), _pack(outputs).unsqueeze(0))
    return output


# Lightning Indexer

def check_indexer_kernels(config: DeepseekV41TextConfig) -> None:
    if config.index_head_dim != 128:
        raise ValueError(f"Fused Indexer requires index_head_dim=128, got {config.index_head_dim}.")
    if config.candidate_source_layer_id >= 0:
        blocks = config.candidate_topk_blocks
        if not 0 < blocks <= 2048 or blocks % 64:
            raise ValueError("Fused Indexer candidate_topk_blocks must be a multiple of 64 in [64, 2048].")
        ops.get_impl("sparse_lightning_indexer")
    ops.get_impl("lightning_indexer_v2")


def _cu(lengths: list[int], device: torch.device) -> torch.Tensor:
    return torch.tensor([0, *lengths], dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)


@torch.no_grad()
def select_indexer_blocks(
    self: DeepseekV41Indexer,
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k: torch.Tensor | None,
    candidates: torch.Tensor | None,
    metadata: PackedAttentionMetadata,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the vendor ops on valid TND rows and map segment-local results back."""
    context = self.sequence_parallel
    local_width = q.size(1)
    span = context.span(local_width)
    sample_bounds = metadata.cu_seqlens.tolist()
    ratio = self.compress_ratio
    block_bounds = metadata.compressed_kv(ratio)[0].tolist()
    if block_bounds[-1] == 0:
        return q.new_empty((1, local_width, 0), dtype=torch.long), None
    if index_k is None or index_k.size(1) != block_bounds[-1]:
        raise ValueError("Fused Indexer expected the global complete-block key layout.")

    q = context.gather(q)
    weights = context.gather(weights)
    token_ranges = []
    token_lengths, block_lengths, residuals = [], [], []
    offsets, visible = [], []
    for sample in range(len(block_bounds) - 1):
        block_start, block_end = block_bounds[sample:sample + 2]
        if block_start == block_end:
            continue
        left, right = sample_bounds[sample:sample + 2]
        length = right - left
        token_ranges.append(torch.arange(left, right, device=q.device))
        token_lengths.append(length)
        block_lengths.append(block_end - block_start)
        residuals.append(length % ratio)
        offsets.append(torch.full((length, 1), block_start, device=q.device, dtype=torch.int32))
        visible.append(torch.arange(1, length + 1, device=q.device).div(ratio, rounding_mode="floor")[:, None])

    tokens = torch.cat(token_ranges)
    query = q[0].index_select(0, tokens).to(torch.bfloat16).contiguous()
    key = index_k[0].unsqueeze(1).to(torch.bfloat16).contiguous()
    weight = weights[0].index_select(0, tokens).float().contiguous()
    kwargs = {
        "cu_seqlens_q": _cu(token_lengths, q.device),
        "cu_seqlens_k": _cu(block_lengths, q.device),
        "cmp_residual_k": None if ratio == 1 else torch.tensor(residuals, device=q.device, dtype=torch.int32),
        "max_seqlen_q": -1, "layout_q": "TND", "layout_k": "TND", "mask_mode": 3, "cmp_ratio": ratio,
    }
    pool = None
    if candidates is not None and not self.is_candidate_source:
        if self.candidate_source_ratio != ratio:
            raise ValueError("Fused Indexer candidate source and consumer must use the same compression ratio.")
        selected = ops.sparse_lightning_indexer(
            query, key, weight, self.index_topk, candidates,
            candidate_block_size=self.candidate_block_size, **kwargs,
        )
    else:
        selected, pool = ops.lightning_indexer_v2(
            query, key, weight, self.index_topk,
            candidate_topk_blocks=self.candidate_topk_blocks if self.is_candidate_source else None,
            candidate_block_size=self.candidate_block_size, **kwargs,
        )
    selected = selected.squeeze(1)
    in_range = (selected >= 0) & (selected < torch.cat(visible))
    global_picks = torch.where(in_range, selected + torch.cat(offsets), -1).long()
    out = q.new_full((q.size(1), selected.size(-1)), -1, dtype=torch.long)
    out.index_copy_(0, tokens, global_picks)
    return out[None, span].clone(), pool


# Fused CSA2 compressor

def compress_csa2(
    self: DeepseekV41Compressor,
    x: torch.Tensor,
    metadata: PackedAttentionMetadata,
) -> torch.Tensor:
    """Emit pre-RoPE BF16 complete blocks in global packed order."""
    if self.compress_ratio != 2 or x.dtype != torch.bfloat16 or x.size(0) != 1:
        raise ValueError("Fused CSA2 compressor requires a packed BF16 row and compression ratio 2.")
    # The vendor kernel expects the validated packed prefix. Build its metadata
    # on the host, avoiding device index-selection immediately before the call.
    boundaries = metadata.cu_seqlens.cpu()
    num_blocks = int((boundaries.diff() // 2).sum())
    if num_blocks == 0:
        return DeepseekV41Compressor.forward(self, x, metadata)
    valid_tokens = int(boundaries[-1])
    tokens = x[0, :valid_tokens].contiguous()
    latent = ops.compressor(tokens, self.wkv.weight, self.wgate.weight, boundaries, num_blocks, self.head_dim)
    return ops.rms_norm(latent, self.norm.weight.float().contiguous(), self.norm.variance_epsilon).unsqueeze(0)


def check_indexer_kl_config(config: DeepseekV41TextConfig) -> None:
    if config.index_head_dim != 128 or config.index_topk not in (512, 1024, 2048, 4096, 8192):
        raise ValueError("Fused Indexer KL requires index_head_dim=128 and top-k in {512,1024,2048,4096,8192}.")
    ratios = config.compress_ratios
    index_layers = set(config.index_source_layer_ids)
    if not index_layers or any(not 0 <= layer < len(ratios) for layer in index_layers):
        raise ValueError("Indexer KL requires valid compressed index source layers.")
    key_ratio = 0
    for layer, ratio in enumerate(ratios):
        if layer in config.kv_source_layer_ids:
            key_ratio = ratio if layer in index_layers else 0
        if layer in index_layers and (ratio <= 0 or ratio != key_ratio):
            raise ValueError(f"Indexer KL layer {layer} requires an Indexer key source with ratio {ratio}.")


def indexer_kl_sum(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    selected: torch.Tensor,
    target: torch.Tensor,
    *,
    query_cu: torch.Tensor,
    key_cu: torch.Tensor,
    key_residual: torch.Tensor | None,
    ratio: int,
    max_query: int,
    max_key: int,
) -> torch.Tensor:
    """Return the KL numerator and keep the target outside the gradient graph."""
    options = {
        "cu_seqlens_q": query_cu, "cu_seqlens_k": key_cu,
        "cmp_residual_k": key_residual, "layout_q": "TND", "layout_k": "TND",
        "mask_mode": 3, "cmp_ratio": ratio,
    }
    metadata = ops.sli_kl_loss_grad_metadata(
        query.size(1), key.size(1), query.size(-1),
        batch_size=query_cu.numel() - 1, max_seqlen_q=max_query, max_seqlen_k=max_key,
        topk=selected.size(-1), **options,
    )
    return ops.sli_kl_loss(query, key, weights, selected, target, metadata=metadata, **options)


def packed_indexer_kl_sum(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    selected: torch.Tensor,
    targets: torch.Tensor,
    supervised: torch.Tensor,
    metadata: PackedAttentionMetadata,
    *,
    ratio: int,
    sp_rank: int,
) -> torch.Tensor:
    """Pack only local queries, with each sample's prefix of replicated keys."""
    sp_size = metadata.segment_ids.size(1) // query.size(1)
    shard = metadata.query_shard(sp_size, sp_rank)
    metadata.check_compressed_indices(shard, selected, ratio)
    sample_bounds = metadata.cu_seqlens.tolist()
    block_bounds = metadata.compressed_kv(ratio)[0].tolist()
    start = shard.token_slice.start
    queries, keys, weight_parts, slots, probabilities, residuals = [], [], [], [], [], []
    for sample, (begin, end) in enumerate(zip(sample_bounds[:-1], sample_bounds[1:], strict=True)):
        left = max(begin, start) - start
        right = min(end, shard.token_slice.stop) - start
        if left >= right:
            continue
        prefix = start + right - begin
        count, residual = divmod(prefix, ratio)
        if count == 0:
            continue
        block_start = block_bounds[sample]
        segment_slots = selected[0, left:right]
        queries.append(query[0, left:right])
        keys.append(key[0, block_start:block_start + count].unsqueeze(1))
        weight_parts.append(weights[0, left:right])
        slots.append(torch.where(segment_slots >= 0, segment_slots - block_start, -1).int().unsqueeze(1))
        probabilities.append((targets[0, left:right] * supervised[0, left:right, None]).unsqueeze(1))
        residuals.append(residual)
    if not queries:
        return query.reshape(-1)[:0].float().sum() + key.reshape(-1)[:0].sum() + weights.reshape(-1)[:0].sum()
    lengths_q = [item.size(0) for item in queries]
    lengths_k = [item.size(0) for item in keys]
    query_cu = query.new_tensor([0, *lengths_q], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    key_cu = query.new_tensor([0, *lengths_k], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    return indexer_kl_sum(
        torch.cat(queries).to(torch.bfloat16), torch.cat(keys).to(torch.bfloat16), torch.cat(weight_parts).float(),
        torch.cat(slots), torch.cat(probabilities), query_cu=query_cu, key_cu=key_cu,
        key_residual=query.new_tensor(residuals, dtype=torch.int32) if ratio > 1 else None,
        ratio=ratio, max_query=max(lengths_q), max_key=max(lengths_k),
    )


def install_sequence_parallel(
    model: nn.Module, settings: dict[str, Any], *, use_fused_indexer: bool, fused_rms_norm: bool,
) -> None:
    """Install shared read-only SP context after the collective groups exist."""
    context = SequenceParallelContext(
        group=settings["sp_group"], size=settings["sp_size"], rank=settings["sp_rank"],
    )
    if context.size > 1 and context.group is None:
        raise ValueError("DeepSeek V4.1 sequence parallelism requires a process group.")
    model.sequence_parallel = context
    text = model.config.text_config
    use_compressor = False
    if (
        fused_rms_norm
        and 1024 <= text.hidden_size <= 10240 and text.hidden_size % 512 == 0
        and os.environ.get("TORCH_TURBO_DISABLE_V41_FUSED_COMPRESSOR", "").lower() not in ("1", "true", "yes")
    ):
        with suppress(RuntimeError):
            ops.get_impl("compressor")
            use_compressor = True

    for layer in model.layers:
        layer.sequence_parallel = context
        layer.attn.sequence_parallel = context
        layer.attn.pre_attention_ops.sequence_parallel = context
        if use_compressor and layer.is_kv_source and layer.attn.compress_ratio == 2:
            compressor = layer.attn.compressor
            compressor.forward = MethodType(compress_csa2, compressor)
        if layer.attn.indexer is not None:
            indexer = layer.attn.indexer
            indexer.sequence_parallel = context
            if use_fused_indexer:
                indexer._select_blocks = MethodType(select_indexer_blocks, indexer)
