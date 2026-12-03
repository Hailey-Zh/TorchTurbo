"""Differentiable token-summed KL over packed Indexer selections."""

from collections.abc import Collection
from types import ModuleType
from typing import TYPE_CHECKING

import torch

from ...engine.checkpoint.distributed import collective_check, rank_zero_call
from .packing_utils import PackedAttentionMetadata

if TYPE_CHECKING:
    from .configuration_deepseek_v41 import DeepseekV41TextConfig
    from .modeling_deepseek_v41 import DeepseekV41Attention


def check_indexer_kl_config(
    config: "DeepseekV41TextConfig", enabled: Collection[str],
) -> None:
    if not {"sparse_attention", "lightning_indexer"}.issubset(enabled):
        raise ValueError("Indexer KL requires the fused sparse attention and Lightning Indexer path.")
    if config.index_head_dim != 128 or config.index_topk not in (512, 1024, 2048, 4096, 8192):
        raise ValueError("CANN Indexer KL requires index_head_dim=128 and top-k in {512,1024,2048,4096,8192}.")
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


def supervised_queries(labels: torch.Tensor, segments: torch.Tensor) -> torch.Tensor:
    """Apply next-token supervision without crossing packed sample boundaries."""
    current, following = segments[:, :-1], segments[:, 1:]
    supervised = (current == following) & (following > 0) & (labels[:, 1:] != -100)
    return torch.nn.functional.pad(supervised, (0, 1), value=False)


def load_indexer_kl_kernels() -> ModuleType:
    import cann_ops_transformer as vendor

    if not all(callable(getattr(vendor, name, None)) for name in (
        "sparse_lightning_indexer_kl_loss_grad_metadata",
        "sparse_lightning_indexer_kl_loss_grad",
    )):
        raise RuntimeError("DeepSeek V4.1 requires the CANN Indexer KL grad and metadata kernels.")
    return vendor


def validate_indexer_kl_startup(
    config: "DeepseekV41TextConfig", enabled: Collection[str],
) -> None:
    """Keep all ranks on the same side of the start-of-training dependency checks."""
    reference_coefficient = rank_zero_call(lambda: config.indexer_kl_loss_coeff)

    def validate():
        config.validate_indexer_kl_coefficient()
        if config.indexer_kl_loss_coeff != reference_coefficient:
            raise ValueError("DeepSeek V4.1 requires the same indexer_kl_loss_coeff on all ranks.")
        if reference_coefficient:
            check_indexer_kl_config(config, enabled)
            load_indexer_kl_kernels()

    collective_check(validate)


class _IndexerKLSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, weights, selected, target, options, max_query, max_key):
        kernels = load_indexer_kl_kernels()
        # The kernel reads the valid prefix. Keep the target paired with its
        # selected slot while moving invalid slots to the end.
        slots = torch.arange(selected.size(-1), device=selected.device, dtype=torch.float32)
        permutation = (slots + (selected < 0) * selected.size(-1)).argsort(dim=-1)
        indices = selected.gather(-1, permutation).contiguous()
        target = target.gather(-1, permutation).float().contiguous()
        metadata = kernels.sparse_lightning_indexer_kl_loss_grad_metadata(
            query.size(1), key.size(1), query.size(-1),
            batch_size=options["cu_seqlens_q"].numel() - 1,
            max_seqlen_q=max_query, max_seqlen_k=max_key, topk=indices.size(-1), **options,
        )
        dq, dk, dw, distribution = kernels.sparse_lightning_indexer_kl_loss_grad(
            query.contiguous(), key.contiguous(), weights.contiguous(),
            indices, target, metadata=metadata, **options,
        )
        ctx.save_for_backward(dq, dk, dw)
        predicted = torch.where(target > 0, distribution.float(), 1.0).clamp_min(1e-30)
        return (torch.xlogy(target, target) - target * predicted.log()).sum()

    @staticmethod
    def backward(ctx, grad_output):
        dq, dk, dw = ctx.saved_tensors
        return dq * grad_output, dk * grad_output, dw * grad_output, None, None, None, None, None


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
    return _IndexerKLSum.apply(
        query, key, weights, selected, target.detach(), options, max_query, max_key,
    )


@torch.no_grad()
def compressed_attention_target(
    query: torch.Tensor,
    original: torch.Tensor,
    compressed: torch.Tensor,
    window_slots: torch.Tensor,
    compressed_slots: torch.Tensor,
    sinks: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Retain the joint attention mass assigned to each selected compressed slot."""
    from .modeling_deepseek_v41 import _select_kv_rows

    # Bound the temporary KV gather even when the full query shard is long.
    targets = []
    for start in range(0, query.size(1), 32):
        stop = start + 32
        q = query[:, start:stop].float()
        window = window_slots[:, start:stop]
        picks = compressed_slots[:, start:stop]
        window_rows = _select_kv_rows(original, window.clamp_min(0).long()).float()
        compressed_rows = _select_kv_rows(compressed, picks.clamp_min(0).long()).float()
        window_logits = (q @ window_rows.transpose(-1, -2)) * scale
        compressed_logits = (q @ compressed_rows.transpose(-1, -2)) * scale
        window_logits = window_logits.masked_fill(window.unsqueeze(2) < 0, -torch.inf)
        compressed_logits = compressed_logits.masked_fill(picks.unsqueeze(2) < 0, -torch.inf)
        sink = sinks.float().view(1, 1, -1, 1).expand(q.size(0), q.size(1), -1, -1)
        joint = torch.cat((window_logits, sink, compressed_logits), dim=-1).softmax(-1)
        targets.append(joint[..., -picks.size(-1):].mean(dim=2))
    return torch.cat(targets, dim=1)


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


def layer_indexer_kl_sum(
    attention: "DeepseekV41Attention",
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
    attention_query: torch.Tensor,
    original: torch.Tensor,
    compressed: torch.Tensor | None,
    window_slots: torch.Tensor,
    selected: torch.Tensor | None,
    key: torch.Tensor | None,
    metadata: PackedAttentionMetadata,
    supervised: torch.Tensor,
) -> torch.Tensor | None:
    indexer = attention.indexer
    if indexer is None:
        return None
    if key is None or compressed is None or selected is None or selected.size(-1) == 0:
        # A different DP replica may use these parameters in the same step.
        return sum(parameter.reshape(-1)[:0].float().sum() for parameter in indexer.parameters())
    # Main attention supplies the detached target. Only the Indexer
    # projections, including the source key projection, receive the KL gradient.
    with torch.no_grad():
        normalized = attention.q_norm(attention.wq_a(hidden_states))
    query, weights = indexer.project_queries(
        hidden_states.detach(), normalized, attention.inv_freq_yarn, position_ids,
    )
    target = compressed_attention_target(
        attention_query, original, compressed, window_slots, selected,
        attention.attn_sink, attention.inner_attention_ops.softmax_scale,
    )
    return packed_indexer_kl_sum(
        query, key, weights, selected, target, supervised, metadata,
        ratio=attention.compress_ratio, sp_rank=attention.sequence_parallel.rank,
    )
