"""Ascend forward-only Indexer selection with DSV4.1 candidate semantics."""

from inspect import signature
from types import ModuleType

import torch

from .configuration_deepseek_v41 import DeepseekV41TextConfig
from .modeling_deepseek_v41 import DeepseekV41Indexer
from .sequence_parallel import metadata_from_segments


def _load_indexer_ops() -> ModuleType:
    import cann_ops_transformer

    return cann_ops_transformer


def check_indexer_kernels(config: DeepseekV41TextConfig) -> None:
    if config.candidate_source_layer_id >= 0:
        blocks = config.candidate_topk_blocks
        if not 0 < blocks <= 2048 or blocks % 64:
            raise ValueError("Fused Indexer candidate_topk_blocks must be a multiple of 64 in [64, 2048].")
    master = _load_indexer_ops()
    vendor = getattr(master, "lightning_indexer_v2", None)
    entry = getattr(vendor, "lightning_indexer", None)
    if not callable(entry) or "candidate_topk_blocks" not in signature(entry).parameters:
        raise RuntimeError("DeepSeek V4.1 requires the vendor lightning_indexer_v2 wrapper.")
    if config.candidate_source_layer_id >= 0 and not callable(getattr(master, "sparse_lightning_indexer", None)):
        raise RuntimeError("DeepSeek V4.1 candidate selection requires sparse_lightning_indexer.")


def _cu(lengths: list[int], device: torch.device) -> torch.Tensor:
    return torch.tensor([0, *lengths], dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)


@torch.no_grad()
def select_indexer_blocks(
    self: DeepseekV41Indexer,
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k: torch.Tensor | None,
    candidates: torch.Tensor | None,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, None]:
    """Run the vendor ops on valid TND rows and map segment-local results back."""
    context = self.sequence_parallel
    local_width = q.size(1)
    span = context.span(local_width)
    geometry = metadata_from_segments(attention_mask)
    sample_bounds = geometry.cu_seqlens.tolist()
    ratio = self.compress_ratio
    block_bounds = geometry.compressed_kv(ratio)[0].tolist()
    if block_bounds[-1] == 0:
        return q.new_empty((1, local_width, 0), dtype=torch.long), None, None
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
    master = _load_indexer_ops()
    pool = None
    if candidates is not None and not self.is_candidate_source:
        if self.candidate_source_ratio != ratio:
            raise ValueError("Fused Indexer candidate source and consumer must use the same compression ratio.")
        selected, _ = master.sparse_lightning_indexer(
            query, key, weight, self.index_topk, candidates,
            candidate_block_size=self.candidate_block_size, **kwargs,
        )
    elif self.is_candidate_source:
        selected, _, pool, _ = master.lightning_indexer_v2.lightning_indexer(
            query, key, weight, self.index_topk,
            candidate_topk_blocks=self.candidate_topk_blocks, candidate_block_size=self.candidate_block_size,
            **kwargs,
        )
        pool = pool.contiguous()
    else:
        selected, _ = master.lightning_indexer_v2.lightning_indexer(
            query, key, weight, self.index_topk, return_value=0, **kwargs,
        )
    selected = selected.squeeze(1)
    in_range = (selected >= 0) & (selected < torch.cat(visible))
    global_picks = torch.where(in_range, selected + torch.cat(offsets), -1).long()
    out = q.new_full((q.size(1), selected.size(-1)), -1, dtype=torch.long)
    out.index_copy_(0, tokens, global_picks)
    return out[None, span].clone(), pool, None
