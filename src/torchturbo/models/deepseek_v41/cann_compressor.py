"""CANN training kernel adapter for the contiguous CSA2 packed token stream."""

import torch

_BLOCK_SIZE = 128


def _block_table(lengths: list[int], ratio: int) -> tuple[torch.Tensor, int]:
    # Follow the PR82 CANN prefill layout. The vendor kernel needs scratch
    # pages around the initial and final complete pooling blocks.
    width = (max(lengths) + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    table = torch.zeros(len(lengths), width, dtype=torch.int32)
    next_page = 1
    capacity = table.numel()
    for segment, length in enumerate(lengths):
        read_end = min(ratio, length)
        write_start = max(length // ratio * ratio - ratio, 0)
        write_end = length
        for start, end in ((0, read_end), (write_start, write_end)):
            for column in range(start // _BLOCK_SIZE, (end - 1) // _BLOCK_SIZE + 1):
                if next_page < capacity and table[segment, column] == 0:
                    table[segment, column] = next_page
                    next_page += 1
    return table, next_page


def compress_cann(kernel, x, wkv, wgate, norm, boundaries, num_blocks, head_dim, eps):
    """Return the compact BF16 pre-RoPE latent, using the vendor autograd pair."""
    from torch_npu import npu_rms_norm

    ratio = 2
    table, num_pages = _block_table(boundaries.diff().tolist(), ratio)
    state = x.new_zeros((num_pages, _BLOCK_SIZE, 2 * head_dim), dtype=torch.float32)
    ape = x.new_zeros((ratio, head_dim), dtype=torch.float32)
    latent = kernel(
        x, wkv.to(torch.bfloat16).contiguous(), wgate.to(torch.bfloat16).contiguous(),
        state, ape, ratio, state_block_table=table.to(x.device),
        cu_seqlens=boundaries.to(x.device), seqused=None, start_pos=None, coff=1, cache_mode=1,
    )
    return npu_rms_norm(latent[:num_blocks], norm.float().contiguous(), eps)[0]
