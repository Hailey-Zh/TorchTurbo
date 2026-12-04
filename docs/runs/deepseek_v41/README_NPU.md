# DeepSeek V4.1 NPU

See the [NPU Training Guide](../README_NPU.md) for dataset preparation, container setup, and common training options.

## Model Preparation

Mount a DeepSeek V4.1 Flash BF16 checkpoint in the container with its model
config, tokenizer files, and indexed safetensors shards. The example uses a
six-layer checkpoint. Set `MODEL` to its in-container path.

```bash
export MODEL=/models/DeepSeek-V4.1-Flash-6layer
```

For a frozen Host Engram run, use `text_config.engram_host_offload=true`
and `text_config.train_engram=false` in the runtime model configuration.
The BF16 embedding tables stay on the host while the Engram projections
remain trainable. With activation checkpointing enabled, each Engram is
checkpointed independently of its decoder and repeats the host lookup
during backward.

The original 40-layer checkpoint can be loaded with `--tt_enable_mtp false`.
Its three MTP layers and their weights are skipped. TorchTurbo keeps the
40 decoder compression ratios in the runtime configuration and HF export.
Keep the original checkpoint configuration and files intact.

## Training Examples

### Text SFT with LLaMA-Factory

This example uses the [Science](../README_NPU.md#science) dataset and the
shared [LLaMA-Factory entry point](../../../scripts/runs/run_lf.py). Prepare
the dataset on both nodes and register it as `science` under `dataset/`.

Use a container with CANN, `torch_npu`, LLaMA-Factory 0.9.5, and the DSV4.1
CANN compressor and packed sparse MLA training kernels. The six-layer NPU
validation used CANN 9.2.0, PyTorch 2.10.0, `torch_npu` 2.10.0.post4,
Transformers 5.6.0, and PEFT 0.18.1. Run the dependency check from the
repository root on each node.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import acl, cann_ops_transformer, torch, torch_npu; from llamafactory.train.tuner import run_exp; assert torch.npu.is_available(); assert callable(cann_ops_transformer.compressor)'
```

Run the command on both nodes with 16 NPUs per node. Set `MASTER_ADDR` to the
address of node 0 and set `NODE_RANK` to `0` or `1` on the corresponding
node. Use the same model, dataset, and shared output path on both nodes.
Leave space in the output directory for the final Hugging Face export.

The example opts in to [checkpoint input offload](../README_NPU.md#activation-checkpoint-input-offload).
Keep Decoder and Engram activations and all storage aliases read-only
until backward completes, including in any custom hooks or operators.

```bash
export OUTPUT_DIR=/path/to/shared/output/deepseek-v41-sft

torchrun --nnodes 2 --nproc_per_node 16 \
    --node_rank "${NODE_RANK:?Set NODE_RANK on this node}" \
    --master_addr "${MASTER_ADDR:?Set the address of node 0}" \
    --master_port "${MASTER_PORT:-29500}" \
    scripts/runs/run_lf.py \
    --tt_backend fsdp2 --tt_mixed_precision bf16 --tt_enable_mtp false \
    --tt_ep_size 32 --tt_sp_size 1 --tt_op_policy auto \
    --tt_ac_offload_input_to_cpu true \
    --stage sft --do_train true --finetuning_type full \
    --model_name_or_path "$MODEL" --dataset_dir dataset --dataset science \
    --template default --cutoff_len 48 --packing true --neat_packing true \
    --bf16 true --pure_bf16 true --gradient_checkpointing true \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 2 \
    --learning_rate 1e-4 --lr_scheduler_type constant --max_steps 2 \
    --eval_strategy no --logging_steps 1 --report_to none --save_strategy no \
    --output_dir "$OUTPUT_DIR"
```

The six-layer validation completed two optimizer steps on 32 NPUs with
SP1/EP32 and frozen Host Engram. The default AUTO policy used the CANN CSA2
forward and backward kernels. Size the NPU allocation separately for a full
checkpoint.

`--save_strategy no` disables periodic checkpoints. The validation skipped
the final export. The command above follows normal LLaMA-Factory behavior
and exports the final Hugging Face weights to `OUTPUT_DIR`.

### Output Head and Loss

Use the existing BF16 backbone policy and FSDP2 world-mesh sharding for
the FP32 output head. The head uses the original FP32 weights and FP32
inputs for both regular CE and chunked CE. Gradients and AdamW moments
remain FP32 and sharded. The final RMSNorm has a separate FSDP unit and
retains its default mixed-precision policy.

Use `--tt_enable_chunk_loss true` to select chunked CE. Qualify regular
and chunked CE separately when changing the sequence length,
parallel topology, or Ascend environment.

### Trainable Host Engram Recovery

If a joint AdamW update fails after writes begin, restart with a fresh
Engine, model, optimizer, and scheduler. Restore model weights, optimizer
state including sparse Engram moments, and scheduler from the last
complete checkpoint before resuming. The failed training instance keeps
the failure state across `zero_grad()` and rejects further updates and
checkpoint saves.

### CSA2 Compressor Selection

CANN CSA2 is preferred under AUTO for supported BF16 packed configurations.
Check that `DeepSeek V4.1 NPU fusions` includes `csa2_compressor` when
validating a CANN run. Under BF16 FSDP2, both routes receive the same BF16
projection weights from the forward pass. The Torch Compressor converts
those weights and activations to FP32 for its projection and pooling.
AdamW continues to update the sharded FP32 parameters.

Historical six-layer replays with identical effective BF16 weights, inputs,
and upstream gradients passed the 1% relative L2 limit against independent
Torch in six initial-weight and six controlled AdamW-update cases. The
maximum post-update error was 0.2880%. The later repository operator tests
measured a maximum of 0.2861% in four CANN kernel cases. Earlier replays
with unrounded Native FP32 weights exceeded 1%. Long-run SFT convergence
remains unverified.

To use the Torch Compressor with the other AUTO-selected fusions, set
the following on every node before running the same command.

```bash
export TORCH_TURBO_DISABLE_V41_FUSED_COMPRESSOR=1
```

Keep Indexer KL and the parallel configuration unchanged for a Compressor
comparison. This fallback can still use fused RMSNorm. The independent
Torch precision reference uses ordinary Torch operations for both
compression and normalization.

`--tt_op_policy native` skips the DSV4.1 fused plan. Use SP1 and
`text_config.indexer_kl_loss_coeff: 0` in that mode. DSV4.1 resolves its
model-local fusions only under AUTO, so CUSTOM also skips that plan.
Public `ops.overrides` apply to dispatcher-managed ops. They cannot force
the model-local CANN Compressor. Under AUTO, an alternate RMSNorm, SwiGLU,
or Sparse MLA provider override can prevent the corresponding DSV4.1 fused
route from being installed.

### Indexer KL and Full-Checkpoint Verification

Set a positive `text_config.indexer_kl_loss_coeff` only with the packed
sparse attention and Lightning Indexer fusions enabled. The CANN
`sparse_lightning_indexer_kl_loss_grad` and
`sparse_lightning_indexer_kl_loss_grad_metadata` entry points are required.
The startup check reports a missing dependency to all ranks.

Historical two-step six-layer runs exercised both CANN and Native
Compressor paths. A separate 40-layer, 64K run on 16 hosts and 256 NPUs
completed two regular-CE updates with SP16, EP64, frozen Host Engram,
and independent Engram checkpointing. It used the FP32 sharded head,
`TASK_QUEUE_ENABLE=2`, and optimizer-state CPU offload. These are
short-run results for their respective source trees. Local two-rank CPU
FSDP2 checks cover both CE paths, Head sharding and optimizer updates,
and Host Engram checkpoint recomputation. The subsequent review fixes
require their own NPU verification. Compare Engram
checkpointing and decoder input offload on matched batches and
record the minimum per-step optimizer workspace on all ranks.
