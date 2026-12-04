# DeepSeek V4.1 NPU

See the [NPU Training Guide](../README_NPU.md) for dataset preparation, container setup, and common training options.

## Model Preparation

Mount a DeepSeek V4.1 Flash BF16 checkpoint in the container with its model
config, tokenizer files, and indexed safetensors shards. The example uses a
six-layer checkpoint. Set `MODEL` to its in-container path.

```bash
export MODEL=/models/DeepSeek-V4.1-Flash-6layer
```

For the six-layer example, check that `text_config.engram_host_offload` is
`true` and `text_config.train_engram` is `false` in the checkpoint config.
This keeps the Engram tables frozen and places them on the host.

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

```bash
export OUTPUT_DIR=/path/to/shared/output/deepseek-v41-sft

torchrun --nnodes 2 --nproc_per_node 16 \
    --node_rank "${NODE_RANK:?Set NODE_RANK on this node}" \
    --master_addr "${MASTER_ADDR:?Set the address of node 0}" \
    --master_port "${MASTER_PORT:-29500}" \
    scripts/runs/run_lf.py \
    --tt_backend fsdp2 --tt_mixed_precision bf16 \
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

### CSA2 Compressor Selection

CANN CSA2 is preferred under AUTO for supported BF16 packed configurations.
Check that `DeepSeek V4.1 NPU fusions` includes `csa2_compressor` when
validating a CANN run. Under BF16 FSDP2, both routes receive the same BF16
projection weights from the forward pass. The Torch Compressor converts
those weights and activations to FP32 for its projection and pooling.
AdamW continues to update the sharded FP32 parameters.

With identical effective BF16 weights, inputs, and upstream gradients,
the CANN Compressor passed the 1% relative L2 limit against independent
Torch in all six initial-weight and all six controlled AdamW-update cases.
The maximum error after the update was 0.2880%. Earlier replays comparing
CANN's BF16 weights with unrounded Native FP32 weights exceeded 1%.
Long-run SFT convergence remains unverified.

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
