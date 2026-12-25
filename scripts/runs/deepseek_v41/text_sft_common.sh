#!/usr/bin/env bash
# Shared TorchTurbo settings for the DeepSeek V4.1 text SFT launchers.
set -euo pipefail

if (( $# > 1 )) || [[ -n ${1:-} && $1 != --print-command ]]; then
    echo "Usage: $0 [--print-command]" >&2
    exit 2
fi
PREVIEW=${1:-}
: "${MODEL:?Set MODEL to a DeepSeek V4.1 checkpoint}"
: "${DATASET:?Set DATASET to the framework dataset}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR for this run}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$HERE/../../../src${PYTHONPATH:+:$PYTHONPATH}"
SEQ_LEN=${SEQ_LEN:-4096}
NNODES=${NNODES:-1}
if (( NNODES > 1 )); then
    : "${NODE_RANK:?Set the node index for multi-node training}"
    : "${MASTER_ADDR:?Set the address of node zero}"
fi

DISTRIBUTED_ARGS=(
    --nnodes "$NNODES" --node_rank "${NODE_RANK:-0}"
    --nproc_per_node "${NPUS_PER_NODE:-1}"
    --master_addr "${MASTER_ADDR:-127.0.0.1}" --master_port "${MASTER_PORT:-29500}"
)
SFT_ARGS=(
    --tt_config "${TT_CONFIG:-$HERE/engine_sft.yaml}"
    --tt_enable_mtp false --tt_enable_dspark false
    --tt_sp_size "${SP_SIZE:-1}" --tt_ep_size "${EP_SIZE:-1}"
    --average_tokens_across_devices true
    --bf16 true --max_steps "${MAX_STEPS:-2}"
    --per_device_train_batch_size "${BATCH_SIZE:-1}"
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-1}"
    --learning_rate "${LEARNING_RATE:-1e-6}"
    --logging_steps 1 --eval_strategy no --report_to none
    --save_strategy steps --save_steps "${SAVE_STEPS:-100}" --output_dir "$OUTPUT_DIR"
)

if [[ -n ${DSV41_ENGRAM_HOST_OFFLOAD:-}${DSV41_INDEXER_KL_LOSS_COEFF:-}${DSV41_TRAIN_ENGRAM:-} ]]; then
    echo "Set engram_host_offload, indexer_kl_loss_coeff and train_engram in MODEL/config.json text_config." >&2
    exit 2
fi

if [[ -n ${RESUME_FROM_CHECKPOINT:-} ]]; then
    # Both Trainers build from MODEL before restoring native optimizer state.
    python - "$RESUME_FROM_CHECKPOINT" "$MODEL" <<'PY'
import re
import sys
from torchturbo.engine.checkpoint.metadata import load_metadata
from torchturbo.models.deepseek_v41 import DeepseekV41Config

metadata = load_metadata(sys.argv[1])
if metadata is None:
    raise SystemExit("Expected a native TorchTurbo checkpoint with model metadata.")
text = metadata["model_config"]["text_config"]
if text["train_engram"]:
    raise SystemExit("Cannot resume a checkpoint with trainable Engram tables.")
current = DeepseekV41Config.from_pretrained(sys.argv[2]).text_config
for key in ("engram_host_offload", "indexer_kl_loss_coeff"):
    if getattr(current, key) != text[key]:
        raise SystemExit(f"{key} conflicts with the checkpoint.")
if text["engram_host_offload"]:
    saved = DeepseekV41Config(text_config=text).text_config
    if current.engram_layout() != saved.engram_layout():
        raise SystemExit("Host Engram layout conflicts with the checkpoint.")
    digest = text.get("engram_token_map_digest", "")
    if re.fullmatch(r"v1:[0-9a-f]{64}", digest):
        from transformers import AutoTokenizer
        from torchturbo.models.deepseek_v41.engram import build_compressed_token_map, token_map_digest

        token_map, _ = build_compressed_token_map(AutoTokenizer.from_pretrained(sys.argv[2]))
        if token_map_digest(token_map) != digest:
            raise SystemExit("Engram token map mismatch between MODEL and the checkpoint.")
    else:
        print("Warning: cannot verify the Engram token map for this checkpoint.", file=sys.stderr)
PY
    SFT_ARGS+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
fi

launch_sft() {
    local cmd=(python -m torch.distributed.run "${DISTRIBUTED_ARGS[@]}" "$@" "${SFT_ARGS[@]}")
    printf '%q ' "${cmd[@]}"
    printf '\n'
    if [[ $PREVIEW != --print-command ]]; then
        exec "${cmd[@]}"
    fi
}
