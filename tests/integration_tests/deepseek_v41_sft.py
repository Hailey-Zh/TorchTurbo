"""Run explicitly with pytest -k lf or -k swift in the respective CPU trainer environment."""

import json
import math
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys

import pytest

from unit_tests.adapters.deepseek_v41 import chat_tokenizer
from unit_tests.models.deepseek_v41.test_host_engram_engine import make_fixture


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("packed")
    model = root / "model"
    make_fixture(model)
    tokenizer = chat_tokenizer()
    tokenizer.add_tokens([f"word{i}" for i in range(len(tokenizer), 32)])
    tokenizer.save_pretrained(model)
    with (root / "train.jsonl").open("w") as f:
        for i in range(20):
            messages = [
                {"role": "system", "content": "system"},
                {"role": "user", "content": f"word{13 + i % 9}"},
                {"role": "assistant", "content": f"word{23 + i % 9}"},
            ]
            print(json.dumps({"messages": messages}), file=f)
    (root / "dataset_info.json").write_text(
        json.dumps(
            {
                "tiny": {
                    "file_name": "train.jsonl",
                    "formatting": "sharegpt",
                    "columns": {"messages": "messages"},
                    "tags": {
                        "role_tag": "role",
                        "content_tag": "content",
                        "user_tag": "user",
                        "assistant_tag": "assistant",
                        "system_tag": "system",
                    },
                }
            }
        )
    )
    return root


@pytest.mark.parametrize("framework", ["lf", "swift"])
@pytest.mark.parametrize("ga", [1, 2])
def test_distributed_token_count(dataset, tmp_path, framework, ga):
    launcher = Path(__file__).parents[2] / "scripts/runs/deepseek_v41" / f"{framework}_text_sft.sh"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(
        os.environ,
        MODEL=str(dataset / "model"),
        DATASET_DIR=str(dataset),
        OUTPUT_DIR=str(tmp_path),
        DATASET="tiny" if framework == "lf" else str(dataset / "train.jsonl"),
        NNODES="1",
        NODE_RANK="0",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        NPUS_PER_NODE="2",
        SP_SIZE="1",
        EP_SIZE="2",
        SEQ_LEN="32",
        MAX_STEPS="1",
        SAVE_STEPS="1",
        GRADIENT_ACCUMULATION_STEPS=str(ga),
        ACCELERATE_USE_CPU="true",
        USE_HF="1",
        GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo",
    )
    preview = subprocess.check_output(["bash", launcher, "--print-command"], env=env, text=True)
    args = shlex.split(preview)
    cmd = [sys.executable, *args[args.index("python") + 1 :]]
    assert cmd[cmd.index("--average_tokens_across_devices") + 1] == "true"
    cmd += ["--use_cpu", "true", "--max_grad_norm", "0"]
    if framework == "lf":
        cmd[cmd.index("--pure_bf16") + 1] = "false"
    else:
        cmd += ["--fp16", "false", "--dataloader_num_workers", "0"]
    run = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180, text=True)
    checkpoint = tmp_path / "checkpoint-1"
    assert run.returncode == 0, run.stdout
    for rank in range(2):
        assert (checkpoint / f"rng_state_{rank}.pth").is_file()
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    assert state["global_step"] == 1
    metrics = next(row for row in state["log_history"] if "grad_norm" in row)
    for key in ("loss", "grad_norm"):
        assert math.isfinite(metrics[key]) and metrics[key] > 0
