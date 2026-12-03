"""Exercise Host Engram parameter ownership through TorchTurboEngine."""

from datetime import timedelta
import sys

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from transformers import AutoModelForCausalLM

from torchturbo.engine import TorchTurboEngine
from torchturbo.engine.checkpoint.format import CheckpointFormat
from torchturbo.engine.config import EngineConfig, FreezePolicy
from torchturbo.models.deepseek_v41 import DeepseekV41Config
from torchturbo.models.deepseek_v41.host_offload_embedding import TrainableHostEmbedding

from .test_host_engram_engine import TABLE, _local, make_fixture


@pytest.mark.parametrize("freeze_table", (False, True))
def test_engine_preserves_host_engram_ownership(tmp_path, monkeypatch, freeze_table):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "gloo").as_uri(), rank=0, world_size=1,
        timeout=timedelta(seconds=30),
    )
    try:
        source = tmp_path / "source"
        make_fixture(source)
        config = DeepseekV41Config.from_pretrained(
            source,
            text_config={
                **DeepseekV41Config.from_pretrained(source).text_config.to_dict(),
                "engram_host_offload": True, "train_engram": True,
            },
        )
        with pytest.raises(NotImplementedError, match="requires the TorchTurbo Engine"):
            AutoModelForCausalLM.from_config(config)
        patterns = (TABLE, "layers.1.engram.wkv.weight") if freeze_table else ()
        engine = TorchTurboEngine(EngineConfig(freeze_policy=FreezePolicy(patterns=patterns)))
        model = engine.prepare_model(str(source), init_kwargs={"config": config})
        table = model.layers[1].engram.embed
        assert isinstance(table, TrainableHostEmbedding) and table.hf_rows_loaded
        assert table.weight.device.type == "cpu" and table.weight.dtype == torch.bfloat16
        expected = () if freeze_table else (table.weight,)
        assert model.get_externally_optimized_parameters() == expected
        dense = engine.prepare_optimizer(torch.optim.AdamW, lr=0.001, weight_decay=0.01)
        dense_ids = {id(parameter) for group in dense.param_groups for parameter in group["params"]}
        assert id(table.weight) not in dense_ids
        assert dense_ids == {
            id(parameter) for name, parameter in model.named_parameters()
            if parameter.requires_grad and name != TABLE
        }
        assert table.weight.requires_grad is not freeze_table
        assert model.layers[1].engram.wkv.weight.requires_grad is not freeze_table
        ids = torch.tensor([[4, 5, 8, 10, 12]])
        cu = torch.tensor([0, 5], dtype=torch.int32)
        batch = {
            "input_ids": ids, "labels": ids.clone(), "cu_seq_lens_q": cu, "cu_seq_lens_k": cu,
            "max_length_q": 5, "max_length_k": 5,
        }
        model.train()
        checkpoint = str(tmp_path / "checkpoint")
        if freeze_table:
            projection = model.layers[1].engram.wkv.weight
            before = (_local(table.weight), _local(projection))
            engine.compute_loss(model, batch).backward()
            assert table.weight.grad is None and projection.grad is None
            assert not table.pending_gradients
            dense.step()
            torch.testing.assert_close((_local(table.weight), _local(projection)), before, rtol=0, atol=0)
            engine.save_model(model, checkpoint, format=CheckpointFormat.NATIVE)
            engine.save_optimizer_and_scheduler(model, dense, None, checkpoint)
            engine.load_from_checkpoint(model, checkpoint)
            engine.load_optimizer_and_scheduler(model, dense, None, checkpoint)
            assert not table.weight.requires_grad and not projection.requires_grad
            assert model.get_externally_optimized_parameters() == ()
            torch.testing.assert_close((_local(table.weight), _local(projection)), before, rtol=0, atol=0)
        else:
            engine.compute_loss(model, batch).backward()
            dense.step()
            dense.zero_grad()
            engine.save_model(model, checkpoint, format=CheckpointFormat.NATIVE)
            engine.save_optimizer_and_scheduler(model, dense, None, checkpoint)
            engine.compute_loss(model, batch).backward()
            dense.step()
            dense.zero_grad()
            controller = model.get_external_gradient_controller()
            head_state = dense.dense_optimizer.state[model.head.weight]
            assert controller.states[TABLE].step_count == head_state["step"].item() == 2

            def fail_read(*args, **kwargs):
                raise OSError("simulated dense DCP read failure")

            with monkeypatch.context() as failed_load:
                failed_load.setattr(dcp, "load", fail_read)
                with pytest.raises(OSError, match="simulated dense DCP read failure"):
                    engine.load_optimizer_and_scheduler(model, dense, None, checkpoint)
            assert controller.states[TABLE].step_count == head_state["step"].item() == 2
            engine.load_from_checkpoint(model, checkpoint)
            engine.load_optimizer_and_scheduler(model, dense, None, checkpoint)
            restored = dense.dense_optimizer.state[model.head.weight]
            assert controller.states[TABLE].step_count == restored["step"].item() == 1
    finally:
        dist.destroy_process_group()
