"""Check non-reentrant activation checkpoint input semantics with simulated transfers."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from torchturbo.engine.backends.fsdp2 import activation_checkpointing as ac


@pytest.fixture
def simulated_offload(monkeypatch):
    original = torch.Tensor.device
    move = torch.Tensor.to
    marked = set()
    offloaded = []

    def device(tensor):
        return torch.device("cuda") if id(tensor) in marked else original.__get__(tensor)

    def to(tensor, *args, **kwargs):
        target = kwargs.get("device", args[0] if args else None)
        if target in ("cpu", torch.device("cuda")):
            return tensor.clone()
        return move(tensor, *args, **kwargs)

    hooks = ac.saved_tensors_hooks

    def trace(pack, unpack):
        def traced(tensor):
            saved = pack(tensor)
            if saved.source is not None:
                offloaded.append(True)
            return saved
        return hooks(traced, unpack)

    # Device metadata differs by design in this CPU-only transfer simulation.
    monkeypatch.setattr(torch.Tensor, "device", property(device))
    monkeypatch.setattr(torch.Tensor, "to", to)
    monkeypatch.setattr(ac, "saved_tensors_hooks", trace)
    return marked, offloaded


def test_temporary_view_and_mutated_base_use_native_version_check(simulated_offload):
    marked, copies = simulated_offload
    base = torch.arange(6.0, requires_grad=True)
    value = base[::2]
    marked.add(id(value))
    with ac.offload_checkpoint_input((value,), {}):
        result = checkpoint(lambda x: x.square().sum(), value, use_reentrant=False, determinism_check="none")
    marked.remove(id(value))
    del value
    with torch.no_grad():
        base.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        result.backward()
    assert not copies


def test_simulated_copy_preserves_gradients_and_checks_other_inputs(simulated_offload):
    marked, copies = simulated_offload
    value = torch.arange(5.0, requires_grad=True)
    other = torch.arange(5.0, requires_grad=True)
    marked.add(id(value))
    with ac.offload_checkpoint_input((value, other), {}):
        result = checkpoint(lambda a, b: (a * b).sum(), value, other, use_reentrant=False, determinism_check="none")
    result.backward()
    torch.testing.assert_close(value.grad, other.detach())
    torch.testing.assert_close(other.grad, value.detach())

    with ac.offload_checkpoint_input((value, other), {}):
        result = checkpoint(lambda a, b: (a * b).sum(), value, other, use_reentrant=False, determinism_check="none")
    with torch.no_grad():
        other.add_(1)
    with pytest.raises(RuntimeError, match="modified in place"):
        result.backward()
    assert len(copies) == 2


def test_aliased_inputs_are_not_offloaded(simulated_offload):
    marked, copies = simulated_offload
    value = torch.arange(5.0, requires_grad=True)
    alias = value.view_as(value)
    marked.add(id(value))
    with ac.offload_checkpoint_input((value, alias), {}):
        result = checkpoint(lambda a, b: (a * b).sum(), value, alias, use_reentrant=False, determinism_check="none")
    result.backward()
    torch.testing.assert_close(value.grad, 2 * value.detach())
    assert not copies
