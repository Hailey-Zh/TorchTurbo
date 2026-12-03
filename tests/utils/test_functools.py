"""Tests for the single-entry tensor cache."""

import torch

from torchturbo.utils.functools import cache


def test_cache_tracks_storage_views_versions_and_keyword_arguments():
    @cache
    def combine(value, *, bias):
        return value + bias

    source = torch.arange(6)
    view = source[::2]
    bias = torch.ones_like(view)
    first = combine(view, bias=bias)
    assert combine(source[::2], bias=bias.detach()) is first

    source.detach().add_(1)
    second = combine(view, bias=bias)
    assert second is not first
    torch.testing.assert_close(second, view + bias)

    bias.add_(2)
    third = combine(view, bias=bias)
    assert third is not second
    torch.testing.assert_close(third, view + bias)

    for different_view in (source[1::2], source[:3]):
        torch.testing.assert_close(combine(different_view, bias=bias), different_view + bias)

    last = combine(view, bias=bias)
    combine.cache_clear()
    assert combine(view, bias=bias) is not last


def test_cache_skips_inference_tensor_arguments():
    @cache
    def compute(value, *, offset=0):
        return value + offset

    with torch.inference_mode():
        value = torch.tensor([2, 3])
        first = compute(value)
        value.add_(4)
        torch.testing.assert_close(compute(value), first + 4)

        regular = torch.zeros_like(value)
        second = compute(regular, offset=value)
        value.add_(2)
        torch.testing.assert_close(compute(regular, offset=value), second + 2)
