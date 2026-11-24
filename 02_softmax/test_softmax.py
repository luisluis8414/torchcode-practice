"""Tests for task 02 (Softmax), ported from torch_judge/tasks/softmax.py in TorchCode."""

import inspect
import re

import torch

import softmax as task_module
from softmax import my_softmax


def test_basic_1d():
    x = torch.tensor([1.0, 2.0, 3.0])
    out = my_softmax(x, dim=-1)
    assert out is not None, "my_softmax returned None"
    expected = torch.softmax(x, dim=-1)
    assert torch.allclose(out, expected, atol=1e-5), f"{out} vs {expected}"


def test_2d_along_last_dim():
    x = torch.randn(4, 8)
    out = my_softmax(x, dim=-1)
    assert out is not None, "my_softmax returned None"
    expected = torch.softmax(x, dim=-1)
    assert out.shape == expected.shape, "Shape mismatch"
    assert torch.allclose(out, expected, atol=1e-5), "Values differ"
    assert torch.allclose(out.sum(dim=-1), torch.ones(4), atol=1e-5), "Rows must sum to 1"


def test_numerical_stability():
    x = torch.tensor([1000.0, 1001.0, 1002.0])
    out = my_softmax(x, dim=-1)
    assert out is not None, "my_softmax returned None"
    assert not torch.isnan(out).any(), "NaN in output, not numerically stable"
    assert not torch.isinf(out).any(), "Inf in output, not numerically stable"
    expected = torch.softmax(x, dim=-1)
    assert torch.allclose(out, expected, atol=1e-5), "Values differ on large input"


def test_no_builtin_softmax():
    """Not part of the original judge: checks the rule from the task description."""
    body = inspect.getsource(task_module.my_softmax).split("\n", 1)[1]
    body = re.sub(r'"""[\s\S]*?"""|#.*', "", body)  # ignore docstrings and comments
    for pattern in [r"softmax\s*\(", r"nn\.Softmax"]:
        assert not re.search(pattern, body), f"Built-in softmax used: {pattern}"
