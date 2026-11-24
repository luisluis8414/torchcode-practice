"""Tests for task 19 (GELU), ported from torch_judge/tasks/gelu.py in TorchCode."""

import inspect
import re

import torch

import gelu as task_module
from gelu import my_gelu


def test_matches_f_gelu():
    torch.manual_seed(0)
    x = torch.randn(4, 8)
    out = my_gelu(x)
    assert out is not None, "my_gelu returned None"
    ref = torch.nn.functional.gelu(x)
    assert torch.allclose(out, ref, atol=1e-4), "Does not match F.gelu"


def test_gelu_of_zero_is_zero():
    out = my_gelu(torch.tensor([0.0]))
    assert out is not None, "my_gelu returned None"
    assert torch.allclose(out, torch.tensor([0.0]), atol=1e-7), f"gelu(0) = {out.item()}"


def test_shape_preservation():
    x = torch.randn(2, 3, 4)
    out = my_gelu(x)
    assert out is not None, "my_gelu returned None"
    assert out.shape == x.shape, "Shape mismatch"


def test_gradient_flow():
    x = torch.randn(4, 8, requires_grad=True)
    out = my_gelu(x)
    assert out is not None, "my_gelu returned None"
    out.sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape, "Gradient issue"


def test_no_builtin_gelu():
    """Not part of the original judge: checks the rule from the task description."""
    body = inspect.getsource(task_module.my_gelu).split("\n", 1)[1]
    body = re.sub(r'"""[\s\S]*?"""|#.*', "", body)  # ignore docstrings and comments
    for pattern in [r"\bgelu\s*\(", r"nn\.GELU"]:
        assert not re.search(pattern, body), f"Built-in GELU used: {pattern}"
