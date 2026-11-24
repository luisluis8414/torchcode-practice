"""Tests for task 01 (ReLU), ported from torch_judge/tasks/relu.py in TorchCode."""

import inspect
import re
import time

import torch

import relu as relu_module
from relu import relu


def test_basic_values():
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    out = relu(x)
    expected = torch.tensor([0.0, 0.0, 0.0, 1.0, 2.0])
    assert out is not None, "relu returned None"
    assert out.shape == expected.shape, f"Shape mismatch: {out.shape} vs {expected.shape}"
    assert torch.allclose(out, expected), f"Wrong answer: {out} vs {expected}"


def test_2d_tensor():
    x = torch.randn(4, 8)
    out = relu(x)
    assert out is not None, "relu returned None"
    assert out.shape == x.shape, "Shape mismatch on 2-D input"
    assert (out >= 0).all(), "ReLU output must be non-negative"
    assert torch.allclose(out, x.clamp(min=0)), "Value mismatch on random input"


def test_gradient():
    x = torch.tensor([-1.0, 0.0, 1.0, 2.0], requires_grad=True)
    out = relu(x)
    assert out is not None, "relu returned None"
    out.sum().backward()
    assert x.grad is not None, "Gradient not computed"
    assert x.grad[0] == 0.0, f"grad at x=-1 should be 0, got {x.grad[0]}"
    assert x.grad[2] == 1.0, f"grad at x=1 should be 1, got {x.grad[2]}"
    assert x.grad[3] == 1.0, f"grad at x=2 should be 1, got {x.grad[3]}"
    assert x.grad[1] in (0.0, 1.0), f"grad at x=0 should be 0 or 1, got {x.grad[1]}"


def test_performance():
    big = torch.randn(1024, 1024)
    assert relu(big) is not None, "relu returned None"
    t0 = time.perf_counter()
    for _ in range(100):
        relu(big)
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"Too slow: {elapsed:.2f}s for 100 iterations"


def test_no_builtin_activation():
    """Not part of the original judge: checks the rule from the task description."""
    source = inspect.getsource(relu_module.relu)
    forbidden = [r"\brelu\s*\(", r"\.clamp", r"\bclamp\s*\(", r"\bclip\s*\(", r"nn\.ReLU"]
    body = source.split("\n", 1)[1]  # skip the "def relu(...)" line
    body = re.sub(r'"""[\s\S]*?"""|#.*', "", body)  # ignore docstrings and comments
    for pattern in forbidden:
        assert not re.search(pattern, body), f"Built-in activation used: {pattern}"
