"""Tests for task 17 (Dropout), ported from torch_judge/tasks/dropout.py in TorchCode."""

import inspect
import re

import torch
import torch.nn as nn

import dropout as task_module
from dropout import MyDropout


def test_eval_mode_is_identity():
    d = MyDropout(p=0.5)
    assert isinstance(d, nn.Module), "Must inherit from nn.Module"
    d.eval()
    x = torch.randn(4, 8)
    out = d(x)
    assert out is not None, "forward returned None"
    assert torch.equal(out, x), "eval mode should return input unchanged"


def test_training_zeros_and_scaling():
    torch.manual_seed(42)
    d = MyDropout(p=0.5)
    d.train()
    out = d(torch.ones(1000))
    assert out is not None, "forward returned None"
    assert (out == 0).any(), "No zeros found during training"
    non_zero = out[out != 0]
    assert torch.allclose(non_zero, torch.full_like(non_zero, 2.0), atol=1e-5), \
        "Non-zeros should be scaled by 1/(1-p) = 2.0"


def test_drop_rate_is_approximately_p():
    torch.manual_seed(0)
    d = MyDropout(p=0.3)
    d.train()
    out = d(torch.ones(10000))
    assert out is not None, "forward returned None"
    frac = (out == 0).float().mean().item()
    assert 0.25 < frac < 0.35, f"Expected ~30% zeros, got {frac * 100:.1f}%"


def test_gradient_flow():
    d = MyDropout(p=0.5)
    d.train()
    x = torch.randn(4, 8, requires_grad=True)
    out = d(x)
    assert out is not None, "forward returned None"
    out.sum().backward()
    assert x.grad is not None, "x.grad is None"


def test_no_builtin_dropout():
    """Not part of the original judge: checks the rule from the task description."""
    body = inspect.getsource(task_module.MyDropout).split("\n", 1)[1]
    body = re.sub(r'"""[\s\S]*?"""|#.*', "", body)  # ignore docstrings and comments
    for pattern in [r"nn\.Dropout", r"\bdropout\s*\("]:
        assert not re.search(pattern, body), f"Built-in dropout used: {pattern}"
