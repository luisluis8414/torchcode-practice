"""Tests for task 21 (gradient clipping), ported from torch_judge/tasks/gradient_clipping.py in TorchCode."""

import inspect
import re

import torch

import gradient_clipping as task_module
from gradient_clipping import clip_grad_norm


def test_clips_to_max_norm():
    p1 = torch.randn(10, requires_grad=True)
    p2 = torch.randn(10, requires_grad=True)
    (p1 * 10).sum().backward()
    (p2 * 10).sum().backward()
    clip_grad_norm([p1, p2], max_norm=1.0)
    new_norm = torch.sqrt(p1.grad.norm() ** 2 + p2.grad.norm() ** 2).item()
    assert new_norm <= 1.0 + 1e-5, f"Clipped norm {new_norm:.4f} > 1.0"


def test_returns_original_norm():
    p = torch.randn(10, requires_grad=True)
    (p * 3).sum().backward()
    expected = p.grad.norm().item()
    returned = clip_grad_norm([p], max_norm=100.0)
    assert returned is not None, "clip_grad_norm returned None"
    assert abs(returned - expected) < 1e-4, f"Returned {returned:.4f}, expected {expected:.4f}"


def test_no_change_when_norm_below_max():
    p = torch.randn(4, requires_grad=True)
    (p * 0.001).sum().backward()
    grad_before = p.grad.clone()
    clip_grad_norm([p], max_norm=100.0)
    assert torch.equal(p.grad, grad_before), "Should not change when norm < max_norm"


def test_preserves_direction():
    torch.manual_seed(0)
    p = torch.randn(100, requires_grad=True)
    (p * 10).sum().backward()
    dir_before = p.grad / p.grad.norm()
    clip_grad_norm([p], max_norm=1.0)
    assert p.grad.norm().item() <= 1.0 + 1e-5, "Gradient was not clipped"
    dir_after = p.grad / p.grad.norm()
    assert torch.allclose(dir_before, dir_after, atol=1e-5), "Should preserve direction"


def test_no_builtin_clipping():
    """Not part of the original judge: checks the rule from the task description."""
    body = inspect.getsource(task_module.clip_grad_norm).split("\n", 1)[1]
    body = re.sub(r'"""[\s\S]*?"""|#.*', "", body)  # ignore docstrings and comments
    for pattern in [r"clip_grad_norm_", r"clip_grad_value_", r"nn\.utils"]:
        assert not re.search(pattern, body), f"Built-in clipping used: {pattern}"
