"""Tests for task 16 (Cross-Entropy), ported from torch_judge/tasks/cross_entropy.py in TorchCode."""

import inspect
import re

import torch

import cross_entropy as task_module
from cross_entropy import cross_entropy_loss


def test_matches_f_cross_entropy():
    torch.manual_seed(0)
    logits = torch.randn(4, 10)
    targets = torch.randint(0, 10, (4,))
    out = cross_entropy_loss(logits, targets)
    assert out is not None, "cross_entropy_loss returned None"
    ref = torch.nn.functional.cross_entropy(logits, targets)
    assert torch.allclose(out, ref, atol=1e-5), f"Mismatch: {out.item():.4f} vs {ref.item():.4f}"


def test_numerical_stability():
    logits = torch.tensor([[1000.0, 0.0, 0.0], [0.0, 1000.0, 0.0]])
    targets = torch.tensor([0, 1])
    out = cross_entropy_loss(logits, targets)
    assert out is not None, "cross_entropy_loss returned None"
    assert not torch.isnan(out), "NaN with large logits"
    assert not torch.isinf(out), "Inf with large logits"
    assert out.item() < 0.01, "Should be ~0 for confident correct predictions"


def test_scalar_output():
    out = cross_entropy_loss(torch.randn(8, 5), torch.randint(0, 5, (8,)))
    assert out is not None, "cross_entropy_loss returned None"
    assert out.dim() == 0, "Loss must be a scalar"


def test_gradient_flow():
    logits = torch.randn(8, 5, requires_grad=True)
    targets = torch.randint(0, 5, (8,))
    out = cross_entropy_loss(logits, targets)
    assert out is not None, "cross_entropy_loss returned None"
    out.backward()
    assert logits.grad is not None, "logits.grad is None"


def test_no_builtin_cross_entropy():
    """Not part of the original judge: checks the rule from the task description."""
    body = inspect.getsource(task_module.cross_entropy_loss).split("\n", 1)[1]
    body = re.sub(r'"""[\s\S]*?"""|#.*', "", body)  # ignore docstrings and comments
    for pattern in [r"cross_entropy\s*\(", r"CrossEntropyLoss"]:
        assert not re.search(pattern, body), f"Built-in loss used: {pattern}"
