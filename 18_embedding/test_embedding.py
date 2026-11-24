"""Tests for task 18 (Embedding), ported from torch_judge/tasks/embedding.py in TorchCode."""

import inspect
import re

import torch
import torch.nn as nn

import embedding as task_module
from embedding import MyEmbedding


def test_weight_shape():
    emb = MyEmbedding(100, 32)
    assert isinstance(emb, nn.Module), "Must inherit from nn.Module"
    assert hasattr(emb, "weight"), "Need self.weight"
    assert isinstance(emb.weight, nn.Parameter), "self.weight must be an nn.Parameter"
    assert emb.weight.shape == (100, 32), f"Weight shape: {emb.weight.shape}"
    assert emb.weight.requires_grad, "weight must require grad"


def test_lookup_correctness():
    emb = MyEmbedding(10, 4)
    idx = torch.tensor([0, 3, 7])
    out = emb(idx)
    assert out is not None, "forward returned None"
    assert out.shape == (3, 4), f"Output shape: {out.shape}"
    assert torch.equal(out[0], emb.weight[0]), "Mismatch at index 0"
    assert torch.equal(out[1], emb.weight[3]), "Mismatch at index 3"


def test_batch_of_indices():
    emb = MyEmbedding(20, 8)
    idx = torch.tensor([[1, 2], [3, 4]])
    out = emb(idx)
    assert out is not None, "forward returned None"
    assert out.shape == (2, 2, 8), f"Batch output shape: {out.shape}"


def test_gradient_flow():
    emb = MyEmbedding(10, 4)
    out = emb(torch.tensor([2, 5]))
    assert out is not None, "forward returned None"
    out.sum().backward()
    assert emb.weight.grad is not None, "weight.grad is None"
    assert emb.weight.grad[2].abs().sum() > 0, "Grad at used index should be non-zero"
    assert emb.weight.grad[0].abs().sum() == 0, "Grad at unused index should be zero"


def test_no_builtin_embedding():
    """Not part of the original judge: checks the rule from the task description."""
    body = inspect.getsource(task_module.MyEmbedding).split("\n", 1)[1]
    body = re.sub(r'"""[\s\S]*?"""|#.*', "", body)  # ignore docstrings and comments
    for pattern in [r"nn\.Embedding", r"\bembedding\s*\("]:
        assert not re.search(pattern, body), f"Built-in embedding used: {pattern}"
