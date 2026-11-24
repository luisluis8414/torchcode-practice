"""Tests for task 20 (Kaiming init), ported from torch_judge/tasks/weight_init.py in TorchCode."""

import inspect
import math
import re

import torch

import weight_init as task_module
from weight_init import kaiming_init


def test_mean_approximately_zero():
    torch.manual_seed(0)
    w = torch.empty(256, 512)
    kaiming_init(w)
    assert not torch.isnan(w).any(), "weight still contains NaN (was it filled?)"
    assert abs(w.mean().item()) < 0.02, f"Mean too far from 0: {w.mean().item():.4f}"


def test_std_matches_sqrt_2_over_fan_in():
    torch.manual_seed(0)
    fan_in = 1024
    w = torch.empty(256, fan_in)
    kaiming_init(w)
    expected = math.sqrt(2.0 / fan_in)
    assert abs(w.std().item() - expected) < 0.005, \
        f"Std {w.std().item():.4f} vs expected {expected:.4f}"


def test_returns_same_tensor():
    w = torch.empty(64, 32)
    out = kaiming_init(w)
    assert out is w, "Should return the same tensor (in-place)"
    assert out.shape == (64, 32), "Shape should be unchanged"


def test_smaller_fan_in_gives_larger_std():
    w1 = torch.empty(64, 16)
    w2 = torch.empty(64, 256)
    kaiming_init(w1)
    kaiming_init(w2)
    assert w1.std().item() > w2.std().item(), "Smaller fan_in should give larger std"


def test_no_nn_init():
    """Not part of the original judge: checks the rule from the task description."""
    body = inspect.getsource(task_module.kaiming_init).split("\n", 1)[1]
    body = re.sub(r'"""[\s\S]*?"""|#.*', "", body)  # ignore docstrings and comments
    for pattern in [r"nn\.init", r"kaiming_normal_", r"kaiming_uniform_"]:
        assert not re.search(pattern, body), f"Built-in init used: {pattern}"
