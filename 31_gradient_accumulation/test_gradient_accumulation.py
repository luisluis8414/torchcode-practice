"""Tests for task 31 (gradient accumulation), ported from torch_judge/tasks/gradient_accumulation.py in TorchCode."""

import torch
import torch.nn as nn

from gradient_accumulation import accumulated_step


def test_matches_full_batch_update():
    torch.manual_seed(0)
    model = nn.Linear(4, 2, bias=False)
    model_ref = nn.Linear(4, 2, bias=False)
    model_ref.load_state_dict(model.state_dict())
    loss_fn = nn.MSELoss()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    opt_ref = torch.optim.SGD(model_ref.parameters(), lr=0.1)
    x1, y1 = torch.randn(2, 4), torch.randn(2, 2)
    x2, y2 = torch.randn(2, 4), torch.randn(2, 2)

    accumulated_step(model, opt, loss_fn, [(x1, y1), (x2, y2)])

    opt_ref.zero_grad()
    loss_ref = loss_fn(model_ref(torch.cat([x1, x2])), torch.cat([y1, y2]))
    loss_ref.backward()
    opt_ref.step()
    assert torch.allclose(model.weight.data, model_ref.weight.data, atol=1e-5), "Must match full batch"


def test_returns_loss_value():
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    loss = accumulated_step(model, opt, nn.MSELoss(), [(torch.randn(2, 4), torch.randn(2, 2))])
    assert isinstance(loss, float), f"Should return float, got {type(loss)}"
    assert loss > 0, "Loss should be positive"


def test_parameters_actually_update():
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    w_before = model.weight.data.clone()
    accumulated_step(model, opt, nn.MSELoss(), [(torch.randn(2, 4), torch.randn(2, 2))])
    assert not torch.equal(model.weight.data, w_before), "Should change"
