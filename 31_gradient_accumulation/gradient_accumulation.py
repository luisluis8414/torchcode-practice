"""Task 31: Implement a training step with gradient accumulation.

Algorithm:
1. Zero the gradients once.
2. For each (x, y) in micro_batches: loss = loss_fn(model(x), y) / len(micro_batches),
   then loss.backward().
3. Take one optimizer step.
4. Return the accumulated (already scaled) loss as a float.

Run the tests with:  uv run pytest 31_gradient_accumulation
"""

import torch
import torch.nn as nn


def accumulated_step(model: nn.Module, optimizer: torch.optim.Optimizer, loss_fn, micro_batches) -> float:
    """micro_batches: list of (input, target) tuples."""
    pass  # Replace this


if __name__ == "__main__":
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    batches = [(torch.randn(2, 4), torch.randn(2, 2)) for _ in range(4)]
    print("Loss:", accumulated_step(model, opt, nn.MSELoss(), batches))
