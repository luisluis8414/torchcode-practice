"""Task 17: Implement Dropout from scratch.

Rules:
- Training mode: zero each element with probability p, scale the rest by 1 / (1 - p).
- Eval mode: return the input unchanged.
- Do NOT use nn.Dropout or F.dropout.

Run the tests with:  uv run pytest 17_dropout
"""

import torch
import torch.nn as nn


class MyDropout(nn.Module):
    def __init__(self, p: float = 0.5):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training: 
            return x
        
        return torch.where((torch.rand_like(x) > self.p), x, 0) / (1 - self.p)


if __name__ == "__main__":
    d = MyDropout(p=0.5)
    x = torch.ones(10)
    d.train()
    print("Train:", d(x))
    d.eval()
    print("Eval: ", d(x))
