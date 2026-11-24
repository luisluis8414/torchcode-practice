"""Task 02: Implement Softmax from scratch.

Rules:
- Do NOT use torch.softmax, F.softmax or torch.nn.Softmax.
- Must be numerically stable (large inputs must not produce NaN or Inf).

Run the tests with:  uv run pytest 02_softmax
"""

import torch


def my_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    pass  # Replace this


if __name__ == "__main__":
    x = torch.tensor([1.0, 2.0, 3.0])
    out = my_softmax(x, dim=-1)
    print("Output:", out)
    print("Sum:   ", None if out is None else out.sum())  # should be ~1.0
    print("Ref:   ", torch.softmax(x, dim=-1))
