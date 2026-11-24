"""Task 21: Implement gradient norm clipping.

Algorithm:
1. Total norm = sqrt(sum of p.grad.norm()**2 over all parameters).
2. If total norm > max_norm, scale every gradient in place by max_norm / total norm.
3. Return the original (unclipped) total norm as a float.

Rules (added here, not in the original notebook):
- Do NOT use torch.nn.utils.clip_grad_norm_.

Run the tests with:  uv run pytest 21_gradient_clipping
"""

import torch


def clip_grad_norm(parameters, max_norm: float) -> float:
    pass  # Replace this


if __name__ == "__main__":
    p = torch.randn(100, requires_grad=True)
    (p * 10).sum().backward()
    print("Before:", p.grad.norm().item())
    orig = clip_grad_norm([p], max_norm=1.0)
    print("After: ", p.grad.norm().item())
    print("Original norm:", orig)
