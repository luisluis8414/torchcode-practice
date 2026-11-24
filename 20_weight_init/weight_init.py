"""Task 20: Implement Kaiming (He) normal initialization.

Fill `weight` in place with values from N(0, std^2), std = sqrt(2 / fan_in),
where fan_in = weight.shape[1]. Return the same tensor.

Rules (added here, not in the original notebook):
- Do NOT use torch.nn.init.

Run the tests with:  uv run pytest 20_weight_init
"""

import math

import torch


def kaiming_init(weight: torch.Tensor) -> torch.Tensor:
    pass  # Replace this


if __name__ == "__main__":
    w = torch.empty(256, 512)
    kaiming_init(w)
    print(f"Mean: {w.mean():.4f} (expect ~0)")
    print(f"Std:  {w.std():.4f} (expect {math.sqrt(2 / 512):.4f})")
