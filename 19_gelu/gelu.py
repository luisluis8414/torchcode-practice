"""Task 19: Implement the GELU activation from scratch.

Rules:
- Do NOT use F.gelu, nn.GELU or torch.nn.functional.gelu.
- Use torch.erf for the exact version.

Run the tests with:  uv run pytest 19_gelu
"""

import math

import torch


def my_gelu(x: torch.Tensor) -> torch.Tensor:
    pass  # Replace this


if __name__ == "__main__":
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    print("Output:", my_gelu(x))
    print("Ref:   ", torch.nn.functional.gelu(x))
