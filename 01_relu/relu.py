"""Task 01: Implement ReLU from scratch.

Rules:
- Do NOT use torch.relu, F.relu, torch.clamp, or any built-in activation.
- Gradients must flow back through the result (autograd).

Run the tests with:  uv run pytest 01_relu
"""

import torch


def relu(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 0, x, 0)


if __name__ == "__main__":
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    out = relu(x)
    print("Input: ", x)
    print("Output:", out)
    print("Shape: ", None if out is None else out.shape)
