"""Task 16: Implement cross-entropy loss from scratch.

Rules:
- Do NOT use F.cross_entropy or nn.CrossEntropyLoss.
- Must be numerically stable (large logits must not produce NaN or Inf).

Run the tests with:  uv run pytest 16_cross_entropy
"""

import torch


def cross_entropy_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """logits: (B, C) float, targets: (B,) long class indices.

    Returns the mean loss over the batch as a scalar tensor.
    """
    shift = logits -  logits.amax(dim=-1, keepdim=True)
    log_prob = shift - shift.exp().sum(dim=-1, keepdim=True).log().mean()
    return -log_prob[torch.arange(len(targets)), targets].mean()

if __name__ == "__main__":
    logits = torch.randn(4, 10)
    targets = torch.randint(0, 10, (4,))
    print(logits)
    print(targets)
    print("Loss:", cross_entropy_loss(logits, targets))
    print("Ref: ", torch.nn.functional.cross_entropy(logits, targets))
