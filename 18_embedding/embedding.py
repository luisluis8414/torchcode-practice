"""Task 18: Implement an embedding layer from scratch.

Rules:
- self.weight must be an nn.Parameter of shape (num_embeddings, embedding_dim).
- forward looks up the rows of self.weight for the given indices.
- Do NOT use nn.Embedding or F.embedding.

Run the tests with:  uv run pytest 18_embedding
"""

import torch
import torch.nn as nn


class MyEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn((num_embeddings, embedding_dim)))

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return self.weight[indices]

if __name__ == "__main__":
    emb = MyEmbedding(10, 4)
    idx = torch.tensor([0, 3, 7])
    out = emb(idx)
    print("Output shape:", None if out is None else out.shape)
    if out is not None:
        print("Matches manual:", torch.equal(out[0], emb.weight[0]))
