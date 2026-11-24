# 18 · Embedding layer

Difficulty: Easy · Original: [templates/18_embedding.ipynb](https://github.com/duoan/TorchCode/blob/master/templates/18_embedding.ipynb)

Implement an embedding layer from scratch. It holds a trainable table with one row per token (or category), and its forward pass looks up the rows for a tensor of integer indices. Background is in [CONCEPT.md](CONCEPT.md).

## Signature

```python
class MyEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int): ...
    def forward(self, indices: torch.Tensor) -> torch.Tensor: ...
```

## Rules

- `self.weight` is an `nn.Parameter` of shape `(num_embeddings, embedding_dim)`.
- `forward` returns the rows of `self.weight` selected by `indices`. For `indices` of shape `(*)` the output has shape `(*, embedding_dim)`.
- Do not use `nn.Embedding` or `F.embedding`.

## Example

```
emb = MyEmbedding(10, 4)
emb(torch.tensor([0, 3, 7])).shape          # torch.Size([3, 4])
emb(torch.tensor([[1, 2], [3, 4]])).shape   # torch.Size([2, 2, 4])
```

## How to test

Write the implementation in [embedding.py](embedding.py), then run from the repository root:

```bash
uv run pytest 18_embedding
```

The tests check the weight's shape and type, that the right rows come back for 1-D and 2-D index tensors, that only the used rows get a gradient, and that the built-in embedding is not used.

## PyTorch functions you will need

### Trainable tensors: `nn.Parameter`

```python
self.name = nn.Parameter(tensor)
```

Wrapping a tensor in `nn.Parameter` and assigning it as an attribute of a module registers it: it shows up in `module.parameters()`, the optimizer updates it, it is saved in `state_dict()`, and it has `requires_grad=True`. A plain tensor assigned to `self` gets none of this.

```python
class Scale(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.factor = nn.Parameter(torch.ones(n))

    def forward(self, x):
        return x * self.factor

list(Scale(3).parameters())   # [Parameter containing: tensor([1., 1., 1.], requires_grad=True)]
```

Docs: [torch.nn.Parameter](https://pytorch.org/docs/stable/generated/torch.nn.parameter.Parameter.html)

### Random initial values: `torch.randn`

```python
torch.randn(*shape)       # samples from N(0, 1)
```

```python
torch.randn(2, 3).shape   # torch.Size([2, 3])
```

Docs: [torch.randn](https://pytorch.org/docs/stable/generated/torch.randn.html)

### Selecting rows with an index tensor

```python
table[index_tensor]
```

Indexing a tensor with an integer (`long`) tensor along the first dimension picks those rows. The index tensor can have any shape, and the result has shape `index.shape + table.shape[1:]`. Indices may repeat. Autograd tracks the lookup, and in the backward pass each selected row receives the gradient of its output (summed if it was picked more than once).

```python
table = torch.tensor([[0., 0.],
                      [1., 1.],
                      [2., 2.]])
table[torch.tensor([2, 0, 2])]           # tensor([[2., 2.], [0., 0.], [2., 2.]])
table[torch.tensor([[1], [2]])].shape    # torch.Size([2, 1, 2])
```

Docs: [Tensor indexing](https://pytorch.org/docs/stable/tensor_view.html), [torch.index_select](https://pytorch.org/docs/stable/generated/torch.index_select.html)

## Hint

<details>
<summary>Show hint</summary>

Store a weight matrix of shape (num_embeddings, embedding_dim) as nn.Parameter. Forward = weight[indices].

</details>
