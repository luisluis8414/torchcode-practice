# 16 · Cross-entropy loss

Difficulty: Easy · Original: [templates/16_cross_entropy.ipynb](https://github.com/duoan/TorchCode/blob/master/templates/16_cross_entropy.ipynb)

Implement the cross-entropy loss for classification from scratch. For one example with logits $x$ and correct class $y$:

$$\text{CE}(x, y) = -\log \frac{e^{x_y}}{\sum_j e^{x_j}} = -x_y + \log \sum_j e^{x_j}$$

The function gets a batch and returns the mean loss over it. Background is in [CONCEPT.md](CONCEPT.md).

## Signature

```python
def cross_entropy_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # logits:  (B, C) float, raw scores, no softmax applied
    # targets: (B,)   long, class index for each example
    # returns: scalar tensor, mean loss over the batch
```

## Rules

- Do not use `F.cross_entropy` or `nn.CrossEntropyLoss`.
- The function must be numerically stable: logits around 1000 must not give `NaN` or `Inf`.
- The result must be a 0-dim tensor that gradients can flow through.

## Example

```
logits  = tensor([[2.0, 0.5, 0.1],
                  [0.2, 3.0, 0.3]])
targets = tensor([0, 1])
loss    ≈ tensor(0.2186)
```

## How to test

Write the implementation in [cross_entropy.py](cross_entropy.py), then run from the repository root:

```bash
uv run pytest 16_cross_entropy
```

The tests compare against `F.cross_entropy`, feed in logits of 1000, check that the output is a scalar, check that `logits.grad` gets filled, and make sure the built-in loss is not used.

## PyTorch functions you will need

### Stable log of a sum of exponentials: `torch.logsumexp`

```python
torch.logsumexp(input, dim, keepdim=False)
```

Computes $\log \sum_j e^{x_j}$ along `dim` without overflowing. Internally it subtracts the maximum first, the same trick as in task 02.

```python
a = torch.tensor([[1., 2., 3.],
                  [1000., 1000., 1000.]])
torch.logsumexp(a, dim=-1)        # tensor([   3.4076, 1001.0986])
torch.exp(a).sum(-1).log()        # tensor([3.4076,    inf])  <- naive version overflows
```

Docs: [torch.logsumexp](https://pytorch.org/docs/stable/generated/torch.logsumexp.html)

### Picking one element per row: advanced indexing with `torch.arange`

```python
tensor[row_indices, col_indices]
torch.arange(n)                   # tensor([0, 1, ..., n-1])
```

Indexing a 2-D tensor with two integer tensors of the same length picks the element `tensor[row_indices[k], col_indices[k]]` for every `k`. The result has the length of the index tensors. Autograd tracks this, so the gradient goes only to the picked elements.

```python
a = torch.tensor([[10., 11., 12.],
                  [20., 21., 22.],
                  [30., 31., 32.]])
cols = torch.tensor([2, 0, 1])
a[torch.arange(3), cols]          # tensor([12., 20., 31.])
```

Docs: [torch.arange](https://pytorch.org/docs/stable/generated/torch.arange.html), [Indexing (NumPy docs, same rules)](https://numpy.org/doc/stable/user/basics.indexing.html#integer-array-indexing)

### Alternative: `torch.gather`

```python
torch.gather(input, dim, index)
```

Does the same selection as above, but `index` must have the same number of dimensions as `input`. To pick one column per row of a `(B, C)` tensor, `index` has shape `(B, 1)`, and the result also has shape `(B, 1)`.

```python
a = torch.tensor([[10., 11., 12.],
                  [20., 21., 22.]])
idx = torch.tensor([[2], [0]])
torch.gather(a, dim=1, index=idx)   # tensor([[12.], [20.]])
```

Docs: [torch.gather](https://pytorch.org/docs/stable/generated/torch.gather.html), [Tensor.unsqueeze](https://pytorch.org/docs/stable/generated/torch.Tensor.unsqueeze.html), [Tensor.squeeze](https://pytorch.org/docs/stable/generated/torch.Tensor.squeeze.html)

### Mean: `Tensor.mean`

```python
tensor.mean()                 # mean of all elements, returns a 0-dim tensor
tensor.mean(dim=d)            # mean along one dimension
```

```python
torch.tensor([1., 2., 6.]).mean()     # tensor(3.)
```

Docs: [torch.mean](https://pytorch.org/docs/stable/generated/torch.mean.html)

## Hint

<details>
<summary>Show hint</summary>

log_probs = logits - logsumexp(logits, dim=-1, keepdim=True). Loss = -log_probs[arange(B), targets].mean(). Subtract max for stability (logsumexp handles this).

</details>
