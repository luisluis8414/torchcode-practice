# 02 · Softmax

Difficulty: Easy · Original: [templates/02_softmax.ipynb](https://github.com/duoan/TorchCode/blob/master/templates/02_softmax.ipynb)

Implement the softmax function from scratch:

$$\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

Softmax turns a vector of arbitrary real numbers into probabilities: every output is between 0 and 1, and the outputs along `dim` sum to 1. Background is in [CONCEPT.md](CONCEPT.md).

## Signature

```python
def my_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    ...
```

## Rules

- Do not use `torch.softmax`, `F.softmax` or `torch.nn.Softmax`.
- The function must be numerically stable: an input like `[1000., 1001., 1002.]` must not give `NaN` or `Inf`.
- It has to work along any `dim` of a tensor with any number of dimensions.

## Example

```
Input:  tensor([1., 2., 3.])
Output: tensor([0.0900, 0.2447, 0.6652])   # sums to 1.0
```

## How to test

Write the implementation in [softmax.py](softmax.py), then run from the repository root:

```bash
uv run pytest 02_softmax
```

The tests compare against `torch.softmax` on a 1-D and a 2-D input, check that rows sum to 1, feed in values around 1000 to check stability, and make sure no built-in softmax is used.

## PyTorch functions you will need

### Exponential: `torch.exp`

```python
torch.exp(input)          # same as: input.exp()
```

Computes $e^x$ for every element. In float32 the result overflows to `inf` once $x$ is larger than about 88.7.

```python
torch.exp(torch.tensor([0., 1., 100.]))   # tensor([1.0000e+00, 2.7183e+00, inf])
```

Docs: [torch.exp](https://pytorch.org/docs/stable/generated/torch.exp.html)

### Maximum along a dimension: `Tensor.max(dim, keepdim)`

```python
values, indices = tensor.max(dim=d, keepdim=False)
tensor.max(dim=d).values
```

With a `dim` argument, `max` returns a named tuple `(values, indices)`. Without `dim` it returns the single largest element of the whole tensor. `keepdim=True` keeps the reduced dimension with size 1, which matters for broadcasting (see below). `torch.amax(tensor, dim=d, keepdim=True)` returns only the values.

```python
a = torch.tensor([[1., 5., 2.],
                  [7., 0., 3.]])
a.max(dim=1).values                  # tensor([5., 7.])          shape (2,)
a.max(dim=1, keepdim=True).values    # tensor([[5.], [7.]])      shape (2, 1)
```

Docs: [torch.max](https://pytorch.org/docs/stable/generated/torch.max.html), [torch.amax](https://pytorch.org/docs/stable/generated/torch.amax.html)

### Sum along a dimension: `Tensor.sum(dim, keepdim)`

```python
tensor.sum(dim=d, keepdim=False)
```

Adds up the elements along `dim`. `keepdim` works the same way as for `max`.

```python
a = torch.tensor([[1., 2.],
                  [3., 4.]])
a.sum(dim=-1)                  # tensor([3., 7.])
a.sum(dim=-1, keepdim=True)    # tensor([[3.], [7.]])
```

Docs: [torch.sum](https://pytorch.org/docs/stable/generated/torch.sum.html)

### Broadcasting

When two tensors of different shapes are combined with `+`, `-`, `*` or `/`, PyTorch lines up their shapes from the right and stretches every dimension of size 1 to match the other tensor. A `(2, 3)` tensor divided by a `(2, 1)` tensor divides each row by its own value. A `(2, 3)` tensor divided by a `(2,)` tensor fails or, worse, silently divides along the wrong axis. Using `keepdim=True` in reductions avoids this.

```python
a = torch.tensor([[1., 2., 3.],
                  [4., 5., 6.]])
row_totals = torch.tensor([[10.], [100.]])   # shape (2, 1)
a / row_totals    # tensor([[0.1000, 0.2000, 0.3000],
                  #         [0.0400, 0.0500, 0.0600]])
```

Docs: [Broadcasting semantics](https://pytorch.org/docs/stable/notes/broadcasting.html)

## Hint

<details>
<summary>Show hint</summary>

softmax(x)_i = exp(x_i) / sum(exp(x_j)). Subtract max(x) first for numerical stability.

</details>
