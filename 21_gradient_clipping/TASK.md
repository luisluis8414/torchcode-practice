# 21 · Gradient norm clipping

Difficulty: Easy · Original: [templates/21_gradient_clipping.ipynb](https://github.com/duoan/TorchCode/blob/master/templates/21_gradient_clipping.ipynb)

Implement gradient clipping by global norm. Treat the gradients of all parameters as one long vector, compute its L2 norm, and if that norm is larger than `max_norm`, scale every gradient down so the norm becomes `max_norm`. Background is in [CONCEPT.md](CONCEPT.md).

$$\|g\| = \sqrt{\sum_{p} \|\nabla p\|_2^2}, \qquad \text{if } \|g\| > \text{max\_norm}: \quad \nabla p \leftarrow \nabla p \cdot \frac{\text{max\_norm}}{\|g\|}$$

## Signature

```python
def clip_grad_norm(parameters, max_norm: float) -> float:
    # clip p.grad in place for every p in parameters
    # return the total norm from before clipping, as a Python float
```

## Rules

- Modify the existing `.grad` tensors in place.
- If the total norm is already at or below `max_norm`, leave the gradients exactly as they are.
- Clipping must not change the direction of the gradient, only its length.
- Return the original, unclipped total norm as a `float`.
- Do not use `torch.nn.utils.clip_grad_norm_` (this rule is added here, the original notebook does not state it).

## Example

```
p = torch.randn(100, requires_grad=True)
(p * 10).sum().backward()          # every grad entry is 10, norm = 100
clip_grad_norm([p], max_norm=1.0)  # returns 100.0
p.grad.norm()                      # ≈ 1.0, every entry ≈ 0.1
```

## How to test

Write the implementation in [gradient_clipping.py](gradient_clipping.py), then run from the repository root:

```bash
uv run pytest 21_gradient_clipping
```

The tests check that the combined norm of two parameters ends up at most `max_norm`, that the original norm is returned, that small gradients are left untouched, that the direction is preserved, and that the built-in clipping is not used.

## PyTorch functions you will need

### Gradients of a tensor: `.grad`

```python
p.grad        # a tensor of the same shape as p, or None
```

After `loss.backward()`, every leaf tensor with `requires_grad=True` has its gradient in `.grad`. It is `None` if the tensor was not part of the computation. Gradients accumulate: a second `backward()` adds to the existing `.grad` (see task 31).

```python
w = torch.tensor([1., 2.], requires_grad=True)
(w * 3).sum().backward()
w.grad        # tensor([3., 3.])
```

Docs: [Tensor.grad](https://pytorch.org/docs/stable/generated/torch.Tensor.grad.html)

### Vector norm: `Tensor.norm`, `torch.linalg.vector_norm`

```python
tensor.norm()                          # L2 norm over all elements, 0-dim tensor
torch.linalg.vector_norm(tensor, ord=2)
```

Both flatten the tensor and compute $\sqrt{\sum_i t_i^2}$, whatever its shape.

```python
torch.tensor([[3., 0.], [0., 4.]]).norm()   # tensor(5.)
```

Docs: [torch.linalg.vector_norm](https://pytorch.org/docs/stable/generated/torch.linalg.vector_norm.html), [Tensor.norm](https://pytorch.org/docs/stable/generated/torch.Tensor.norm.html)

### Combining norms: `torch.sqrt`, `**`, `sum`

The norm of several vectors taken together is the square root of the sum of their squared norms. Python's built-in `sum` works on an iterable of 0-dim tensors and returns a tensor.

```python
a, b = torch.tensor([3.]), torch.tensor([4.])
torch.sqrt(a.norm() ** 2 + b.norm() ** 2)       # tensor(5.)
sum(t.norm() ** 2 for t in [a, b])              # tensor(25.)
```

Docs: [torch.sqrt](https://pytorch.org/docs/stable/generated/torch.sqrt.html)

### Scaling in place: `Tensor.mul_`

```python
tensor.mul_(factor)    # tensor *= factor, in place
```

`p.grad = p.grad * c` replaces the gradient with a new tensor, while `p.grad.mul_(c)` changes the existing one. Both pass the tests here. In place is what PyTorch's own function does, and it avoids allocating a second copy of every gradient.

```python
g = torch.tensor([2., 4.])
g.mul_(0.5)
g              # tensor([1., 2.])
```

Docs: [Tensor.mul_](https://pytorch.org/docs/stable/generated/torch.Tensor.mul_.html)

### Tensor to Python number: `.item()`

```python
torch.tensor(3.5).item()    # 3.5 (float)
```

Works on tensors with exactly one element.

Docs: [Tensor.item](https://pytorch.org/docs/stable/generated/torch.Tensor.item.html)

## Hint

<details>
<summary>Show hint</summary>

Total norm = sqrt(sum(p.grad.norm()^2)). If total > max_norm, scale all grads by max_norm/total. Return original total norm.

</details>
