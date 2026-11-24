# 01 · ReLU

Difficulty: Easy · Original: [templates/01_relu.ipynb](https://github.com/duoan/TorchCode/blob/master/templates/01_relu.ipynb)

Implement the ReLU (Rectified Linear Unit) activation function from scratch:

$$\text{ReLU}(x) = \max(0, x)$$

Every element of the input that is negative becomes 0, every other element stays as it is. Background on what ReLU is and why it is used is in [CONCEPT.md](CONCEPT.md).

## Signature

```python
def relu(x: torch.Tensor) -> torch.Tensor:
    ...
```

## Rules

- Do not use `torch.relu`, `F.relu`, `torch.clamp` or any other built-in activation.
- The function must support autograd, so gradients have to flow back to `x`.
- It has to work for tensors of any shape, not only 1-D.

## Example

```
Input:  tensor([-2., -1., 0., 1., 2.])
Output: tensor([ 0.,  0., 0., 1., 2.])
```

## How to test

Write the implementation in [relu.py](relu.py), then run from the repository root:

```bash
uv run pytest 01_relu
```

The tests check fixed values, a random 2-D tensor, the gradient at −1, 0, 1 and 2, the speed on a 1024×1024 tensor (100 calls in under 5 s), and that no built-in activation is used.

## PyTorch functions you will need

Any one of the following approaches works. The examples show the syntax on unrelated data, so they don't give away the solution.

### Element-wise comparison: `>`, `<`, `>=`, `torch.gt`

```python
torch.gt(input, other)   # same as: input > other
```

Compares element by element and returns a tensor of the same shape with dtype `torch.bool`. `other` can be a tensor or a plain Python number, which is broadcast to every element.

```python
a = torch.tensor([3., 7., 1.])
a > 2          # tensor([ True,  True, False])
a >= 7         # tensor([False,  True, False])
```

Docs: [torch.gt](https://pytorch.org/docs/stable/generated/torch.gt.html)

### Changing the dtype: `Tensor.float()`, `Tensor.to()`

```python
tensor.float()            # cast to torch.float32
tensor.to(dtype)          # cast to any dtype, e.g. tensor.to(x.dtype)
```

Turns a boolean tensor into numbers: `True` becomes `1.0` and `False` becomes `0.0`. Using `tensor.to(x.dtype)` keeps the result in the same precision as the input (float16, float64, ...).

```python
mask = torch.tensor([True, False, True])
mask.float()   # tensor([1., 0., 1.])
```

Docs: [Tensor.float](https://pytorch.org/docs/stable/generated/torch.Tensor.float.html), [Tensor.to](https://pytorch.org/docs/stable/generated/torch.Tensor.to.html)

### Element-wise multiplication: `*`, `torch.mul`

```python
torch.mul(input, other)   # same as: input * other
```

Multiplies two tensors element by element, broadcasting shapes where needed. Autograd tracks it, so the gradient of `a * b` with respect to `a` is `b`.

```python
a = torch.tensor([1., 2., 3.])
b = torch.tensor([10., 0., 1.])
a * b          # tensor([10.,  0.,  3.])
```

Docs: [torch.mul](https://pytorch.org/docs/stable/generated/torch.mul.html)

### Choosing between two values: `torch.where`

```python
torch.where(condition, input, other)
```

Returns a tensor that takes the element from `input` where `condition` is `True` and from `other` where it is `False`. `input` and `other` can be tensors or scalars. Gradients flow only to the elements that were picked.

```python
a = torch.tensor([1., 2., 3.])
b = torch.tensor([9., 9., 9.])
torch.where(a < 2, a, b)    # tensor([1., 9., 9.])
torch.where(a < 2, a, 0.)   # tensor([1., 0., 0.])
```

Docs: [torch.where](https://pytorch.org/docs/stable/generated/torch.where.html)

### Element-wise maximum: `torch.maximum`

```python
torch.maximum(input, other)
```

Takes the larger of two tensors element by element. Both arguments must be tensors (a Python number is not accepted, but a 0-dim tensor or `torch.zeros_like(...)` is). When both elements are equal, the gradient is split between them.

```python
a = torch.tensor([1., 5., 3.])
b = torch.tensor([4., 2., 3.])
torch.maximum(a, b)   # tensor([4., 5., 3.])
```

Docs: [torch.maximum](https://pytorch.org/docs/stable/generated/torch.maximum.html), [torch.zeros_like](https://pytorch.org/docs/stable/generated/torch.zeros_like.html)

### Autograd basics (used by the gradient test)

```python
x = torch.tensor([1., 2.], requires_grad=True)   # track operations on x
y = (x * 3).sum()                                 # y must be a scalar for backward()
y.backward()                                      # compute dy/dx
x.grad                                            # tensor([3., 3.])
```

Comparisons such as `x > 0` return a boolean tensor without a gradient. That is fine as long as the result still depends on `x` through a differentiable operation like `*` or `torch.where`.

Docs: [Autograd tutorial](https://pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)

## Hint

<details>
<summary>Show hint</summary>

ReLU(x) = max(0, x). Think about element-wise comparison with zero.

</details>
