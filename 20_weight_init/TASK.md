# 20 · Kaiming initialization

Difficulty: Easy · Original: [templates/20_weight_init.ipynb](https://github.com/duoan/TorchCode/blob/master/templates/20_weight_init.ipynb)

Implement Kaiming (He) normal initialization for a weight tensor. Fill it in place with samples from a normal distribution whose standard deviation depends on the number of inputs per unit:

$$W \sim \mathcal{N}(0, \text{std}^2), \qquad \text{std} = \sqrt{\frac{2}{\text{fan\_in}}}, \qquad \text{fan\_in} = \texttt{weight.shape[1]}$$

Background is in [CONCEPT.md](CONCEPT.md).

## Signature

```python
def kaiming_init(weight: torch.Tensor) -> torch.Tensor:
    # fill `weight` in place, then return the same tensor object
```

## Rules

- Change `weight` in place and return that same object (`kaiming_init(w) is w` must be `True`).
- `fan_in` is `weight.shape[1]`. PyTorch stores `nn.Linear` weights as `(out_features, in_features)`.
- Do not use `torch.nn.init` (this rule is added here, the original notebook does not state it).

## Example

```
w = torch.empty(256, 512)
kaiming_init(w)
w.mean()   # ≈ 0
w.std()    # ≈ sqrt(2 / 512) = 0.0625
```

## How to test

Write the implementation in [weight_init.py](weight_init.py), then run from the repository root:

```bash
uv run pytest 20_weight_init
```

The tests check that the mean is close to 0, that the standard deviation matches $\sqrt{2/\text{fan\_in}}$ for `fan_in = 1024`, that the same tensor is returned, that a smaller `fan_in` gives a larger spread, and that `torch.nn.init` is not used.

## PyTorch functions you will need

### Filling in place: `Tensor.normal_`

```python
tensor.normal_(mean=0.0, std=1.0)
```

Overwrites every element with a sample from $\mathcal{N}(\text{mean}, \text{std}^2)$ and returns the tensor itself. In PyTorch a trailing underscore always means "in place": the method changes the tensor it is called on instead of creating a new one. Related: `uniform_(a, b)`, `zero_()`, `fill_(value)`.

```python
t = torch.empty(3)
out = t.normal_(mean=10.0, std=0.1)
out is t      # True
t             # e.g. tensor([ 9.9123, 10.0871, 10.0456])
```

Docs: [Tensor.normal_](https://pytorch.org/docs/stable/generated/torch.Tensor.normal_.html), [In-place operations](https://pytorch.org/docs/stable/tensors.html)

### Disabling autograd: `torch.no_grad()`

```python
with torch.no_grad():
    ...   # operations here are not recorded by autograd
```

If the weight is a leaf tensor with `requires_grad=True` (every `nn.Parameter` is one), PyTorch refuses in-place changes to it while autograd is recording, with `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation`. Initialization is not part of the computation you want to differentiate, so it goes inside a `no_grad` block. The tests pass plain tensors, but your function should also work on `nn.Linear(512, 256).weight`.

```python
p = torch.nn.Parameter(torch.empty(3))
with torch.no_grad():
    p.fill_(1.0)          # fine
p                         # Parameter containing: tensor([1., 1., 1.], requires_grad=True)
```

Docs: [torch.no_grad](https://pytorch.org/docs/stable/generated/torch.no_grad.html)

### Shapes and constants: `Tensor.shape`, `math.sqrt`

```python
tensor.shape          # torch.Size, behaves like a tuple
tensor.shape[1]       # size of the second dimension
math.sqrt(x)          # square root of a Python number
```

```python
torch.empty(64, 32).shape[1]    # 32
math.sqrt(2.0 / 32)             # 0.25
```

Docs: [Tensor.shape](https://pytorch.org/docs/stable/generated/torch.Tensor.shape.html), [math.sqrt](https://docs.python.org/3/library/math.html#math.sqrt)

## Hint

<details>
<summary>Show hint</summary>

For fan_in mode: std = sqrt(2 / fan_in) where fan_in = weight.shape[1]. Fill with normal(0, std). Return the tensor.

</details>
