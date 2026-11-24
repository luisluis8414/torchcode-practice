# 19 · GELU activation

Difficulty: Easy · Original: [templates/19_gelu.ipynb](https://github.com/duoan/TorchCode/blob/master/templates/19_gelu.ipynb)

Implement the GELU (Gaussian Error Linear Unit) activation from scratch:

$$\text{GELU}(x) = x \cdot \Phi(x) = x \cdot \frac{1}{2}\left(1 + \text{erf}\left(\frac{x}{\sqrt{2}}\right)\right)$$

$\Phi$ is the cumulative distribution function of the standard normal distribution. Background is in [CONCEPT.md](CONCEPT.md).

## Signature

```python
def my_gelu(x: torch.Tensor) -> torch.Tensor:
    ...
```

## Rules

- Do not use `F.gelu`, `nn.GELU` or `torch.nn.functional.gelu`.
- Use `torch.erf` for the exact version. The tests compare against PyTorch's exact GELU with a tolerance of `1e-4`. The tanh approximation is off by up to about `5e-4`, so it will not pass.
- The output has the same shape as the input, and gradients flow back.

## Example

```
Input:  tensor([-2.0000, -1.0000,  0.0000,  1.0000,  2.0000])
Output: tensor([-0.0455, -0.1587,  0.0000,  0.8413,  1.9545])
```

## How to test

Write the implementation in [gelu.py](gelu.py), then run from the repository root:

```bash
uv run pytest 19_gelu
```

The tests compare against `F.gelu` on random input, check that `gelu(0) == 0`, that a 3-D shape is preserved, that gradients reach the input, and that the built-in GELU is not used.

## PyTorch functions you will need

### Error function: `torch.erf`

```python
torch.erf(input)      # same as: input.erf()
```

Computes the Gauss error function element-wise:

$$\text{erf}(z) = \frac{2}{\sqrt{\pi}} \int_0^z e^{-t^2}\, dt$$

It is odd, `erf(0) = 0`, and it goes to −1 and +1 for large negative and positive inputs. It is differentiable, and autograd knows its derivative.

```python
torch.erf(torch.tensor([-3., 0., 0.5, 3.]))   # tensor([-1.0000,  0.0000,  0.5205,  1.0000])
```

Docs: [torch.erf](https://pytorch.org/docs/stable/generated/torch.erf.html)

### Scalar constants: `math.sqrt`, `math.pi`

```python
import math
math.sqrt(2.0)    # 1.4142135623730951 (a Python float)
math.pi           # 3.141592653589793
```

For constants, Python's `math` module is fine: a Python float combined with a tensor is broadcast to every element and keeps the tensor's dtype. `torch.sqrt` only accepts tensors.

```python
torch.tensor([1., 4.]) / math.sqrt(2.0)   # tensor([0.7071, 2.8284])
```

Docs: [math.sqrt](https://docs.python.org/3/library/math.html#math.sqrt)

### For comparison: `torch.tanh`

```python
torch.tanh(input)
```

Used by the approximate GELU, $0.5\,x\,(1 + \tanh(\sqrt{2/\pi}\,(x + 0.044715\,x^3)))$. Not needed for the exact version, but useful if you want to check how far the approximation is off.

Docs: [torch.tanh](https://pytorch.org/docs/stable/generated/torch.tanh.html)

## Hint

<details>
<summary>Show hint</summary>

Exact: x · 0.5 · (1 + erf(x / √2)). Or approximate: 0.5x(1 + tanh(√(2/π)(x + 0.044715x³))).

</details>
