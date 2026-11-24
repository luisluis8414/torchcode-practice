# 17 · Dropout

Difficulty: Easy · Original: [templates/17_dropout.ipynb](https://github.com/duoan/TorchCode/blob/master/templates/17_dropout.ipynb)

Implement dropout as an `nn.Module`. In training mode, every element of the input is set to 0 with probability `p`, and the elements that survive are multiplied by $1/(1-p)$. In eval mode the module returns its input unchanged. Background is in [CONCEPT.md](CONCEPT.md).

## Signature

```python
class MyDropout(nn.Module):
    def __init__(self, p: float = 0.5): ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
```

## Rules

- Training mode: zero each element independently with probability `p`, scale the rest by `1 / (1 - p)`.
- Eval mode: return `x` unchanged.
- Do not use `nn.Dropout` or `F.dropout`.

## Example

```
d = MyDropout(p=0.5)
d.train();  d(torch.ones(8))   # e.g. tensor([2., 0., 2., 2., 0., 0., 2., 0.])
d.eval();   d(torch.ones(8))   # tensor([1., 1., 1., 1., 1., 1., 1., 1.])
```

## How to test

Write the implementation in [dropout.py](dropout.py), then run from the repository root:

```bash
uv run pytest 17_dropout
```

The tests check that eval mode is the identity, that surviving values are scaled to exactly 2.0 for `p=0.5`, that about 30 % of the values are zero for `p=0.3`, that gradients reach the input, and that the built-in dropout is not used.

## PyTorch functions you will need

### Writing a module: `nn.Module`

```python
class MyModule(nn.Module):
    def __init__(self, some_setting):
        super().__init__()           # must be called first
        self.some_setting = some_setting

    def forward(self, x):
        return ...                   # called by module(x)
```

Every layer in PyTorch subclasses `nn.Module`. `__init__` stores settings and parameters, `forward` does the computation. You call the module like a function, `module(x)`, which runs `forward` (plus hooks). Plain Python numbers stored on `self` are not parameters and are not trained.

Docs: [torch.nn.Module](https://pytorch.org/docs/stable/generated/torch.nn.Module.html)

### Training vs. eval mode: `self.training`, `.train()`, `.eval()`

```python
module.train()       # sets module.training = True  (for this module and all submodules)
module.eval()        # sets module.training = False
self.training        # read it inside forward()
```

Every `nn.Module` has a boolean attribute `training`. It starts as `True`. Layers that behave differently during training, such as dropout and batch norm, check it in `forward`.

```python
class PrintMode(nn.Module):
    def forward(self, x):
        print("training" if self.training else "eval")
        return x

m = PrintMode()
m(torch.zeros(1))    # training
m.eval()
m(torch.zeros(1))    # eval
```

Docs: [Module.train](https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.train), [Module.eval](https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.eval)

### Uniform random numbers: `torch.rand_like`

```python
torch.rand_like(input)       # same shape, dtype and device as input, values in [0, 1)
torch.rand(*shape)           # same, but you give the shape
```

Each element is drawn independently from the uniform distribution on $[0, 1)$. A comparison like `r < q` is `True` with probability `q` for each element.

```python
torch.manual_seed(0)
r = torch.rand_like(torch.empty(6))
r            # tensor([0.4963, 0.7682, 0.0885, 0.1320, 0.3074, 0.6341])
r < 0.25     # tensor([False, False,  True,  True, False, False])
```

Docs: [torch.rand_like](https://pytorch.org/docs/stable/generated/torch.rand_like.html), [torch.manual_seed](https://pytorch.org/docs/stable/generated/torch.manual_seed.html)

### Boolean mask to numbers and multiplication

A comparison returns a `torch.bool` tensor. `.float()` or `.to(x.dtype)` turns it into 0s and 1s, and multiplying by it keeps the gradient path to `x` (see task 01).

```python
mask = torch.tensor([True, False, True])
torch.tensor([5., 6., 7.]) * mask.float()   # tensor([5., 0., 7.])
```

Docs: [Tensor.to](https://pytorch.org/docs/stable/generated/torch.Tensor.to.html)

## Hint

<details>
<summary>Show hint</summary>

During training: randomly zero elements with probability p, scale survivors by 1/(1-p). During eval: identity. Use torch.rand_like and compare with p.

</details>
