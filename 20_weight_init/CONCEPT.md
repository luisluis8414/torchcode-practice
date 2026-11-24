# Kaiming (He) initialization

Kaiming initialization sets the starting weights of a layer so that the size of the activations stays roughly constant from layer to layer in a network that uses ReLU. For a layer with $n_\text{in}$ inputs per unit (fan-in), the weights are drawn as

$$W_{ij} \sim \mathcal{N}\left(0, \frac{2}{n_\text{in}}\right)$$

It is named after Kaiming He, who derived it with his co-authors in 2015 while training very deep ReLU networks for ImageNet.

## Why initialization matters

Each layer multiplies its input by a weight matrix. If the weights are slightly too large, the activations grow by a constant factor at every layer and explode after a few dozen layers. If they are slightly too small, the activations shrink towards zero. The same happens to the gradients in the backward pass. In both cases a deep network barely trains, even though nothing is wrong with the architecture or the data.

Good initialization picks the weight variance so that this factor is 1.

## Where the 2 comes from

Take one unit $y = \sum_{j=1}^{n_\text{in}} w_j x_j$ with independent zero-mean weights. Its variance is

$$\text{Var}(y) = n_\text{in} \cdot \text{Var}(w) \cdot \mathbb{E}[x^2]$$

If the previous layer applied a ReLU to a symmetric zero-mean input $z$, half of the values are set to zero, so $\mathbb{E}[x^2] = \frac{1}{2}\text{Var}(z)$. Keeping $\text{Var}(y) = \text{Var}(z)$ from layer to layer then requires

$$n_\text{in} \cdot \text{Var}(w) \cdot \tfrac{1}{2} = 1 \quad\Rightarrow\quad \text{Var}(w) = \frac{2}{n_\text{in}}$$

The factor 2 compensates for ReLU throwing away half of the signal. For other activations the factor changes, and PyTorch calls it the gain: 1 for linear or tanh-like layers, 2 for ReLU, $2 / (1 + a^2)$ for Leaky ReLU with slope $a$.

## Xavier / Glorot initialization

Glorot and Bengio (2010) did the same analysis earlier for tanh and sigmoid networks, which behave roughly linearly around 0, and arrived at

$$\text{Var}(w) = \frac{2}{n_\text{in} + n_\text{out}}$$

This averages the forward condition ($1/n_\text{in}$) and the backward condition ($1/n_\text{out}$). Kaiming init uses only $n_\text{in}$ ("fan_in mode", preserves the forward pass) or only $n_\text{out}$ ("fan_out mode", preserves the gradients). The paper shows that either choice is enough in practice.

## Fan-in for different layers

- `nn.Linear(in, out)` stores its weight as `(out, in)`, so fan-in is `weight.shape[1]`.
- `nn.Conv2d(c_in, c_out, k)` stores `(c_out, c_in, k, k)`, so fan-in is $c_\text{in} \cdot k \cdot k$: every output value sums over that many inputs. The solution of this task only handles the 2-D case.

## What PyTorch does by default

`nn.Linear` and `nn.Conv2d` do not use plain Kaiming normal. They call `kaiming_uniform_` with `a=sqrt(5)`, which works out to $U(-1/\sqrt{n_\text{in}}, 1/\sqrt{n_\text{in}})$, a variance of $1/(3 n_\text{in})$. That is smaller than He init. Torchvision's ResNets re-initialize their conv layers with `kaiming_normal_(mode="fan_out", nonlinearity="relu")`.

Normalization layers (BatchNorm, LayerNorm) and residual connections made deep networks much less sensitive to initialization, but it still matters for training speed and stability, especially at the start of training. Transformers typically use a small fixed standard deviation (GPT-2: 0.02) and scale down the output projections of the residual branches.

## In PyTorch

```python
torch.nn.init.kaiming_normal_(w, mode="fan_in", nonlinearity="relu")
torch.nn.init.kaiming_uniform_(w, mode="fan_in", nonlinearity="relu")
torch.nn.init.xavier_normal_(w)
torch.nn.init.calculate_gain("relu")     # 1.4142... = sqrt(2)
```

Docs: [torch.nn.init](https://pytorch.org/docs/stable/nn.init.html)

## References

- K. He, X. Zhang, S. Ren, J. Sun. *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification.* ICCV 2015.
- X. Glorot, Y. Bengio. *Understanding the difficulty of training deep feedforward neural networks.* AISTATS 2010.
