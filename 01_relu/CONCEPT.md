# ReLU: the Rectified Linear Unit

$$\text{ReLU}(x) = \max(0, x) = \begin{cases} x & x > 0 \\ 0 & x \le 0 \end{cases}$$

ReLU is an activation function. A neural network applies it element-wise to the output of a linear layer, and it lets positive values through unchanged while setting negative values to zero.

## Why a network needs an activation function

A linear layer computes $Wx + b$. Two linear layers in a row, $W_2(W_1 x + b_1) + b_2$, collapse into a single linear layer with weight $W_2 W_1$. Without something non-linear between the layers, a deep network can only represent linear functions, no matter how many layers it has. An activation function such as ReLU breaks this, and stacking linear layers with ReLU in between can approximate any continuous function given enough units.

## Why ReLU in particular

Before ReLU, most networks used sigmoid or tanh. Both flatten out for large positive and negative inputs, so their derivative gets close to zero there. In a deep network these small derivatives multiply through the layers during backpropagation, and the early layers barely learn. This is the vanishing gradient problem.

ReLU has a derivative of exactly 1 for every positive input, so gradients pass through active units without shrinking. It is also cheap: one comparison per element, with no exponentials. And because every negative input maps to 0, a typical layer has many units that output exactly zero for a given input. This sparse activation tends to make representations easier to separate.

Nair and Hinton used ReLU in restricted Boltzmann machines in 2010, Glorot, Bordes and Bengio showed in 2011 that it trains deep networks well, and AlexNet (Krizhevsky et al., 2012) made it the default in computer vision after reporting several times faster training than with tanh.

## Gradient

$$\frac{d}{dx}\text{ReLU}(x) = \begin{cases} 1 & x > 0 \\ 0 & x < 0 \end{cases}$$

At $x = 0$ the function has a kink and no proper derivative. Implementations simply pick a value there, usually 0 (this is what `torch.relu` does). Hitting exactly 0.0 almost never happens with real floating-point activations, so the choice has no practical effect. That's why the test in this task accepts either 0 or 1 at that point.

## The dying ReLU problem

If a unit's input is negative for every example in the training data, its output is always 0 and its gradient is always 0. Gradient descent then never changes the weights feeding into it, and the unit stays "dead" for the rest of training. A large learning rate or a strongly negative bias makes this more likely.

Several variants keep a small gradient for negative inputs to avoid this:

| Variant | Formula | Notes |
|---|---|---|
| Leaky ReLU | $\max(\alpha x, x)$, e.g. $\alpha = 0.01$ | fixed small slope for $x < 0$ |
| PReLU | same as Leaky ReLU | $\alpha$ is learned |
| ELU | $x$ if $x > 0$, else $\alpha(e^x - 1)$ | smooth, outputs can be negative |
| GELU | $x \cdot \Phi(x)$ | smooth, used in BERT and GPT; see task 19 |
| SiLU / Swish | $x \cdot \sigma(x)$ | smooth, used in many vision and language models |

## Where ReLU is used today

ReLU is still the default in convolutional networks (ResNet and most CNN backbones) and in many plain MLPs, including the policy and value networks common in reinforcement learning. The original Transformer (Vaswani et al., 2017) used ReLU in its feed-forward blocks. Most current large language models have moved to GELU or gated variants such as SwiGLU, which usually train a bit better at that scale.

## In PyTorch

```python
torch.relu(x)                  # function
torch.nn.functional.relu(x)    # same, functional API
torch.nn.ReLU()                # module, for use in nn.Sequential
x.relu_()                      # in-place version
```

Docs: [torch.nn.ReLU](https://pytorch.org/docs/stable/generated/torch.nn.ReLU.html)

## References

- V. Nair, G. E. Hinton. *Rectified Linear Units Improve Restricted Boltzmann Machines.* ICML 2010.
- X. Glorot, A. Bordes, Y. Bengio. *Deep Sparse Rectifier Neural Networks.* AISTATS 2011.
- A. Krizhevsky, I. Sutskever, G. E. Hinton. *ImageNet Classification with Deep Convolutional Neural Networks.* NeurIPS 2012.
