# Softmax

$$\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_{j=1}^{K} e^{x_j}}$$

Softmax maps a vector of $K$ real numbers (often called logits) to a probability distribution over $K$ classes. The exponential makes every value positive, and dividing by the sum makes them add up to 1. The largest input gets the largest probability, and because of the exponential, differences between inputs are amplified: logits `[1, 2, 3]` give roughly `[0.09, 0.24, 0.67]`.

The name comes from it being a smooth ("soft") version of argmax. As the gaps between the logits grow, the output approaches a one-hot vector at the position of the maximum. John Bridle introduced the term for neural networks in 1990.

## Where it is used

- As the last layer of a classifier, to turn the network's scores into class probabilities. In training it is almost always fused with the loss (see task 16, cross-entropy).
- In attention (tasks 05 and onward): the scores $QK^T / \sqrt{d}$ go through a softmax to become weights that sum to 1 over the keys.
- In language model sampling, where the logits of the next token are turned into a distribution to sample from (task 32).
- In reinforcement learning, as the policy over discrete actions.

## Numerical stability

Softmax does not change when you add the same constant $c$ to every input:

$$\frac{e^{x_i - c}}{\sum_j e^{x_j - c}} = \frac{e^{-c}\, e^{x_i}}{e^{-c} \sum_j e^{x_j}} = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

This matters because $e^x$ overflows to `inf` in float32 for $x$ above about 88.7, and `inf / inf` is `NaN`. Choosing $c = \max_j x_j$ makes the largest exponent $e^0 = 1$ and all others smaller, so nothing can overflow, and the denominator is at least 1, so there is no division by zero. Every serious implementation does this.

## Temperature

Dividing the logits by a temperature $T$ before the softmax controls how peaked the distribution is:

$$\text{softmax}(x / T)$$

$T < 1$ sharpens it towards the argmax, $T > 1$ flattens it towards uniform. This is the temperature setting in LLM sampling, and it also appears in knowledge distillation and contrastive learning.

## Gradient

With $s = \text{softmax}(x)$, the Jacobian is

$$\frac{\partial s_i}{\partial x_j} = s_i(\delta_{ij} - s_j)$$

where $\delta_{ij}$ is 1 if $i = j$ and 0 otherwise. When one output is close to 1 and the rest are close to 0, all these entries are close to 0, so a saturated softmax passes back very little gradient. This is one reason attention scores are scaled by $1/\sqrt{d}$.

## In PyTorch

```python
torch.softmax(x, dim=-1)
torch.nn.functional.softmax(x, dim=-1)
torch.nn.Softmax(dim=-1)                 # module
torch.log_softmax(x, dim=-1)             # log of softmax, computed stably
```

Docs: [torch.nn.functional.softmax](https://pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html)

## References

- J. S. Bridle. *Probabilistic Interpretation of Feedforward Classification Network Outputs, with Relationships to Statistical Pattern Recognition.* Neurocomputing, 1990.
- I. Goodfellow, Y. Bengio, A. Courville. *Deep Learning*, section 6.2.2.3 (softmax units) and 4.1 (overflow and underflow). MIT Press, 2016.
