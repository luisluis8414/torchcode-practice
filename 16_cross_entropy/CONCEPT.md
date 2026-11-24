# Cross-entropy loss

Cross-entropy is the standard loss for classification. The network outputs one logit per class, softmax turns those into probabilities $p$, and the loss is the negative log probability of the correct class $y$:

$$\mathcal{L} = -\log p_y = -\log \frac{e^{x_y}}{\sum_j e^{x_j}}$$

If the model puts probability 1 on the right class, the loss is 0. If it puts probability 0.01 there, the loss is $-\log 0.01 \approx 4.6$. Confident wrong answers are punished hard, because $-\log p$ goes to infinity as $p$ goes to 0.

## Where the name comes from

In information theory, the cross-entropy between a true distribution $q$ and a predicted distribution $p$ is

$$H(q, p) = -\sum_i q_i \log p_i = H(q) + D_{\text{KL}}(q \,\|\, p)$$

For classification $q$ is one-hot on the correct class, so the sum collapses to $-\log p_y$. Since $H(q)$ does not depend on the model, minimizing cross-entropy is the same as minimizing the KL divergence between the labels and the prediction.

It is also the negative log-likelihood. Averaging $-\log p_y$ over a dataset and minimizing it is maximum likelihood estimation of a categorical model. That's why the loss of a language model is reported as a cross-entropy, and why perplexity is just $e^{\text{loss}}$.

## Computing it stably

Computing `softmax` and then `log` separately fails for large logits: the softmax underflows to exactly 0 for unlikely classes, and $\log 0 = -\infty$. Writing it out avoids this:

$$-\log \frac{e^{x_y}}{\sum_j e^{x_j}} = -x_y + \underbrace{\log \sum_j e^{x_j}}_{\text{logsumexp}}$$

The logsumexp term is computed with the max-subtraction trick from task 02, so nothing overflows. PyTorch's `F.cross_entropy` therefore takes raw logits, not probabilities. Applying a softmax before calling it is a common bug: the loss still decreases, but training is slower and the probabilities come out wrong.

## Gradient

The gradient with respect to the logits is short:

$$\frac{\partial \mathcal{L}}{\partial x_i} = p_i - \mathbb{1}[i = y]$$

The predicted probabilities minus the one-hot label. It is bounded between −1 and 1 and does not vanish when the model is confidently wrong, unlike squared error on top of a sigmoid or softmax. This is a big part of why cross-entropy trains classifiers better than MSE.

## A useful sanity check

A freshly initialized network with small logits predicts roughly uniform probabilities, $p_y \approx 1/C$. The first loss values should then be close to $\ln C$: about 2.30 for 10 classes, about 10.8 for a 50,000-token vocabulary. A much larger starting loss usually means the initialization or the input scaling is off.

## Variants

- Label smoothing (Szegedy et al., 2016) replaces the one-hot target with $1 - \varepsilon$ on the correct class and $\varepsilon / (C - 1)$ on the others, which keeps the model from becoming overconfident. In PyTorch: `F.cross_entropy(..., label_smoothing=0.1)`.
- Class weights rescale the loss per class for imbalanced data (`weight=`).
- `ignore_index` skips positions such as padding tokens.
- Binary cross-entropy is the two-class case with a sigmoid instead of a softmax (`F.binary_cross_entropy_with_logits`).

## In PyTorch

```python
torch.nn.functional.cross_entropy(logits, targets)   # logits (B, C), targets (B,)
torch.nn.CrossEntropyLoss()                          # module
torch.nn.functional.nll_loss(log_probs, targets)     # takes log-probabilities instead
```

`cross_entropy(x, y)` is the same as `nll_loss(log_softmax(x, dim=-1), y)`.

Docs: [torch.nn.functional.cross_entropy](https://pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html)

## References

- I. Goodfellow, Y. Bengio, A. Courville. *Deep Learning*, section 6.2.1 (cost functions) and 5.5 (maximum likelihood). MIT Press, 2016.
- C. Szegedy et al. *Rethinking the Inception Architecture for Computer Vision.* CVPR 2016 (label smoothing).
