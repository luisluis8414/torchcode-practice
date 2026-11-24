# Dropout

Dropout is a regularization technique. During training, each activation is set to zero with probability $p$, independently for every element and every forward pass. At test time nothing is dropped.

$$\text{train: } y_i = \frac{m_i}{1-p}\, x_i, \quad m_i \sim \text{Bernoulli}(1-p) \qquad \text{eval: } y_i = x_i$$

Hinton et al. proposed it in 2012, and Srivastava et al. described it in full in 2014. It was one of the techniques that made AlexNet's large fully connected layers trainable without overfitting.

## Why it helps

A large network can memorize the training set by building fragile combinations of units that only work together. When any unit can disappear at any step, the network cannot rely on a single partner unit and has to spread the information across many of them. The learned features end up more redundant and more robust.

A second view: each dropout mask selects a different "thinned" sub-network, and all of them share weights. Training with dropout trains an exponential number of these sub-networks at once, and using the full network at test time approximates averaging their predictions, an ensemble at the cost of one model.

## Why the survivors are scaled by 1/(1−p)

Without scaling, the expected value of each output during training would be $(1-p)\,x_i$, while at test time it would be $x_i$. The next layer would see inputs of a different size in the two modes. Dividing by $(1-p)$ during training keeps the expectation equal to $x_i$:

$$\mathbb{E}[y_i] = (1-p) \cdot \frac{x_i}{1-p} + p \cdot 0 = x_i$$

This is called inverted dropout. The original paper instead multiplied the weights by $(1-p)$ at test time, which gives the same result but makes inference depend on $p$. All modern frameworks use the inverted version, so eval mode is a plain identity.

## Gradient

The gradient flows back only through the elements that were kept, scaled by the same factor $1/(1-p)$. Dropped elements get gradient 0 for that step.

## Typical values and where it is used

- $p = 0.5$ for large fully connected layers, the original recommendation.
- $p = 0.1$ in the original Transformer, applied to attention weights, to the output of each sub-layer and to the embeddings.
- Smaller rates or none in convolutional layers, where neighboring pixels are strongly correlated and dropping single values does little. Spatial dropout (`nn.Dropout2d`) drops entire channels instead.
- Many large language models are pretrained without dropout, since a single pass over a huge dataset gives little chance to overfit. It is still common in fine-tuning on small datasets.

Forgetting `model.eval()` before evaluation is a classic bug: the predictions become noisy and the metrics get worse for no visible reason.

## Monte Carlo dropout

Gal and Ghahramani (2016) showed that keeping dropout active at test time and averaging several forward passes approximates Bayesian inference. The spread of the predictions then gives an estimate of the model's uncertainty.

## In PyTorch

```python
torch.nn.Dropout(p=0.5)                                 # module, respects train()/eval()
torch.nn.functional.dropout(x, p=0.5, training=True)    # functional, you pass the mode
torch.nn.Dropout2d(p=0.5)                               # drops whole channels
```

Docs: [torch.nn.Dropout](https://pytorch.org/docs/stable/generated/torch.nn.Dropout.html)

## References

- G. E. Hinton, N. Srivastava, A. Krizhevsky, I. Sutskever, R. Salakhutdinov. *Improving neural networks by preventing co-adaptation of feature detectors.* arXiv:1207.0580, 2012.
- N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, R. Salakhutdinov. *Dropout: A Simple Way to Prevent Neural Networks from Overfitting.* JMLR 15, 2014.
- Y. Gal, Z. Ghahramani. *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning.* ICML 2016.
