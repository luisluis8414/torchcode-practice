# GELU: the Gaussian Error Linear Unit

$$\text{GELU}(x) = x \cdot \Phi(x)$$

$\Phi(x) = P(Z \le x)$ for $Z \sim \mathcal{N}(0, 1)$ is the standard normal CDF. GELU multiplies the input by the probability that a standard normal variable is smaller than it. Large positive inputs are multiplied by almost 1 and pass through, large negative inputs are multiplied by almost 0 and vanish, and in between the transition is smooth.

Hendrycks and Gimpel proposed it in 2016. It became the default activation in BERT and the GPT models and is still the standard activation in Vision Transformers and many other Transformer variants.

## How it compares to ReLU

ReLU (task 01) multiplies $x$ by a hard gate: 1 if $x > 0$, else 0. GELU replaces that gate with the smooth $\Phi(x)$. The two functions are nearly identical for $|x| > 3$ and differ around zero:

| $x$ | −2 | −1 | −0.5 | 0 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|---|---|
| ReLU | 0 | 0 | 0 | 0 | 0.5 | 1 | 2 |
| GELU | −0.045 | −0.159 | −0.154 | 0 | 0.346 | 0.841 | 1.955 |

Two properties follow from the smooth gate:

- GELU is differentiable everywhere, including at 0, which helps optimizers that rely on smooth curvature.
- It is not monotonic. It dips to a minimum of about −0.17 near $x \approx -0.75$ and lets small negative values through. Negative inputs still get a non-zero gradient, so units do not die the way ReLU units can.

## The motivation in the paper

The authors connected GELU to dropout (task 17). Dropout multiplies an input by a random 0 or 1 that does not depend on the input. GELU multiplies it by a 0/1 mask $m \sim \text{Bernoulli}(\Phi(x))$ whose probability depends on the input itself, and then takes the expected value: $\mathbb{E}[m \cdot x] = \Phi(x)\,x$. Inputs that are large compared to the others are more likely to be kept.

## The tanh approximation

Before `erf` was fast on GPUs, GELU was computed with

$$\text{GELU}(x) \approx 0.5\,x\left(1 + \tanh\left(\sqrt{2/\pi}\,\left(x + 0.044715\,x^3\right)\right)\right)$$

The maximum error is about $5 \times 10^{-4}$. The original GPT-2 code uses this version, so models trained with it should be run with it as well, which is why PyTorch offers `F.gelu(x, approximate="tanh")`. A cheaper approximation, $x \cdot \sigma(1.702\,x)$, is close to SiLU / Swish.

## Related activations

- SiLU / Swish: $x \cdot \sigma(x)$, very similar in shape, used in EfficientNet and in many recent LLMs.
- SwiGLU and GeGLU (Shazeer, 2020) use the activation as a gate on a second linear projection: $\text{SiLU}(xW) \odot xV$. LLaMA, Mistral and many other current LLMs use SwiGLU in their feed-forward blocks (see task 15, MLP).

## In PyTorch

```python
torch.nn.functional.gelu(x)                       # exact (erf)
torch.nn.functional.gelu(x, approximate="tanh")   # tanh approximation
torch.nn.GELU()                                   # module, also takes approximate=
```

Docs: [torch.nn.GELU](https://pytorch.org/docs/stable/generated/torch.nn.GELU.html)

## References

- D. Hendrycks, K. Gimpel. *Gaussian Error Linear Units (GELUs).* arXiv:1606.08415, 2016.
- J. Devlin, M.-W. Chang, K. Lee, K. Toutanova. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL 2019.
- N. Shazeer. *GLU Variants Improve Transformer.* arXiv:2002.05202, 2020.
