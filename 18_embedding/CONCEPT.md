# Embeddings

An embedding layer is a lookup table that maps discrete IDs (words, tokens, user IDs, product categories) to dense vectors of real numbers. The table has shape `(num_embeddings, embedding_dim)`, row $i$ is the vector for ID $i$, and the rows are learned by gradient descent like any other weight.

## Why not feed the IDs directly

A neural network needs numbers it can do arithmetic on. Feeding in the raw ID would imply that token 500 is "bigger" than token 3, which is meaningless. A one-hot vector of length $V$ fixes that but is huge, and all one-hot vectors are equally far apart, so the input says nothing about which tokens are similar.

An embedding gives every ID a short vector (typically 64 to a few thousand dimensions) whose position the model can learn. Tokens that are used in similar contexts end up with similar vectors, so what the model learns for one transfers to the others.

## Lookup is a matrix product with a one-hot vector

If $e_i$ is the one-hot vector for ID $i$ and $W$ is the embedding table, then

$$e_i^\top W = W_{i,:}$$

So an embedding layer is mathematically a linear layer without bias applied to one-hot inputs. Indexing gives the same result without building the one-hot vector or doing the multiplication, which is why it is implemented as a lookup.

This also explains the gradient: only the rows that were looked up receive a gradient, and every other row gets zero. For huge vocabularies, `nn.Embedding(sparse=True)` returns sparse gradients so the optimizer touches only those rows.

## Where embeddings are used

- Word embeddings such as word2vec (Mikolov et al., 2013) and GloVe were trained on their own and then reused. They showed that directions in the space carry meaning, the famous example being vec("king") − vec("man") + vec("woman") ≈ vec("queen").
- In Transformers and LLMs, the first layer is a token embedding of shape `(vocab_size, d_model)`. GPT-2 small has 50,257 × 768, about 38.6 million parameters in this table alone.
- Learned positional embeddings (as in BERT and GPT-2) are a second table indexed by position instead of token ID. Task 24 (RoPE) covers an alternative.
- Recommender systems keep one embedding per user and per item.
- In robotics and RL, discrete actions, task IDs or skill labels are often embedded the same way before being fed to a policy.

## Weight tying

Many language models reuse the token embedding matrix as the weights of the output layer that predicts the next token (Press and Wolf, 2017). The input and output sides then share one representation of each token, which saves parameters and usually improves perplexity.

## Initialization

`nn.Embedding` initializes its table from $\mathcal{N}(0, 1)$. Transformer implementations often use a smaller standard deviation (GPT-2 uses 0.02) or scale the embeddings by $\sqrt{d_\text{model}}$, as in the original Transformer.

## In PyTorch

```python
emb = torch.nn.Embedding(num_embeddings=50_000, embedding_dim=512, padding_idx=0)
emb(token_ids)                                   # (B, T) -> (B, T, 512)
torch.nn.functional.embedding(token_ids, weight) # functional version
torch.nn.Embedding.from_pretrained(vectors)      # load a fixed pretrained table
```

`padding_idx` keeps that row at zero and excludes it from gradient updates.

Docs: [torch.nn.Embedding](https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html)

## References

- T. Mikolov, K. Chen, G. Corrado, J. Dean. *Efficient Estimation of Word Representations in Vector Space.* arXiv:1301.3781, 2013.
- O. Press, L. Wolf. *Using the Output Embedding to Improve Language Models.* EACL 2017.
- A. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017, section 3.4.
