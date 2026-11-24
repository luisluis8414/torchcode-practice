# Gradient accumulation

Gradient accumulation lets you train with a batch size that does not fit into GPU memory. The large batch is split into $k$ micro-batches. Each one goes through forward and backward, the gradients are summed in `.grad`, and the optimizer takes a single step at the end. The memory cost is that of one micro-batch, while the update is that of the full batch.

$$\text{effective batch size} = \text{micro-batch size} \times k \;(\times \text{number of GPUs})$$

## Why the result is the same

For a mean-reduced loss over a batch of $N = k \cdot m$ examples split into $k$ chunks of size $m$:

$$\nabla \frac{1}{N}\sum_{i=1}^{N} \ell_i = \frac{1}{k}\sum_{j=1}^{k} \nabla \underbrace{\frac{1}{m}\sum_{i \in \text{chunk } j} \ell_i}_{\text{loss of micro-batch } j}$$

The gradient of a sum is the sum of the gradients, so backpropagating each micro-batch loss divided by $k$ and letting PyTorch add the results gives exactly the full-batch gradient. Without the $1/k$, the gradient would be $k$ times too large, which is like silently multiplying the learning rate by $k$.

The equivalence only holds exactly when the micro-batches have the same size. With uneven chunks, or with a loss summed over tokens of varying count (common for language models with padding), the scaling has to use the true number of examples or tokens instead of $k$.

## When it is used

- Fine-tuning large models (LLMs, VLAs, diffusion policies) on a single GPU, where only a few examples fit in memory but training needs an effective batch size of 32 to 256 or more for stable gradients.
- Reproducing a paper's hyperparameters on smaller hardware. Learning rate and batch size are tuned together, so keeping the effective batch size lets you keep the learning rate.
- Large-batch RL algorithms, where many rollout samples are combined into one policy update.

The price is time: $k$ micro-batches take about $k$ times as long as one, so accumulation trades speed for memory. Mixed precision and activation checkpointing are the other usual tools for fitting a larger batch.

## Pitfalls

- BatchNorm computes its statistics per micro-batch, so with accumulation it sees small batches and behaves differently from true large-batch training. LayerNorm and RMSNorm do not depend on the batch and are unaffected.
- With `DistributedDataParallel`, every `backward()` triggers a gradient all-reduce across GPUs. Wrapping all but the last micro-batch in `model.no_sync()` avoids paying for $k$ synchronizations per step.
- Gradient clipping (task 21), learning-rate scheduling (task 30) and logging belong after the last micro-batch, once per optimizer step, not once per micro-batch.
- Forgetting `zero_grad()` at the start mixes the previous step's gradients into the new one.

## In practice

```python
accum_steps = 8
optimizer.zero_grad()
for i, (x, y) in enumerate(loader):
    loss = loss_fn(model(x), y) / accum_steps
    loss.backward()
    if (i + 1) % accum_steps == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
```

Hugging Face's `Trainer` and Accelerate expose this as `gradient_accumulation_steps`, and PyTorch Lightning as `accumulate_grad_batches`.

## References

- PyTorch docs: [Automatic differentiation package, gradient accumulation semantics](https://pytorch.org/docs/stable/notes/autograd.html)
- P. Goyal et al. *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour.* arXiv:1706.02677, 2017 (how batch size and learning rate interact).
