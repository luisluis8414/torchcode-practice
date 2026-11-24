# 31 · Gradient accumulation

Difficulty: Easy · Original: [templates/31_gradient_accumulation.ipynb](https://github.com/duoan/TorchCode/blob/master/templates/31_gradient_accumulation.ipynb)

Implement one training step with gradient accumulation. Instead of one large batch, the step receives a list of small micro-batches. It runs forward and backward on each of them, lets the gradients add up, and then updates the weights once. The result must be the same update as a single step on all micro-batches concatenated. Background is in [CONCEPT.md](CONCEPT.md).

## Signature

```python
def accumulated_step(model, optimizer, loss_fn, micro_batches) -> float:
    # micro_batches: list of (input, target) tuples
    # returns: the loss of the whole step as a Python float
```

## Algorithm

1. Zero the gradients once, before the loop.
2. For each `(x, y)` in `micro_batches`: compute `loss_fn(model(x), y)`, divide it by `len(micro_batches)`, call `backward()` on it.
3. Call `optimizer.step()` once.
4. Return the sum of the scaled losses, which is the average loss over the micro-batches.

## Rules

- One optimizer step per call, no matter how many micro-batches there are.
- The weight update must match one step on the concatenated batch (for equally sized micro-batches and a mean-reduced loss).
- The return value is a `float`, not a tensor.

## How to test

Write the implementation in [gradient_accumulation.py](gradient_accumulation.py), then run from the repository root:

```bash
uv run pytest 31_gradient_accumulation
```

The tests compare the weights after your step with a reference model trained on the full batch, check that a positive `float` is returned, and check that the weights actually change.

## PyTorch functions you will need

### The basic training step

```python
optimizer.zero_grad()      # reset .grad of all parameters
output = model(x)          # forward pass
loss = loss_fn(output, y)  # scalar tensor
loss.backward()            # compute gradients, ADD them to p.grad
optimizer.step()           # update parameters using p.grad
```

These are the five lines of almost every PyTorch training loop. The detail this task builds on is that `backward()` adds to `.grad` and never overwrites it. Calling `backward()` several times without `zero_grad()` in between sums the gradients.

```python
w = torch.tensor([1.], requires_grad=True)
(w * 2).backward()
(w * 3).backward()
w.grad        # tensor([5.])  <- 2 + 3
```

Docs: [Optimizer.zero_grad](https://pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html), [Optimizer.step](https://pytorch.org/docs/stable/generated/torch.optim.Optimizer.step.html), [Tensor.backward](https://pytorch.org/docs/stable/generated/torch.Tensor.backward.html), [Training loop tutorial](https://pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)

### Loss functions: `nn.MSELoss`

```python
loss_fn = nn.MSELoss()          # reduction="mean" by default
loss_fn(prediction, target)     # 0-dim tensor
```

The tests use mean squared error. With the default `reduction="mean"`, the loss of a batch is the average over its elements. This is why the micro-batch losses have to be divided by their number: averaging the averages of equally sized chunks gives the average of the whole batch.

```python
nn.MSELoss()(torch.tensor([1., 3.]), torch.tensor([0., 0.]))   # tensor(5.)  = (1 + 9) / 2
```

Docs: [torch.nn.MSELoss](https://pytorch.org/docs/stable/generated/torch.nn.MSELoss.html)

### Loss value as a number: `.item()`

```python
loss.item()      # Python float
```

Use `.item()` to add up the loss for reporting. Adding the tensors themselves (`total = total + loss`) keeps every micro-batch's computation graph alive until `total` is freed, which wastes memory.

Docs: [Tensor.item](https://pytorch.org/docs/stable/generated/torch.Tensor.item.html)

## Hint

<details>
<summary>Show hint</summary>

Zero grads once. For each micro-batch: forward, loss/n_batches, backward. Then optimizer.step(). The loss scaling ensures accumulated grads match a single large batch.

</details>
