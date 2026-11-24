# Gradient clipping

Gradient clipping limits how large a single update step can be. Before the optimizer step, the gradient is checked, and if it is too large it is shrunk. The most common form, clipping by global norm, treats all gradients of the model as one vector $g$ and rescales it when its length exceeds a threshold $c$:

$$g \leftarrow g \cdot \min\left(1, \frac{c}{\|g\|}\right)$$

Small gradients are unchanged. Large gradients keep their direction but get length $c$.

## Why it is needed

Gradient descent assumes the loss is roughly smooth near the current weights, so a step in the direction of the negative gradient makes it smaller. Some loss surfaces have steep cliffs: a tiny change in the weights causes a huge change in the loss. On such a cliff the gradient becomes enormous, and a normal learning rate times that gradient throws the weights far away, often into a region where the loss is `NaN` and training never recovers.

Pascanu, Mikolov and Bengio (2013) analyzed this for recurrent networks, where repeatedly multiplying by the same weight matrix makes exploding gradients common, and proposed norm clipping as the fix. Clipping does nothing in normal steps and only intervenes on the rare outliers.

## Clipping by norm vs. by value

- Clipping by norm rescales the whole gradient vector. The direction is preserved, and only the step size changes.
- Clipping by value (`clip_grad_value_`) clamps every element to $[-c, c]$ independently. This changes the direction, because large components are cut while small ones are not.

Norm clipping is the default almost everywhere. Using the global norm over all parameters (instead of clipping each parameter separately) also keeps the relative sizes of the updates between layers.

## Typical values

- Transformer and LLM training commonly uses `max_norm = 1.0` (GPT-3 and LLaMA, for example).
- In reinforcement learning, Stable-Baselines3's PPO defaults to `max_grad_norm = 0.5`. RL gradients are noisy and a single bad batch can destroy a policy, so clipping is close to universal there.
- RNNs and LSTMs often use values between 1 and 10.

Logging the total norm before clipping, which the function returns, is a useful diagnostic. Loss spikes in large-model training usually show up first as spikes in the gradient norm.

## Where it fits in a training loop

```python
optimizer.zero_grad()
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

It goes after `backward()`, once all gradients exist, and before `step()`. With gradient accumulation (task 31) it is applied once, after the last micro-batch. With mixed-precision training and a `GradScaler`, the gradients have to be unscaled first (`scaler.unscale_(optimizer)`), otherwise the threshold is applied to the scaled values.

Adaptive optimizers like Adam already normalize each parameter's step by a running estimate of its gradient magnitude, but a sudden spike still gets through before those estimates catch up. Clipping and Adam are therefore used together.

## In PyTorch

```python
torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type=2.0)   # returns total norm
torch.nn.utils.clip_grad_value_(parameters, clip_value)
```

Docs: [clip_grad_norm_](https://pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)

## References

- R. Pascanu, T. Mikolov, Y. Bengio. *On the difficulty of training recurrent neural networks.* ICML 2013.
- T. Brown et al. *Language Models are Few-Shot Learners.* NeurIPS 2020, appendix B (GPT-3 training details).
