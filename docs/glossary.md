# Glossary

Concise definitions for the terms used throughout this codebase. Where a term is
explored in depth somewhere, the source file is named.

---

**Activation function** — a non-linear function applied element-wise after a
linear layer (`ReLU`, `Sigmoid`, `Tanh`, …). Without it, stacking linear layers
collapses to a single linear layer. See `nn/activations.py` and
[`theory/03-activations.md`](theory/03-activations.md).

**Backpropagation** — reverse-mode automatic differentiation: computing
`∂loss/∂θ` for every parameter in one backward sweep using the chain rule. See
[`backpropagation.md`](backpropagation.md) and
[`theory/02-backpropagation.md`](theory/02-backpropagation.md).

**Batch** — the group of samples processed together in one forward/backward pass.
"Mini-batch" training uses batches much smaller than the full dataset.

**Batch normalization** — normalizes each feature across the batch to ~N(0,1),
then re-scales with learnable `gamma`/`beta`. Stabilizes and speeds up training.
See `BatchNorm1d` in `nn/layers.py` and [`theory/06-layers.md`](theory/06-layers.md).

**Bias** — the additive constant `b` in `z = wᵀx + b`; lets a neuron shift its
activation threshold independently of its inputs.

**Cross-entropy** — the standard classification loss; measures the distance
between the predicted probability distribution and the true (one-hot) one. See
`nn/loss.py` and [`theory/05-losses.md`](theory/05-losses.md).

**Dropout** — regularization that randomly zeros a fraction of activations during
training so neurons can't co-adapt. "Inverted" dropout scales survivors by
`1/keep_prob` so inference needs no change. See `Dropout` in `nn/layers.py` and
[`theory/06-layers.md`](theory/06-layers.md).

**EMA (exponential moving average)** — a running average that weights recent
values more than old ones: `s ← β·s + (1−β)·new`. Used for BatchNorm running
statistics and inside the optimizers.

**Epoch** — one full pass over the entire training set (many batches /
iterations).

**Fan-in / fan-out** — the number of inputs (`fan_in`) and outputs (`fan_out`) of
a layer. Weight initializers scale variance by these to keep signals stable. See
`nn/initializers.py` and [`theory/04-initialization.md`](theory/04-initialization.md).

**Forward pass** — running data through the network left to right to produce a
prediction (and caching whatever the backward pass will need).

**Gradient** — the vector of partial derivatives of the loss with respect to a
set of values; points in the direction of steepest increase, so we step in the
*negative* gradient direction.

**Gradient check** — verifying an analytical gradient against a numerical one
(centered finite differences). The gold standard for catching backprop bugs. See
`tests/grad_check.py` and [`theory/02-backpropagation.md`](theory/02-backpropagation.md) §7.

**He initialization** — weight init with `std = sqrt(2/fan_in)`, tuned for ReLU
networks (which zero out ~half their activations). See `nn/initializers.py` and
[`theory/04-initialization.md`](theory/04-initialization.md).

**Iteration / step** — one parameter update, i.e. one batch's
forward → backward → optimizer step. `iterations per epoch = ⌈N / batch_size⌉`.

**Learning rate (lr)** — the step size in gradient descent: `θ ← θ − lr·g`. Too
large diverges; too small crawls. Schedulers decay it over time — see
`nn/schedulers.py` and [`theory/08-lr-scheduling.md`](theory/08-lr-scheduling.md).

**Logit** — a raw, pre-softmax/pre-sigmoid score. Can be any real number. Softmax
or sigmoid turns logits into probabilities. The fused `CategoricalCrossEntropy`
consumes logits directly.

**Loss function** — a scalar measure of how wrong a prediction is; the quantity
training minimizes. See `nn/loss.py` and [`theory/05-losses.md`](theory/05-losses.md).

**MSE (mean squared error)** — regression loss, the mean of squared
prediction errors. See `MSE` in `nn/loss.py` and [`theory/05-losses.md`](theory/05-losses.md) §2.

**One-hot encoding** — representing class `k` (out of `C`) as a length-`C` vector
that is 1 at index `k` and 0 elsewhere. See `one_hot` in `nn/loss.py` and
[`theory/05-losses.md`](theory/05-losses.md) §5.

**Optimizer** — the rule that turns gradients into parameter updates (`SGD`,
`SGDMomentum`, `RMSProp`, `Adam`). See `nn/optimizers.py` and
[`theory/07-optimization.md`](theory/07-optimization.md).

**Overfitting** — when a model fits training data well but generalizes poorly
(large train/test gap). Dropout, L2 regularization, and more data combat it.

**Parameter** — a learnable value updated during training (weights `W`, biases
`b`, BatchNorm `gamma`/`beta`). Stored in each layer's `params` dict.

**Pre-activation** — the linear output `z = X@W + b` *before* the activation
function is applied. Often denoted `z`; the activation output is `a`.

**Regularization** — anything that discourages overfitting by constraining the
model: L2 weight penalty (`dW += λ·W`, see `Dense`), dropout, etc. See
[`theory/09-regularization.md`](theory/09-regularization.md).

**ReLU** — `max(0, x)`. The default hidden-layer activation: cheap, sparse, and
no vanishing gradient for active neurons. Its weakness ("dying ReLU") motivates
`LeakyReLU`. See `nn/activations.py` and [`theory/03-activations.md`](theory/03-activations.md) §2.

**Saturation** — when an activation is pushed into a flat region (e.g. sigmoid at
large `|x|`) where its gradient ≈ 0, stalling learning.

**Softmax** — turns a vector of logits into a probability distribution
(positive, sums to 1). Fused with cross-entropy for a clean `(ŷ−y)` gradient.

**Tensor** — here, just a NumPy n-dimensional array. Convention in this library:
rows are samples, columns are features, so most arrays are `(batch, features)`.

**Vanishing / exploding gradients** — gradients that shrink toward 0 or blow up
as they propagate through many layers, caused by poor initialization or
saturating activations. The motivation for He/Xavier init and BatchNorm. See
`nn/initializers.py` and [`theory/04-initialization.md`](theory/04-initialization.md).

**Weight** — a learnable multiplicative parameter `W` connecting inputs to
outputs in a `Dense` layer.

**Xavier (Glorot) initialization** — weight init with variance
`2/(fan_in+fan_out)`, tuned for Sigmoid/Tanh networks. See `nn/initializers.py` and
[`theory/04-initialization.md`](theory/04-initialization.md).
