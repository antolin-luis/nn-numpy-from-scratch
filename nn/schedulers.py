"""
Learning Rate Schedulers
========================
A scheduler adjusts an optimizer's learning rate over the course of training.

Why decay the learning rate?
  Early in training you want large steps to move quickly toward a good region
  of the loss landscape. Later you want small steps to settle into a minimum
  without overshooting and bouncing around it. A fixed learning rate forces a
  single compromise; decaying it gives you the best of both.

Interface (mirrors the optimizers):
  step()  → update optimizer.lr in place; call once per epoch (or per step)

Each scheduler holds a reference to an optimizer and mutates its `.lr`
attribute directly. The optimizers (SGD, Adam, ...) all read `self.lr` on every
`step()`, so the change takes effect immediately on the next parameter update.

Theory: docs/theory/08-lr-scheduling.md
"""


class StepLR:
    """
    Step decay: multiply the learning rate by `gamma` every `step_size` epochs.

      lr_t = lr_0 · gamma^{⌊t / step_size⌋}

    Example (lr_0=0.1, step_size=10, gamma=0.5):
      epochs  0– 9 → lr = 0.1
      epochs 10–19 → lr = 0.05
      epochs 20–29 → lr = 0.025
      ...

    This is the classic "drop the LR by 10× every N epochs" schedule used in
    many image-classification papers (there gamma=0.1).

    Theory: docs/theory/08-lr-scheduling.md §2 (StepLR)
    """

    def __init__(self, optimizer, step_size, gamma=0.1):
        self.optimizer = optimizer
        self.step_size = step_size
        self.gamma = gamma
        self.base_lr = optimizer.lr
        self.last_epoch = 0

    def step(self):
        """Advance one epoch and update the optimizer's learning rate."""
        self.last_epoch += 1
        # Recompute from base_lr (not multiplicatively) to avoid float drift.
        decay = self.gamma ** (self.last_epoch // self.step_size)
        self.optimizer.lr = self.base_lr * decay


class ExponentialLR:
    """
    Exponential decay: multiply the learning rate by `gamma` every epoch.

      lr_t = lr_0 · gamma^t

    Smoother than StepLR — the rate shrinks a little after every epoch rather
    than dropping in discrete jumps. Use gamma close to 1 (e.g. 0.95–0.99) so
    the decay is gradual.

    Theory: docs/theory/08-lr-scheduling.md §3 (ExponentialLR)
    """

    def __init__(self, optimizer, gamma=0.95):
        self.optimizer = optimizer
        self.gamma = gamma
        self.base_lr = optimizer.lr
        self.last_epoch = 0

    def step(self):
        """Advance one epoch and update the optimizer's learning rate."""
        self.last_epoch += 1
        self.optimizer.lr = self.base_lr * (self.gamma ** self.last_epoch)
