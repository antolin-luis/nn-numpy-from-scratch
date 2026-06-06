"""
Sequential Model
================
A container that chains layers. This is the "glue" that connects
the pieces defined in layers.py and activations.py.

Theory: docs/theory/00-neuron-and-network.md §3 (network as composition),
        docs/theory/02-backpropagation.md §4 (the reverse sweep)
"""

class Sequential:
    """
    Applies layers in order: x → layer₁ → layer₂ → ... → layerₙ → output

    Forward pass:  left to right
    Backward pass: right to left (reverse order)

    This mirrors the chain rule:
      L = f(gₙ(gₙ₋₁(...g₁(x)...)))
      ∂L/∂x = ∂L/∂gₙ · ∂gₙ/∂gₙ₋₁ · ... · ∂g₁/∂x

    We accumulate the gradient by passing it through each layer's backward()
    in reverse order. Each layer is responsible for:
      1. Updating its own self.grads from the incoming gradient
      2. Returning the gradient to pass further back (∂L/∂input)

    Theory: docs/theory/00-neuron-and-network.md §3 (composition),
            docs/theory/02-backpropagation.md §4 (forward/backward sweep)
    """

    def __init__(self, layers):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def train(self):
        """Set all layers to training mode (affects Dropout, BatchNorm)."""
        for layer in self.layers:
            layer.training = True

    def eval(self):
        """Set all layers to inference mode (disables Dropout, uses running stats)."""
        for layer in self.layers:
            layer.training = False

    def parameters(self):
        """
        Return list of (layer, param_name) pairs for all learnable parameters.

        Used by optimizers to iterate over all weights and biases.
        Returns a list (not a generator) so it can be iterated multiple times.
        """
        result = []
        for layer in self.layers:
            for name in layer.params:
                result.append((layer, name))
        return result

    def __repr__(self):
        lines = ['Sequential(']
        for i, layer in enumerate(self.layers):
            lines.append(f'  ({i}) {layer.__class__.__name__}')
        lines.append(')')
        return '\n'.join(lines)
