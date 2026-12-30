# pc

Predictive coding in 50 lines of JAX.

```python
import equinox as eqx
import jax
import optax

import pc


def gradients(model, x, y):
    def energy(m, z):
        error, output = pc.energy(z, m, x)
        return error + optax.softmax_cross_entropy_with_integer_labels(output, y)

    # Infer activations at fixed weights.
    z = pc.init(model, x)
    for _ in range(16):
        dz = eqx.filter_grad(lambda h: energy(model, h))(z)
        z = jax.tree.map(lambda a, g: a - 0.1 * g, z, dz)

    # Differentiate at fixed activations.
    return eqx.filter_grad(energy)(model, z)
```

Run `uv run main.py` for the [MNIST comparison](main.py).
