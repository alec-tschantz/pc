# pc

Run `uv run main.py` to compare predictive coding and backpropagation on MNIST.

```python
model = eqx.nn.MLP(
    784, 10, 128, 2, use_bias=False, use_final_bias=False, key=jr.key(0)
)
adam = optax.adam(1e-3)
state = adam.init(eqx.filter(model, eqx.is_inexact_array))

for x, y in train_loader:
    def energy(m, z):
        error, output = jax.vmap(pc.energy, (0, None, 0))(z, m, x)
        return (error + loss(output, y)).sum()

    # Initialise from the forward pass.
    z = jax.vmap(pc.init, (None, 0))(model, x)

    # Infer activations at fixed weights.
    for _ in range(16):
        dz = eqx.filter_grad(lambda h: energy(model, h))(z)
        z = jax.tree.map(lambda a, g: a - 0.1 * g, z, dz)

    # Update the weights at fixed activations.
    dw = eqx.filter_grad(lambda m: energy(m, z) / len(x))(model)
    updates, state = adam.update(dw, state)
    model = eqx.apply_updates(model, updates)
```
