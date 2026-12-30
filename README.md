# pc

Run `uv run main.py` to compare predictive coding and backpropagation on MNIST.

```python
def descend(f, x, lr):
    grad = eqx.filter_grad(f)(x)
    return eqx.apply_updates(x, jax.tree.map(lambda g: -lr * g, grad))


model = eqx.nn.MLP(
    784, 10, 64, 2, use_bias=False, use_final_bias=False, key=jr.key(0)
)
for x, y in train_loader:
    def energy(m, z):
        error, output = pc.energy(z, jax.vmap(m), x)
        return error + loss(output, y).sum()

    # Initialise from the forward pass.
    z = pc.init(jax.vmap(model), x)

    # Infer activations at fixed weights.
    for _ in range(16):
        z = descend(lambda h: energy(model, h), z, lr=0.15)

    # Update the weights at fixed activations.
    model = descend(lambda m: energy(m, z), model, lr=0.1 / len(x))
```
