# pc

Train on Tiny Shakespeare with `uv run main.py pc` or `uv run main.py bp`. Add `--extra gpu` after `uv run` for CUDA.

One epoch with a batched loss and simple gradient descent looks like this. [main.py](main.py) uses JIT and AdamW for the weights.

```python
def descend(f, x, lr):
    grad = eqx.filter_grad(f)(x)
    return eqx.apply_updates(x, jax.tree.map(lambda g: -lr * g, grad))


model = MyTransformer(key=jr.key(0))
for x, y in train_loader:
    def energy(m, z):
        error, output = pc.energy(z, jax.vmap(m), x)
        return error + loss(output, y)

    z = pc.init(jax.vmap(model), x)
    for _ in range(16):
        z = descend(lambda h: energy(model, h), z, lr=1e-6)
    model = descend(lambda m: energy(m, z), model, lr=1e-3)
```
