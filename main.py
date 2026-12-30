"""Predictive coding and backpropagation on MNIST."""

from pathlib import Path
from urllib.request import urlretrieve

import equinox as eqx
import jax
import numpy as np
import optax
from jax import random as jr

import pc

loss = optax.softmax_cross_entropy_with_integer_labels


def mnist():
    """Load the standard training and test splits."""
    path = Path.home() / ".keras/datasets/mnist.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz", path)
    with np.load(path) as data:

        def split(name):
            x = data[f"x_{name}"].reshape(-1, 784).astype(np.float32) / 255
            return jax.device_put((x, data[f"y_{name}"]))

        return split("train"), split("test")


def energy(z, model, x, y):
    """Add the task loss to the prediction errors."""
    error, output = pc.energy(z, model, x)
    return error + loss(output, y)


def predictive(model, x, y):
    """Infer activations before taking the weight gradient."""

    def update(_, z):
        grad = eqx.filter_grad(energy)(z, model, x, y)
        return jax.tree.map(lambda a, g: a - 0.15 * g, z, grad)

    z = jax.lax.fori_loop(0, 16, update, pc.init(model, x))
    return energy(jax.lax.stop_gradient(z), model, x, y)


@eqx.filter_jit
def epoch(model, objective, data, key):
    """Run one shuffled epoch of minibatch gradient descent."""
    x, y = data
    params, static = eqx.partition(model, eqx.is_inexact_array)
    batched = jax.vmap(objective, (None, 0, 0))

    def step(p, idx):
        def mean_loss(q):
            return batched(eqx.combine(q, static), x[idx], y[idx]).mean()

        grad = eqx.filter_grad(mean_loss)(p)
        return jax.tree.map(lambda a, g: a - 0.1 * g, p, grad), None

    batches = jr.permutation(key, len(x)).reshape(-1, 200)
    params, _ = jax.lax.scan(step, params, batches)
    return eqx.combine(params, static)


def main():
    """Compare both methods from the same initialisation."""
    train, (x, y) = mnist()
    initial = eqx.nn.MLP(784, 10, 64, 2, use_bias=False, use_final_bias=False, key=jr.key(0))
    for name, objective in [("pc", predictive), ("bp", lambda m, x, y: loss(m(x), y))]:
        model = initial
        for i in range(5):
            model = epoch(model, objective, train, jr.key(i + 1))
            accuracy = (jax.vmap(model)(x).argmax(-1) == y).mean()
            print(name, i + 1, f"{accuracy:.2%}")


if __name__ == "__main__":
    main()
