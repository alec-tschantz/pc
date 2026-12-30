"""Character-level nanoGPT on Tiny Shakespeare."""

import sys
from functools import partial
from pathlib import Path
from urllib.request import urlretrieve

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from equinox import nn
from jax import lax, vmap
from jax import random as jr

import pc

B, T, D, H, L = 64, 256, 384, 6, 6
GPU = jax.default_backend() == "gpu"
drop = nn.Dropout(0.2)
loss = optax.softmax_cross_entropy_with_integer_labels


def _flash(att, x):
    def project(layer):
        return vmap(layer)(x).reshape(T, H, D // H).astype(jnp.bfloat16)

    q, k, v = map(project, (att.query_proj, att.key_proj, att.value_proj))
    y = jax.nn.dot_product_attention(q, k, v, is_causal=True, implementation="cudnn")
    return vmap(att.output_proj)(y.reshape(T, D).astype(x.dtype))


class GPT(eqx.Module):
    """Pre-norm transformer with tied embeddings."""

    token: jax.Array
    pos: jax.Array
    blocks: tuple
    norm: nn.LayerNorm

    def __init__(self, key):
        keys = iter(jr.split(key, 2 + 8 * L))

        def weight(shape, scale=1.0):
            return 0.02 * scale * jr.normal(next(keys), shape)

        def block():
            att = nn.MultiheadAttention(H, D, dropout_p=0.2, key=next(keys))
            gelu = partial(jax.nn.gelu, approximate=False)
            mlp = nn.MLP(D, D, 4 * D, 1, gelu, use_bias=False, use_final_bias=False, key=next(keys))

            def init(w):
                if not eqx.is_array(w):
                    return w
                residual = w is att.output_proj.weight or w is mlp.layers[-1].weight
                return weight(w.shape, (2 * L) ** -0.5 if residual else 1)

            att, mlp = jax.tree.map(init, (att, mlp))
            return nn.LayerNorm(D, use_bias=False), att, nn.LayerNorm(D, use_bias=False), mlp

        self.token, self.pos = weight((65, D)), weight((T, D))
        self.blocks = tuple(block() for _ in range(L))
        self.norm = nn.LayerNorm(D, use_bias=False)

    def __call__(self, tokens, key=None):
        test = key is None
        keys = iter([None] * (3 * L + 1) if test else jr.split(key, 3 * L + 1))
        mask = jnp.tril(jnp.ones((T, T), bool))
        x = drop(self.token[tokens] + self.pos, key=next(keys), inference=test)
        for n1, att, n2, mlp in self.blocks:
            h = vmap(n1)(x)
            k = next(keys)
            h = _flash(att, h) if test and GPU else att(h, h, h, mask=mask, key=k, inference=test)
            x = x + drop(h, key=next(keys), inference=test)
            x = x + drop(vmap(mlp)(vmap(n2)(x)), key=next(keys), inference=test)
        return self.readout(x)

    def readout(self, x):
        """Project through the tied token table."""
        return jnp.einsum("td,vd->tv", vmap(self.norm)(x), self.token)


def objective(model, x, y, key, mode):
    """Infer activations, then learn at fixed activations."""
    if mode == "bp":
        return loss(model(x, key), y).mean()

    def energy(z):
        error, output = pc.energy(z, model, x, key)
        return error + loss(output, y).sum()

    def update(_, z):
        return jax.tree.map(lambda a, g: a - 1e-6 * g, z, eqx.filter_grad(energy)(z))

    z = lax.fori_loop(0, 16, update, pc.init(model, x, key))
    return energy(lax.stop_gradient(z)) / T


def _batch(data, key):
    i = jr.randint(key, (B, 1), 0, len(data) - T) + jnp.arange(T)
    return data[i], data[i + 1]


def _data():
    path = Path("data/input.txt")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/"
        urlretrieve(url + "input.txt", path)
    text = path.read_text(encoding="utf-8")
    vocab = {c: i for i, c in enumerate(sorted(set(text)))}
    return jnp.split(jnp.array([vocab[c] for c in text]), [int(0.9 * len(text))])


def _optimizer():
    schedule = optax.warmup_cosine_decay_schedule(1e-3 / 101, 1e-3, 100, 5000, end_value=1e-4)
    adam = optax.adamw(
        schedule, b2=0.99, weight_decay=0.1, mask=lambda m: jax.tree.map(lambda p: p.ndim >= 2, m)
    )
    return optax.chain(optax.clip_by_global_norm(1.0), adam)


def main(mode="pc"):
    """Train on random windows of Tiny Shakespeare."""
    if mode not in ("bp", "pc"):
        raise ValueError("Choose bp or pc")
    train, val = _data()
    params, static = eqx.partition(GPT(jr.key(1337)), eqx.is_inexact_array)
    tx = _optimizer()
    state = tx.init(params)

    @eqx.filter_grad
    def grad(p, batch):
        model = eqx.combine(p, static)
        x, y, key = batch
        return vmap(objective, (None, 0, 0, 0, None))(model, x, y, key, mode).mean()

    def step(carry, key):
        p, s = carry
        sample, dropout = jr.split(key)
        x, y = _batch(train, sample)
        batch = (x, y, jr.split(dropout, B))
        size = 8 if mode == "pc" else B
        chunks = jax.tree.map(lambda a: a.reshape(-1, size, *a.shape[1:]), batch)
        gs = lax.map(partial(grad, p), chunks)
        g = jax.tree.map(lambda a: a.mean(0), gs)
        updates, s = tx.update(g, s, p)
        return (eqx.apply_updates(p, updates), s), None

    @jax.jit
    def epoch(carry, keys, eval_key):
        (p, s), _ = lax.scan(step, carry, keys)

        def score(key):
            x, y = _batch(val, key)
            return loss(vmap(eqx.combine(p, static))(x), y).mean()

        return (p, s), lax.map(score, jr.split(eval_key, 200)).mean()

    keys = jr.split(jr.key(1338), (20, 250))
    for i, batch_keys in enumerate(keys, 1):
        (params, state), value = epoch((params, state), batch_keys, jr.key(100000 + i * 250))
        print(i * 250, float(value))


if __name__ == "__main__":
    main(*sys.argv[1:])
