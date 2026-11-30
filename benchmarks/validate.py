"""Workloads of the ``validation`` suite: does neural-cost predict real runtimes?

For each framework and device the suite (``benchmarks/suites/validation.py``)

1. calibrates achievable FLOP/s, bandwidth and dispatch overhead with
   microbenchmarks that never touch the evaluated models;
2. traces and times the MLP, CNN, LSTM and Transformer workloads built here;
3. checks every measurement against its roofline lower bound and reports a
   *zero-shot* prediction (calibration only), an *op-replay* prediction (each
   captured op timed alone, then composed) and a leave-one-out fitted cost model.

Run it with the other benchmarks::

    python benchmarks/run.py --suites validation [--quick] [--fail-on-violation]

``python benchmarks/validate.py [args]`` is the same command.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from neural_cost import Workload  # noqa: E402

#: (family, widths/sizes, batches) of each framework's workloads, full and quick.
#: JAX has no hand-written CNN or LSTM: its section covers MLP and Transformer.
FAMILIES = {
    "torch": ("mlp", "cnn", "lstm", "transformer"),
    "jax": ("mlp", "transformer"),
    "tensorflow": ("mlp", "cnn", "lstm", "transformer"),
}


def _grid(family: str, quick: bool) -> list[tuple[str, int]]:
    """``(workload name, batch)`` pairs of one family, in build order."""
    if family == "mlp":
        widths = (256, 1024) if quick else (256, 1024, 4096)
        batches = (1, 64) if quick else (1, 16, 128)
        return [(f"mlp w={w}", b) for w in widths for b in batches]
    if family == "cnn":
        images = (32,) if quick else (32, 64)
        batches = (1, 16) if quick else (1, 8, 32)
        return [(f"cnn {img}px", b) for img in images for b in batches]
    if family == "lstm":
        return [(f"lstm d={d}", b) for d in ((128,) if quick else (128, 256)) for b in (1, 16)]
    return [
        (f"transformer d=256 T={t}", b) for t in ((64,) if quick else (64, 256)) for b in (1, 8)
    ]


def validation_grid(framework: str, quick: bool) -> list[tuple[str, int]]:
    """Every ``(workload, batch)`` the framework's validation section runs.

    Needs no framework installed.  ``f"{workload} b={batch}"`` is the
    :class:`~neural_cost.Workload` name.
    """
    return [pair for family in FAMILIES[framework] for pair in _grid(family, quick)]


# ------------------------------------------------------------------ torch models


def torch_workloads(device: str, quick: bool) -> list[Workload]:
    import torch

    torch.manual_seed(0)
    dev = torch.device(device)
    out: list[Workload] = []

    def add(name: str, model: torch.nn.Module, x: torch.Tensor, **meta) -> None:
        model = model.to(dev).eval()
        x = x.to(dev)

        def run(inp, _m=model):
            with torch.no_grad():
                return _m(inp)

        out.append(Workload(name, model, (x,), runner=run, metadata={**meta, "device": device}))

    widths = (256, 1024) if quick else (256, 1024, 4096)
    batches = (1, 64) if quick else (1, 16, 128)
    for w in widths:
        for b in batches:
            mlp = torch.nn.Sequential(
                torch.nn.Linear(w, w),
                torch.nn.GELU(),
                torch.nn.Linear(w, w),
                torch.nn.GELU(),
                torch.nn.Linear(w, 10),
            )
            add(f"mlp w={w} b={b}", mlp, torch.randn(b, w), family="mlp")

    for img in (32,) if quick else (32, 64):
        for b in (1, 16) if quick else (1, 8, 32):
            cnn = torch.nn.Sequential(
                torch.nn.Conv2d(3, 32, 3, padding=1),
                torch.nn.ReLU(),
                torch.nn.Conv2d(32, 64, 3, stride=2, padding=1),
                torch.nn.ReLU(),
                torch.nn.Conv2d(64, 128, 3, stride=2, padding=1),
                torch.nn.ReLU(),
                torch.nn.AdaptiveAvgPool2d(1),
                torch.nn.Flatten(),
                torch.nn.Linear(128, 10),
            )
            add(f"cnn {img}px b={b}", cnn, torch.randn(b, 3, img, img), family="cnn")

    class LSTMHead(torch.nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.lstm = torch.nn.LSTM(d, d, num_layers=2, batch_first=True)
            self.head = torch.nn.Linear(d, 10)

        def forward(self, x):
            return self.head(self.lstm(x)[0][:, -1])

    for d in (128,) if quick else (128, 256):
        for b in (1, 16):
            add(f"lstm d={d} b={b}", LSTMHead(d), torch.randn(b, 32, d), family="lstm")

    class Block(torch.nn.Module):
        def __init__(self, d: int, h: int):
            super().__init__()
            self.ln1, self.ln2 = torch.nn.LayerNorm(d), torch.nn.LayerNorm(d)
            self.attn = torch.nn.MultiheadAttention(d, h, batch_first=True)
            self.fc1, self.fc2 = torch.nn.Linear(d, 4 * d), torch.nn.Linear(4 * d, d)

        def forward(self, x):
            y = self.ln1(x)
            x = x + self.attn(y, y, y, need_weights=False)[0]
            return x + self.fc2(torch.nn.functional.gelu(self.fc1(self.ln2(x))))

    for t in (64,) if quick else (64, 256):
        for b in (1, 8):
            add(
                f"transformer d=256 T={t} b={b}",
                Block(256, 8),
                torch.randn(b, t, 256),
                family="transformer",
            )
    return out


# -------------------------------------------------------------------- jax models


def jax_workloads(quick: bool, device=None) -> list[Workload]:
    """JAX workloads whose inputs are committed to ``device``.

    ``jax.default_device`` alone makes *uncommitted* arrays, which a later jit
    call (outside the context) moves to the default device: on a CUDA host the
    jax-cpu section would time the GPU.  ``device_put`` commits them.
    """
    import jax

    with jax.default_device(device):
        workloads = _jax_workloads(quick)
    if device is None:
        return workloads
    return [replace(w, inputs=tuple(jax.device_put(w.inputs, device))) for w in workloads]


def _jax_workloads(quick: bool) -> list[Workload]:
    import jax
    import jax.numpy as jnp

    key = jax.random.PRNGKey(0)
    out: list[Workload] = []

    def mlp(x, w1, b1, w2, b2, w3, b3):
        x = jax.nn.gelu(x @ w1 + b1)
        x = jax.nn.gelu(x @ w2 + b2)
        return x @ w3 + b3

    widths = (256, 1024) if quick else (256, 1024, 4096)
    batches = (1, 64) if quick else (1, 16, 128)
    for w in widths:
        params = (
            jax.random.normal(key, (w, w)),
            jnp.zeros(w),
            jax.random.normal(key, (w, w)),
            jnp.zeros(w),
            jax.random.normal(key, (w, 10)),
            jnp.zeros(10),
        )
        for b in batches:
            x = jax.random.normal(key, (b, w))
            out.append(
                Workload(
                    f"mlp w={w} b={b}",
                    mlp,
                    (x, *params),
                    runner=jax.jit(mlp),
                    kernels=1,
                    fused=True,
                    metadata={"family": "mlp"},
                )
            )

    def block(x, wq, wk, wv, wo, w1, w2):
        b, t, d = x.shape
        h = 8

        def heads(z):
            return z.reshape(b, t, h, d // h)

        a = jax.nn.dot_product_attention(heads(x @ wq), heads(x @ wk), heads(x @ wv))
        x = x + a.reshape(b, t, d) @ wo
        return x + jax.nn.gelu(x @ w1) @ w2

    d = 256
    params = tuple(
        jax.random.normal(key, s) * 0.02 for s in [(d, d)] * 4 + [(d, 4 * d), (4 * d, d)]
    )
    for t in (64,) if quick else (64, 256):
        for b in (1, 8):
            x = jax.random.normal(key, (b, t, d))
            out.append(
                Workload(
                    f"transformer d=256 T={t} b={b}",
                    block,
                    (x, *params),
                    runner=jax.jit(block),
                    kernels=1,
                    fused=True,
                    metadata={"family": "transformer"},
                )
            )
    return out


# -------------------------------------------------------------- tensorflow models


def tf_workloads(quick: bool, device: str = "/CPU:0") -> list[Workload]:
    """Keras models run as ``tf.function`` graphs on ``device`` (``"/CPU:0"`` or ``"/GPU:0"``).

    Weights, inputs and every op are pinned to ``device``: without a scope TF
    places ops on a visible GPU, so a CPU section on a CUDA host would time the GPU.
    """
    import tensorflow as tf

    keras = tf.keras
    tf.random.set_seed(0)
    out: list[Workload] = []

    def add(name: str, build, shape, **meta) -> None:
        with tf.device(device):
            model = build()
            x = tf.random.normal(shape)

        def run(inp, _m=model):
            with tf.device(device):
                return _m(inp, training=False)

        out.append(Workload(name, model, (x,), runner=tf.function(run), metadata=meta))

    widths = (256, 1024) if quick else (256, 1024, 4096)
    batches = (1, 64) if quick else (1, 16, 128)
    for w in widths:
        for b in batches:
            mlp = lambda w=w: keras.Sequential(  # noqa: E731
                [
                    keras.Input((w,)),
                    keras.layers.Dense(w, activation="gelu"),
                    keras.layers.Dense(w, activation="gelu"),
                    keras.layers.Dense(10),
                ]
            )
            add(f"mlp w={w} b={b}", mlp, (b, w), family="mlp")

    for img in (32,) if quick else (32, 64):
        for b in (1, 16) if quick else (1, 8, 32):
            cnn = lambda img=img: keras.Sequential(  # noqa: E731
                [
                    keras.Input((img, img, 3)),
                    keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
                    keras.layers.Conv2D(64, 3, strides=2, padding="same", activation="relu"),
                    keras.layers.Conv2D(128, 3, strides=2, padding="same", activation="relu"),
                    keras.layers.GlobalAveragePooling2D(),
                    keras.layers.Dense(10),
                ]
            )
            add(f"cnn {img}px b={b}", cnn, (b, img, img, 3), family="cnn")

    for d in (128,) if quick else (128, 256):
        for b in (1, 16):
            lstm = lambda d=d: keras.Sequential(  # noqa: E731
                [
                    keras.Input((32, d)),
                    keras.layers.LSTM(d, return_sequences=True),
                    keras.layers.LSTM(d),
                    keras.layers.Dense(10),
                ]
            )
            add(f"lstm d={d} b={b}", lstm, (b, 32, d), family="lstm")

    def block(t: int, d: int = 256, h: int = 8):
        x = inp = keras.Input((t, d))
        y = keras.layers.LayerNormalization()(x)
        x = x + keras.layers.MultiHeadAttention(h, d // h)(y, y)
        y = keras.layers.LayerNormalization()(x)
        y = keras.layers.Dense(4 * d, activation="gelu")(y)
        return keras.Model(inp, x + keras.layers.Dense(d)(y))

    for t in (64,) if quick else (64, 256):
        for b in (1, 8):
            add(
                f"transformer d=256 T={t} b={b}",
                lambda t=t: block(t),
                (b, t, 256),
                family="transformer",
            )
    return out


def main() -> None:
    """``validate.py [args]`` is ``run.py --suites validation [args]``."""
    from benchmarks.run import main as run_main

    raise SystemExit(run_main(["--suites", "validation", *sys.argv[1:]]))


if __name__ == "__main__":
    main()
