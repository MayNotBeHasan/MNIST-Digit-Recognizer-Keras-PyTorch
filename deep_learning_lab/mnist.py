"""Three-layer Keras classifiers using the PyTorch backend."""
import os
os.environ.setdefault("KERAS_BACKEND", "torch")
import json
from hashlib import sha256
from pathlib import Path
from urllib.request import urlretrieve
from time import perf_counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def load_mnist():
    path = ROOT / ".cache/mnist.npz"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        temp = path.with_suffix(".part")
        urlretrieve(URL, temp)
        temp.replace(path)
    if sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("MNIST checksum mismatch. Remove .cache/mnist.npz and retry.")
    with np.load(path) as data:
        x, y = data["x_train"], data["y_train"]
        xt, yt = data["x_test"], data["y_test"]
    # Fixed random split of the official training set. The test set stays untouched.
    indices = np.random.default_rng(42).permutation(len(x))
    train, val = indices[:55000], indices[55000:]
    x = x.reshape(-1, 784).astype("float32") / 255.0
    xt = xt.reshape(-1, 784).astype("float32") / 255.0
    return (x[train], y[train]), (x[val], y[val]), (xt, yt)


def build_model(activation):
    import keras
    if activation not in ("relu", "sigmoid", "tanh"):
        raise ValueError("Choose relu, sigmoid or tanh.")
    model = keras.Sequential([
        keras.layers.Input(shape=(784,)),
        keras.layers.Dense(128, activation=activation),
        keras.layers.Dense(64, activation=activation),
        keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"],
                  jit_compile=False)
    return model


def train_all(epochs=50, batch_size=512, output=None):
    import keras
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    train, val, test = load_mnist()
    out = Path(output or ROOT / "artifacts")
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for activation in ("relu", "sigmoid", "tanh"):
        keras.utils.set_random_seed(42)
        model = build_model(activation)
        start = perf_counter()
        history = model.fit(*train, validation_data=val, epochs=epochs,
                            batch_size=batch_size, verbose=2, shuffle=True)
        evaluation = model.evaluate(*test, batch_size=batch_size, verbose=0, return_dict=True)
        results[activation] = {"history": history.history, "test": evaluation,
                               "seconds": round(perf_counter()-start, 2)}
        model.save(out / f"mnist-{activation}.keras")
        (out / "mnist-results.json").write_text(json.dumps(results, indent=2), encoding="utf8")
        print(activation, "test", evaluation, flush=True)
    return results


if __name__ == "__main__":
    train_all()
