"""Create a held-out confusion matrix and example predictions for the ReLU model."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from deep_learning_lab.mnist import ROOT, load_mnist


def main():
    import keras
    _, _, (x, y) = load_mnist()
    model = keras.models.load_model(ROOT / "artifacts/mnist-relu.keras", compile=False)
    probabilities = model.predict(x, batch_size=512, verbose=0)
    predicted = probabilities.argmax(axis=1)
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (y, predicted), 1)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set(xlabel="Predicted digit", ylabel="Actual digit", title="MNIST test confusion matrix",
           xticks=range(10), yticks=range(10))
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(matrix[i,j]), ha="center", va="center", fontsize=7,
                    color="white" if matrix[i,j] > 500 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(ROOT / "artifacts/mnist-confusion.png", dpi=150)
    plt.close(fig)
    indices = np.random.default_rng(42).choice(len(y), 32, replace=False)
    fig, axes = plt.subplots(4, 8, figsize=(12, 6))
    for ax, i in zip(axes.flat, indices):
        ax.imshow(x[i].reshape(28, 28), cmap="gray")
        ax.set_title(f"Actual {y[i]} | Pred {predicted[i]}", fontsize=8,
                     color="green" if y[i] == predicted[i] else "red")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(ROOT / "artifacts/mnist-predictions.png", dpi=150)
    plt.close(fig)
    (ROOT / "artifacts/mnist-test-summary.json").write_text(json.dumps({
        "model": "relu", "test_examples": len(y), "accuracy": float((predicted == y).mean()),
        "confusion_matrix": matrix.tolist()
    }, indent=2), encoding="utf8")
    print("Test accuracy:", (predicted == y).mean())


if __name__ == "__main__":
    main()
