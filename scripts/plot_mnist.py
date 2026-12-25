"""Plot recorded training and validation metrics for all three activations."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from deep_learning_lab.mnist import ROOT


def main():
    out = ROOT / "artifacts"
    results = json.loads((out / "mnist-results.json").read_text(encoding="utf8"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = {"relu": "#176b72", "sigmoid": "#bc6534", "tanh": "#6c50a0"}
    for activation, result in results.items():
        hist = result["history"]
        epochs = range(1, len(hist["loss"])+1)
        for ax, metric in zip(axes, ("loss", "accuracy")):
            ax.plot(epochs, hist[metric], color=colors[activation], label=activation+" train")
            ax.plot(epochs, hist["val_"+metric], color=colors[activation], linestyle="--",
                    label=activation+" validation")
    for ax, title, ylabel in zip(axes, ("MNIST loss", "MNIST accuracy"), ("Cross-entropy", "Accuracy")):
        ax.set(xlabel="Epoch", ylabel=ylabel, title=title)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "mnist-learning-curves.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
