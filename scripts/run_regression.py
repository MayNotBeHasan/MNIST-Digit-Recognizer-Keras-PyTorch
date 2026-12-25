"""Train the PyTorch regression experiments and plot held-out predictions."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from deep_learning_lab.mnist import ROOT
from deep_learning_lab.regression import train_regression


def main():
    torch.set_num_threads(1)
    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    results = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for lr in (0.01, 0.1):
        model, history, (x, actual, predicted), mse = train_regression(lr)
        results[str(lr)] = {"history": history, "test_mse": mse,
                            "weight": model.weight.item(), "bias": model.bias.item()}
        axes[0].plot(history["train_loss"], label=f"Train, lr={lr}")
        axes[0].plot(history["val_loss"], linestyle="--", label=f"Validation, lr={lr}")
        axes[1].scatter(actual.flatten(), predicted.flatten(), s=14, alpha=.55, label=f"lr={lr}")
    axes[0].set(xlabel="Epoch", ylabel="MSE", title="Regression loss", yscale="log")
    axes[1].plot([-9, 8], [-9, 8], color="black", linestyle=":", label="Ideal")
    axes[1].set(xlabel="Actual output", ylabel="Predicted output", title="Held-out predictions")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "regression-results.png", dpi=160)
    plt.close(fig)
    (out / "regression-results.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    print({lr: round(r["test_mse"], 5) for lr, r in results.items()})


if __name__ == "__main__":
    main()
