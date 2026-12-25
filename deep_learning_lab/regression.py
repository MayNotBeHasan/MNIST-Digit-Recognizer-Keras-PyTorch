"""PyTorch tensor exercises and a reproducible synthetic regression experiment."""
import torch
from torch import nn


def make_data(seed=42):
    generator = torch.Generator().manual_seed(seed)
    x = torch.linspace(-3, 3, 600).reshape(-1, 1)
    noise = 0.2 * torch.randn(x.shape, generator=generator)
    y = 2.5 * x - 1 + noise
    order = torch.randperm(len(x), generator=generator)
    return [(x[i], y[i]) for i in (order[:420], order[420:510], order[510:])]


def train_regression(lr, epochs=100, seed=42):
    torch.manual_seed(seed)
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = make_data(seed)
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    history = {"train_loss": [], "val_loss": []}
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(x_train), generator=generator)
        for batch in order.split(32):
            optimizer.zero_grad()
            loss = loss_fn(model(x_train[batch]), y_train[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            history["train_loss"].append(loss_fn(model(x_train), y_train).item())
            history["val_loss"].append(loss_fn(model(x_val), y_val).item())
    with torch.no_grad():
        predicted = model(x_test)
        test_mse = loss_fn(predicted, y_test).item()
    return model, history, (x_test, y_test, predicted), test_mse
