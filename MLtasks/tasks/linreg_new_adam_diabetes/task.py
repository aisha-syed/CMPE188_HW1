"""
Linear Regression with Adam Optimizer on Diabetes Dataset

Mathematical Formulation:
- Hypothesis:    h(x) = X @ w + b
- Cost (MSE):    J(w, b) = (1/m) * sum((h(x_i) - y_i)^2)
- Gradient:      computed via autograd (loss.backward())
- Adam update:
    m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
    v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
    w_t = w_{t-1} - lr * m_t / (sqrt(v_t) + eps)

Dataset: sklearn diabetes dataset (442 samples, 10 features)
New aspects vs existing tasks:
  - Real medical dataset (not synthetic)
  - Adam optimizer (existing tasks use manual GD or SGD)
  - Feature standardization via StandardScaler
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

_TASK_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(_TASK_DIR, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_task_metadata():
    return {
        'task_name': 'linreg_adam_diabetes',
        'description': 'Multivariate Linear Regression with Adam optimizer on sklearn diabetes dataset',
        'input_dim': 10,
        'output_dim': 1,
        'model_type': 'linear_regression',
        'loss_type': 'mse',
        'optimization': 'adam',
        'dataset': 'sklearn_diabetes',
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def make_dataloaders(batch_size=32):
    data = load_diabetes()
    X = data.data.astype(np.float32)
    y = data.target.astype(np.float32)

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X = scaler_X.fit_transform(X)
    y = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train).unsqueeze(1)
    X_val_t   = torch.FloatTensor(X_val)
    y_val_t   = torch.FloatTensor(y_val).unsqueeze(1)

    train_ds = torch.utils.data.TensorDataset(X_train_t, y_train_t)
    val_ds   = torch.utils.data.TensorDataset(X_val_t,   y_val_t)

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = torch.utils.data.DataLoader(val_ds,   batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, X_train_t, X_val_t, y_train_t, y_val_t


def build_model(input_dim=10, device=None):
    device = device or get_device()
    model = nn.Linear(input_dim, 1)
    return model.to(device)


def train(model, train_loader, val_loader, epochs=500, lr=1e-3, device=None):
    device = device or get_device()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    loss_history     = []
    val_loss_history = []

    for epoch in range(epochs):
        model.train()
        epoch_loss, n_batches = 0.0, 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches  += 1

        avg_loss = epoch_loss / n_batches
        loss_history.append(avg_loss)

        model.eval()
        val_loss, n_val = 0.0, 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                val_loss += criterion(model(X_batch), y_batch).item()
                n_val    += 1
        val_loss_history.append(val_loss / n_val)

        if (epoch + 1) % 100 == 0:
            print(f"Epoch [{epoch+1}/{epochs}]  "
                  f"Train MSE: {avg_loss:.4f}  Val MSE: {val_loss_history[-1]:.4f}")

    return {'loss_history': loss_history, 'val_loss_history': val_loss_history}


def evaluate(model, data_loader, device=None):
    device = device or get_device()
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            all_preds.append(model(X_batch.to(device)).cpu())
            all_targets.append(y_batch)

    y_pred = torch.cat(all_preds)
    y_true = torch.cat(all_targets)

    mse    = torch.mean((y_pred - y_true) ** 2).item()
    ss_res = torch.sum((y_true - y_pred) ** 2).item()
    ss_tot = torch.sum((y_true - torch.mean(y_true)) ** 2).item()
    r2     = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {'mse': mse, 'rmse': mse ** 0.5, 'r2': r2}


def predict(model, X, device=None):
    device = device or get_device()
    model.eval()
    with torch.no_grad():
        if not isinstance(X, torch.Tensor):
            X = torch.FloatTensor(X)
        return model(X.to(device))


def save_artifacts(model, history, output_dir=OUTPUT_DIR):
    torch.save(model.state_dict(), os.path.join(output_dir, 'model.pt'))
    with open(os.path.join(output_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Artifacts saved to {output_dir}")


if __name__ == '__main__':
    set_seed(42)
    device = get_device()
    print(f"Device: {device}")
    print("Dataset: sklearn Diabetes (442 samples, 10 features)\n")

    train_loader, val_loader, X_train, X_val, y_train, y_val = make_dataloaders()
    model = build_model(input_dim=X_train.shape[1], device=device)

    print("Training Linear Regression with Adam optimizer...")
    history = train(model, train_loader, val_loader, epochs=500, lr=1e-3, device=device)

    train_metrics = evaluate(model, train_loader, device=device)
    val_metrics   = evaluate(model, val_loader,   device=device)

    print(f"\n--- Results ---")
    print(f"Train  MSE: {train_metrics['mse']:.4f}  RMSE: {train_metrics['rmse']:.4f}  R2: {train_metrics['r2']:.4f}")
    print(f"Val    MSE: {val_metrics['mse']:.4f}  RMSE: {val_metrics['rmse']:.4f}  R2: {val_metrics['r2']:.4f}")

    w = model.weight.data.cpu().numpy().ravel()
    b = model.bias.data.cpu().item()
    top3 = sorted(enumerate(w), key=lambda x: abs(x[1]), reverse=True)[:3]
    print(f"\nTop 3 features by weight magnitude: {top3}")
    print(f"Learned bias: {b:.4f}")

    save_artifacts(model, history)

    try:
        assert val_metrics['r2']  > 0.40, f"R2 too low: {val_metrics['r2']:.4f} (need > 0.40)"
        assert val_metrics['mse'] < 0.70, f"MSE too high: {val_metrics['mse']:.4f} (need < 0.70)"
        print("\nAll assertions passed! EXIT 0")
        sys.exit(0)
    except AssertionError as e:
        print(f"\nAssertion FAILED: {e}")
        sys.exit(1)
