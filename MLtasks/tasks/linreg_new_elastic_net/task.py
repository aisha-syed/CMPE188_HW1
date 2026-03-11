"""
Linear Regression with Elastic Net Regularization on Sparse Synthetic Data

Mathematical Formulation:
- Hypothesis:      h(x) = X @ w + b
- Elastic Net Loss:
    J(w) = (1/m) * ||y - Xw||^2 + alpha * [ rho * ||w||_1 + (1 - rho) * ||w||_2^2 ]
  where:
    ||w||_1 = sum(|w_j|)           <- L1 term: drives small weights to zero (sparsity)
    ||w||_2^2 = sum(w_j^2)         <- L2 term: keeps large weights small (stability)
    rho in [0, 1] controls the mix (rho=1 = Lasso, rho=0 = Ridge)

Why Elastic Net?
  - Pure L1 (Lasso) is unstable when features are correlated
  - Pure L2 (Ridge) keeps all weights non-zero
  - Elastic Net gives sparse AND stable solutions

Dataset: Synthetic sparse regression (500 samples, 20 features, only 5 are truly informative)
New aspects vs existing tasks:
  - Elastic Net (L1 + L2 combined) — existing tasks use Ridge (L2 only)
  - Sparse feature setup to demonstrate L1's sparsity-inducing effect
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

_TASK_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(_TASK_DIR, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

ALPHA = 0.01   # overall regularization strength
RHO   = 0.5    # L1 ratio  (0 = pure Ridge, 1 = pure Lasso)


def get_task_metadata():
    return {
        'task_name': 'linreg_elastic_net',
        'description': 'Linear Regression with Elastic Net (L1+L2) on sparse synthetic data',
        'input_dim': 20,
        'output_dim': 1,
        'model_type': 'linear_regression',
        'loss_type': 'elastic_net',
        'optimization': 'adam',
        'dataset': 'synthetic_sparse_regression',
        'hyperparams': {'alpha': ALPHA, 'rho': RHO},
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def make_dataloaders(n_samples=500, n_features=20, n_informative=5, batch_size=32):
    X, y, true_coef = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        noise=10.0,
        coef=True,
        random_state=42,
    )
    X = X.astype(np.float32)
    y = y.astype(np.float32)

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

    return train_loader, val_loader, X_train_t, X_val_t, y_train_t, y_val_t, true_coef


def elastic_net_loss(y_pred, y_true, model, alpha=ALPHA, rho=RHO):
    """
    MSE + Elastic Net penalty.
    J(w) = MSE + alpha * (rho * L1 + (1 - rho) * L2)
    """
    mse     = torch.mean((y_pred - y_true) ** 2)
    weights = model.weight
    l1      = torch.sum(torch.abs(weights))
    l2      = torch.sum(weights ** 2)
    penalty = alpha * (rho * l1 + (1.0 - rho) * l2)
    return mse + penalty


def build_model(input_dim=20, device=None):
    device = device or get_device()
    model = nn.Linear(input_dim, 1)
    return model.to(device)


def train(model, train_loader, val_loader, epochs=500, lr=1e-3, device=None):
    device    = device or get_device()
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
            y_pred = model(X_batch)
            loss   = elastic_net_loss(y_pred, y_batch, model)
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
                  f"ElasticNet Loss: {avg_loss:.4f}  Val MSE: {val_loss_history[-1]:.4f}")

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

    weights      = model.weight.data.cpu().numpy().ravel()
    n_near_zero  = int(np.sum(np.abs(weights) < 0.05))

    return {'mse': mse, 'rmse': mse ** 0.5, 'r2': r2, 'n_near_zero_weights': n_near_zero}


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
    print("Dataset: Synthetic sparse regression (500 samples, 20 features, 5 informative)\n")

    train_loader, val_loader, X_train, X_val, y_train, y_val, true_coef = make_dataloaders()
    n_true_informative = int(np.sum(true_coef != 0))
    print(f"Truly informative features: {n_true_informative} / 20")

    model = build_model(input_dim=X_train.shape[1], device=device)

    print(f"Training with Elastic Net (alpha={ALPHA}, L1 ratio={RHO})...")
    history = train(model, train_loader, val_loader, epochs=500, lr=1e-3, device=device)

    train_metrics = evaluate(model, train_loader, device=device)
    val_metrics   = evaluate(model, val_loader,   device=device)

    print(f"\n--- Results ---")
    print(f"Train  MSE: {train_metrics['mse']:.4f}  R2: {train_metrics['r2']:.4f}")
    print(f"Val    MSE: {val_metrics['mse']:.4f}  R2: {val_metrics['r2']:.4f}")
    print(f"Near-zero weights (|w| < 0.05): {val_metrics['n_near_zero_weights']} / 20")

    weights = model.weight.data.cpu().numpy().ravel()
    print(f"Learned weights: {np.round(weights, 4)}")

    save_artifacts(model, history)

    try:
        assert val_metrics['r2'] > 0.85, \
            f"R2 too low: {val_metrics['r2']:.4f} (need > 0.85)"
        assert val_metrics['n_near_zero_weights'] >= 5, \
            f"Too few near-zero weights: {val_metrics['n_near_zero_weights']} (L1 sparsity not working)"
        print("\nAll assertions passed! EXIT 0")
        sys.exit(0)
    except AssertionError as e:
        print(f"\nAssertion FAILED: {e}")
        sys.exit(1)
