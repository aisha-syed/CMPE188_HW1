"""
Binary Logistic Regression with Manual Gradients on Iris Dataset

Mathematical Formulation:
- Sigmoid activation:
    sigma(z) = 1 / (1 + exp(-z))   where z = X @ w + b
- Binary Cross-Entropy Loss:
    L = -(1/m) * sum_i [ y_i * log(sigma(z_i)) + (1 - y_i) * log(1 - sigma(z_i)) ]
- Manual gradients (NO autograd, NO torch.optim):
    dL/dw = (1/m) * X^T @ (sigma(z) - y)
    dL/db = (1/m) * sum(sigma(z) - y)
- Gradient descent update:
    w = w - lr * dL/dw
    b = b - lr * dL/db

Dataset: sklearn iris dataset — binary: class 0 (setosa) vs classes 1+2 (not setosa)
New aspects vs existing tasks:
  - Real botanical dataset (not synthetic Gaussians)
  - Pure manual implementation: no torch.nn, no torch.optim, no autograd
  - Reports precision, recall, F1, and full confusion matrix
"""

import os
import sys
import json
import numpy as np
import torch
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

_TASK_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(_TASK_DIR, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_task_metadata():
    return {
        'task_name': 'logreg_iris_binary_manual',
        'description': 'Binary Logistic Regression with manual sigmoid & gradients on Iris dataset',
        'input_dim': 4,
        'output_dim': 1,
        'model_type': 'logistic_regression',
        'loss_type': 'binary_cross_entropy',
        'optimization': 'manual_gradient_descent',
        'dataset': 'sklearn_iris_binary',
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def make_dataloaders(batch_size=32):
    data = load_iris()
    X    = data.data.astype(np.float32)
    # Binary label: 0 = setosa, 1 = not setosa
    y    = (data.target != 0).astype(np.float32)

    scaler = StandardScaler()
    X      = scaler.fit_transform(X)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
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


class ManualLogisticRegression:
    """
    Binary Logistic Regression implemented with raw PyTorch tensors only.
    No torch.nn, no torch.optim, no autograd.

    sigma(z) = 1 / (1 + exp(-z))
    Loss     = -(1/m) * [y * log(sigma) + (1-y) * log(1-sigma)]
    dL/dw    = (1/m) * X^T @ (sigma(z) - y)
    dL/db    = (1/m) * sum(sigma(z) - y)
    """

    def __init__(self, input_dim, device=None):
        self.device = device or get_device()
        self.w = torch.zeros(input_dim, 1, requires_grad=False).to(self.device)
        self.b = torch.zeros(1,         requires_grad=False).to(self.device)

    def sigmoid(self, z):
        return 1.0 / (1.0 + torch.exp(-z))

    def forward(self, X):
        return self.sigmoid(X @ self.w + self.b)

    def compute_loss(self, y_pred, y_true):
        eps    = 1e-7
        y_pred = torch.clamp(y_pred, eps, 1.0 - eps)
        return -torch.mean(
            y_true * torch.log(y_pred) + (1.0 - y_true) * torch.log(1.0 - y_pred)
        )

    def compute_gradients(self, X, y_pred, y_true):
        m  = float(X.shape[0])
        err = y_pred - y_true
        dw  = (X.T @ err) / m
        db  = torch.mean(err)
        return dw, db

    def update(self, dw, db, lr):
        with torch.no_grad():
            self.w -= lr * dw
            self.b -= lr * db


def build_model(input_dim=4, device=None):
    device = device or get_device()
    return ManualLogisticRegression(input_dim=input_dim, device=device)


def train(model, train_loader, val_loader, epochs=500, lr=0.1, device=None):
    device = device or get_device()
    loss_history     = []
    val_loss_history = []

    for epoch in range(epochs):
        epoch_loss, n_batches = 0.0, 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model.forward(X_batch)
            loss   = model.compute_loss(y_pred, y_batch)
            dw, db = model.compute_gradients(X_batch, y_pred, y_batch)
            model.update(dw, db, lr)
            epoch_loss += loss.item()
            n_batches  += 1

        avg_loss = epoch_loss / n_batches
        loss_history.append(avg_loss)

        val_loss, n_val = 0.0, 0
        for X_batch, y_batch in val_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred    = model.forward(X_batch)
            val_loss += model.compute_loss(y_pred, y_batch).item()
            n_val    += 1
        val_loss_history.append(val_loss / n_val)

        if (epoch + 1) % 100 == 0:
            print(f"Epoch [{epoch+1}/{epochs}]  "
                  f"Train Loss: {avg_loss:.4f}  Val Loss: {val_loss_history[-1]:.4f}")

    return {'loss_history': loss_history, 'val_loss_history': val_loss_history}


def evaluate(model, data_loader, device=None):
    device = device or get_device()
    all_preds, all_targets = [], []

    for X_batch, y_batch in data_loader:
        X_batch = X_batch.to(device)
        probs   = model.forward(X_batch).cpu()
        preds   = (probs >= 0.5).float()
        all_preds.append(preds)
        all_targets.append(y_batch)

    y_pred = torch.cat(all_preds).numpy().ravel()
    y_true = torch.cat(all_targets).numpy().ravel()

    accuracy  = float(np.mean(y_pred == y_true))
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    return {
        'accuracy':         accuracy,
        'precision':        float(precision),
        'recall':           float(recall),
        'f1':               float(f1),
        'confusion_matrix': {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn},
    }


def predict(model, X, device=None):
    device = device or get_device()
    if not isinstance(X, torch.Tensor):
        X = torch.FloatTensor(X)
    probs = model.forward(X.to(device))
    return (probs >= 0.5).float()


def save_artifacts(model, history, output_dir=OUTPUT_DIR):
    state = {
        'w': model.w.cpu().tolist(),
        'b': model.b.cpu().tolist(),
    }
    with open(os.path.join(output_dir, 'model.json'), 'w') as f:
        json.dump(state, f, indent=2)
    with open(os.path.join(output_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Artifacts saved to {output_dir}")


if __name__ == '__main__':
    set_seed(42)
    device = get_device()
    print(f"Device: {device}")
    print("Dataset: sklearn Iris — Binary (setosa=0 vs non-setosa=1, 150 samples, 4 features)\n")

    train_loader, val_loader, X_train, X_val, y_train, y_val = make_dataloaders()
    model = build_model(input_dim=4, device=device)

    print("Training Binary Logistic Regression (manual gradients, no autograd, no torch.optim)...")
    history = train(model, train_loader, val_loader, epochs=500, lr=0.1, device=device)

    train_metrics = evaluate(model, train_loader, device=device)
    val_metrics   = evaluate(model, val_loader,   device=device)

    print(f"\n--- Results ---")
    print(f"Train  Accuracy: {train_metrics['accuracy']:.4f}  F1: {train_metrics['f1']:.4f}")
    print(f"Val    Accuracy: {val_metrics['accuracy']:.4f}  F1: {val_metrics['f1']:.4f}")
    print(f"Val    Precision: {val_metrics['precision']:.4f}  Recall: {val_metrics['recall']:.4f}")
    print(f"Val    Confusion Matrix: {val_metrics['confusion_matrix']}")
    print(f"Learned weights: {model.w.cpu().numpy().ravel().round(4)}")
    print(f"Learned bias:    {model.b.cpu().item():.4f}")

    save_artifacts(model, history)

    try:
        assert val_metrics['accuracy'] > 0.95, \
            f"Accuracy too low: {val_metrics['accuracy']:.4f} (need > 0.95)"
        assert val_metrics['f1'] > 0.95, \
            f"F1 too low: {val_metrics['f1']:.4f} (need > 0.95)"
        print("\nAll assertions passed! EXIT 0")
        sys.exit(0)
    except AssertionError as e:
        print(f"\nAssertion FAILED: {e}")
        sys.exit(1)
