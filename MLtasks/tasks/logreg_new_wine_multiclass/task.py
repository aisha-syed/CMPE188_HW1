"""
Logistic Regression (Multiclass Softmax) on Wine Dataset

Mathematical Formulation:
- Softmax:
    P(y=k | x) = exp(x @ W_k + b_k) / sum_j exp(x @ W_j + b_j)
- Cross-Entropy Loss:
    L = -(1/m) * sum_i sum_k y_{i,k} * log(P(y=k | x_i))
- Gradient (via autograd) + Adam optimizer

Dataset: sklearn wine dataset (178 samples, 13 chemical features, 3 cultivar classes)
New aspects vs existing tasks:
  - Real-world dataset (chemical measurements, not synthetic blobs)
  - 3 balanced classes (33%/33%/33%) vs the existing imbalanced tasks
  - Per-class F1 + macro-F1 reported alongside accuracy
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

_TASK_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(_TASK_DIR, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

N_CLASSES = 3
INPUT_DIM = 13


def get_task_metadata():
    return {
        'task_name': 'logreg_wine_multiclass',
        'description': 'Multiclass Logistic Regression (Softmax) on sklearn wine dataset',
        'input_dim': INPUT_DIM,
        'output_dim': N_CLASSES,
        'model_type': 'logistic_regression',
        'loss_type': 'cross_entropy',
        'optimization': 'adam',
        'dataset': 'sklearn_wine',
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def make_dataloaders(batch_size=16):
    data   = load_wine()
    X      = data.data.astype(np.float32)
    y      = data.target.astype(np.int64)

    scaler = StandardScaler()
    X      = scaler.fit_transform(X)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.LongTensor(y_train)
    X_val_t   = torch.FloatTensor(X_val)
    y_val_t   = torch.LongTensor(y_val)

    train_ds = torch.utils.data.TensorDataset(X_train_t, y_train_t)
    val_ds   = torch.utils.data.TensorDataset(X_val_t,   y_val_t)

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = torch.utils.data.DataLoader(val_ds,   batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, X_train_t, X_val_t, y_train_t, y_val_t


def build_model(input_dim=INPUT_DIM, n_classes=N_CLASSES, device=None):
    device = device or get_device()
    model  = nn.Linear(input_dim, n_classes)
    return model.to(device)


def train(model, train_loader, val_loader, epochs=300, lr=1e-3, device=None):
    device    = device or get_device()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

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

        if (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{epochs}]  "
                  f"Train Loss: {avg_loss:.4f}  Val Loss: {val_loss_history[-1]:.4f}")

    return {'loss_history': loss_history, 'val_loss_history': val_loss_history}


def evaluate(model, data_loader, device=None):
    device = device or get_device()
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            logits = model(X_batch.to(device))
            preds  = torch.argmax(logits, dim=1).cpu()
            all_preds.append(preds)
            all_targets.append(y_batch)

    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_targets).numpy()

    accuracy  = float(np.mean(y_pred == y_true))
    f1_scores = []
    for c in range(N_CLASSES):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)
        f1_scores.append(float(f1))

    macro_f1 = float(np.mean(f1_scores))
    return {'accuracy': accuracy, 'macro_f1': macro_f1, 'per_class_f1': f1_scores}


def predict(model, X, device=None):
    device = device or get_device()
    model.eval()
    with torch.no_grad():
        if not isinstance(X, torch.Tensor):
            X = torch.FloatTensor(X)
        logits = model(X.to(device))
        return torch.argmax(logits, dim=1)


def save_artifacts(model, history, output_dir=OUTPUT_DIR):
    torch.save(model.state_dict(), os.path.join(output_dir, 'model.pt'))
    with open(os.path.join(output_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Artifacts saved to {output_dir}")


if __name__ == '__main__':
    set_seed(42)
    device = get_device()
    print(f"Device: {device}")
    print("Dataset: sklearn Wine (178 samples, 13 features, 3 cultivar classes)\n")

    train_loader, val_loader, X_train, X_val, y_train, y_val = make_dataloaders()
    model = build_model(device=device)

    print("Training Multiclass Logistic Regression (Softmax) with Adam...")
    history = train(model, train_loader, val_loader, epochs=300, lr=1e-3, device=device)

    train_metrics = evaluate(model, train_loader, device=device)
    val_metrics   = evaluate(model, val_loader,   device=device)

    print(f"\n--- Results ---")
    print(f"Train  Accuracy: {train_metrics['accuracy']:.4f}  Macro-F1: {train_metrics['macro_f1']:.4f}")
    print(f"Val    Accuracy: {val_metrics['accuracy']:.4f}  Macro-F1: {val_metrics['macro_f1']:.4f}")
    print(f"Val    Per-class F1: {[f'{v:.4f}' for v in val_metrics['per_class_f1']]}")

    save_artifacts(model, history)

    try:
        assert val_metrics['accuracy']  > 0.85, \
            f"Accuracy too low: {val_metrics['accuracy']:.4f} (need > 0.85)"
        assert val_metrics['macro_f1']  > 0.85, \
            f"Macro-F1 too low: {val_metrics['macro_f1']:.4f} (need > 0.85)"
        print("\nAll assertions passed! EXIT 0")
        sys.exit(0)
    except AssertionError as e:
        print(f"\nAssertion FAILED: {e}")
        sys.exit(1)
