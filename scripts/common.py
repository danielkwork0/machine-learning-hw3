import json
import time
from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold, train_test_split
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT.parent / "CIFAR10"
SEED = 42
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
BATCH_SIZE = 128
EVAL_BATCH_SIZE = 1024
VAL_FRAC = 0.1
N_FOLDS = 5

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def _load_raw(train):
    ds = CIFAR10(DATA_DIR, train=train, download=True)
    return torch.from_numpy(ds.data).permute(0, 3, 1, 2).float() / 255.0, torch.tensor(ds.targets)


@cache
def channel_stats():
    X, _ = _load_raw(train=True)
    return X.mean(dim=(0, 2, 3)).view(1, 3, 1, 1), X.std(dim=(0, 2, 3)).view(1, 3, 1, 1)


def load_cifar10():
    mean, std = channel_stats()
    X_train, y_train = _load_raw(train=True)
    X_test, y_test = _load_raw(train=False)
    return (X_train - mean) / std, y_train, (X_test - mean) / std, y_test


def denormalize(X):
    mean, std = (t.to(X.device) for t in channel_stats())
    return (X * std + mean).clamp(0, 1)


def train_val_split(y, val_frac=VAL_FRAC, seed=SEED):
    idx = np.arange(len(y))
    tr, va = train_test_split(idx, test_size=val_frac, stratify=y.numpy(), random_state=seed)
    return torch.from_numpy(tr), torch.from_numpy(va)


def kfold_splits(y, k=N_FOLDS, seed=SEED):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return [(torch.from_numpy(tr), torch.from_numpy(va)) for tr, va in skf.split(np.zeros(len(y)), y.numpy())]


def build_mlp(hidden=(1024, 512), dropout=0.0):
    layers, d_in = [nn.Flatten()], 3 * 32 * 32
    for h in hidden:
        layers += [nn.Linear(d_in, h), nn.ReLU(), nn.Dropout(dropout)]
        d_in = h
    return nn.Sequential(*layers, nn.Linear(d_in, 10))


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.MaxPool2d(2),
    )


def build_cnn(width=32, fc_hidden=256, dropout=0.0):
    head = [nn.Flatten(), nn.Linear(4 * width * 4 * 4, fc_hidden), nn.ReLU()]
    # added only when used, so module indices (and Task 1's saved state_dict keys) stay unchanged
    if dropout > 0:
        head.append(nn.Dropout(dropout))
    return nn.Sequential(
        conv_block(3, width), conv_block(width, 2 * width), conv_block(2 * width, 4 * width),
        *head, nn.Linear(fc_hidden, 10),
    )



def count_params(model):
    return sum(p.numel() for p in model.parameters())


def param_memory_mb(model):
    tensors = list(model.parameters()) + list(model.buffers())
    return sum(t.numel() * t.element_size() for t in tensors) / 2**20


@torch.no_grad()
def activation_memory_mb(model, batch_size=BATCH_SIZE):
    # sum of every layer's output for one batch: roughly what backprop has to keep in memory
    total = 0

    def hook(_, __, out):
        nonlocal total
        total += out.numel() * out.element_size()

    model.to(DEVICE).eval()
    handles = [m.register_forward_hook(hook) for m in model.modules() if not list(m.children())]
    model(torch.zeros(batch_size, 3, 32, 32, device=DEVICE))
    for h in handles:
        h.remove()
    return total / 2**20


@torch.no_grad()
def predict(model, X, batch_size=EVAL_BATCH_SIZE):
    model.eval()
    logits = [model(X[i:i + batch_size].to(DEVICE)) for i in range(0, len(X), batch_size)]
    return torch.cat(logits).cpu()


def evaluate(model, X, y):
    logits = predict(model, X)
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


def train_epoch(model, opt, X, y, batch_size=BATCH_SIZE, augment=None):
    model.train()
    perm = torch.randperm(len(X))
    total_loss, correct = 0.0, 0
    for i in range(0, len(X), batch_size):
        idx = perm[i:i + batch_size]
        xb, yb = X[idx].to(DEVICE), y[idx].to(DEVICE)
        if augment is not None:
            xb = augment(xb)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item() * len(idx)
        correct += (logits.argmax(1) == yb).sum().item()
    return total_loss / len(X), correct / len(X)


def make_optimizer(model, name="adam", lr=1e-3, weight_decay=0.0):
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    # AdamW decouples decay from the adaptive step, so weight_decay acts as true L2 shrinkage
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def fit(model, X_tr, y_tr, X_val, y_val, epochs, optimizer="adam", lr=1e-3, weight_decay=0.0,
        batch_size=BATCH_SIZE, augment=None, verbose=True):
    model.to(DEVICE)
    opt = make_optimizer(model, optimizer, lr, weight_decay)
    history = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "epoch_time"]}
    for epoch in range(epochs):
        t0 = time.perf_counter()
        tr_loss, tr_acc = train_epoch(model, opt, X_tr, y_tr, batch_size, augment)
        if DEVICE.type == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - t0
        va_loss, va_acc = evaluate(model, X_val, y_val)
        for k, v in zip(history, [tr_loss, tr_acc, va_loss, va_acc, elapsed]):
            history[k].append(v)
        if verbose:
            print(f"  epoch {epoch + 1:3d}/{epochs}  train {tr_loss:.3f}/{tr_acc:.3f}  "
                  f"val {va_loss:.3f}/{va_acc:.3f}  {elapsed:.1f}s")
    return history


def cross_validate(build_model, X, y, epochs, k=N_FOLDS, verbose=False, **fit_kwargs):
    histories = []
    for fold, (tr, va) in enumerate(kfold_splits(y, k)):
        set_seed(SEED + fold)
        h = fit(build_model(), X[tr], y[tr], X[va], y[va], epochs, verbose=verbose, **fit_kwargs)
        print(f" fold {fold + 1}/{k}  val acc {h['val_acc'][-1]:.4f}")
        histories.append(h)
    return histories


def cached(name, compute):
    path = RESULTS_DIR / name
    if path.exists():
        return json.loads(path.read_text())
    result = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    return result


def save_fig(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
