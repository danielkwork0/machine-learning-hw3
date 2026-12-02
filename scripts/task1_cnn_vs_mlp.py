import itertools
import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.transforms.functional import gaussian_blur

from scripts import common
from scripts.common import (CLASSES, DEVICE, N_FOLDS, SEED, VAL_FRAC, activation_memory_mb, build_cnn, build_mlp,
                            cached, count_params, cross_validate, denormalize, fit, load_cifar10, param_memory_mb,
                            predict, save_fig, set_seed, train_val_split)

OUT = "task1"
MLP_EPOCHS = 30
CNN_EPOCHS = 15
TARGET_ACC = 0.5
MLP_HIDDEN = [[512, 256], [1024, 512], [2048, 1024, 512]]
MLP_LRS = [1e-3, 3e-4]
MLP_DROPOUTS = [0.0, 0.3]
CNN_WIDTHS = [16, 32, 64]
# SGD needs a ~10x larger step than Adam, so each optimizer gets its own lr range
CNN_OPTIMIZERS = [("adam", 1e-3), ("adam", 3e-4), ("sgd", 0.05), ("sgd", 0.01)]
# width 64 wins the search by ~2.6 pts but costs 2.4x per epoch; 32 is kept as the base so 64 is Task 2's large model
CNN_BASE_WIDTH = 32
N_MLP_WEIGHTS_SHOWN = 48
N_FEATURE_MAPS_SHOWN = 8
FEATURE_MAP_IMAGE = 7
VIS_STEPS = 300
VIS_LR = 0.05
VIS_L2 = 1e-3
VIS_JITTER = 2
VIS_BLUR_EVERY = 10


def mlp_configs():
    for hidden, lr, dropout in itertools.product(MLP_HIDDEN, MLP_LRS, MLP_DROPOUTS):
        yield {"hidden": hidden, "dropout": dropout, "optimizer": "adam", "lr": lr}


def cnn_configs():
    for width, (optimizer, lr) in itertools.product(CNN_WIDTHS, CNN_OPTIMIZERS):
        yield {"width": width, "optimizer": optimizer, "lr": lr}


MODELS = {
    "mlp": {"build": lambda c: build_mlp(c["hidden"], c["dropout"]), "configs": mlp_configs, "epochs": MLP_EPOCHS},
    "cnn": {"build": lambda c: build_cnn(c["width"]), "configs": cnn_configs, "epochs": CNN_EPOCHS},
}


def config_name(cfg):
    return "_".join(f"{k}={'-'.join(map(str, v)) if isinstance(v, list) else v}" for k, v in cfg.items())


def search(kind, X, y, tr, va):
    spec = MODELS[kind]
    runs = []
    for cfg in spec["configs"]():
        print(f"[{kind} search] {cfg}")

        def run():
            set_seed()
            return fit(spec["build"](cfg), X[tr], y[tr], X[va], y[va], spec["epochs"],
                       optimizer=cfg["optimizer"], lr=cfg["lr"])

        runs.append({"config": cfg, "history": cached(f"{OUT}/search/{kind}/{config_name(cfg)}.json", run)})
    return runs


def best_run(runs):
    return max(runs, key=lambda r: max(r["history"]["val_acc"]))


def chosen_run(kind, runs):
    if kind == "cnn":
        runs = [r for r in runs if r["config"]["width"] == CNN_BASE_WIDTH]
    return best_run(runs)


def best_epoch(run):
    return int(np.argmax(run["history"]["val_acc"])) + 1


def final_model(kind, cfg, epochs, X, y):
    path = common.RESULTS_DIR / OUT / f"final_{kind}.pt"
    history_path = common.RESULTS_DIR / OUT / f"final_{kind}_history.json"
    model = MODELS[kind]["build"](cfg).to(DEVICE)
    if path.exists() and history_path.exists():
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        return model
    print(f"[{kind} final] training on all {len(X)} images for {epochs} epochs")
    set_seed()
    # no validation set left once all training data is used, so val_* here is measured on training images
    h = fit(model, X, y, X[:1000], y[:1000], epochs, optimizer=cfg["optimizer"], lr=cfg["lr"], verbose=False)
    history = {k: h[k] for k in ["train_loss", "train_acc", "epoch_time"]}
    history_path.write_text(json.dumps(history))
    torch.save(model.state_dict(), path)
    return model


def save_test_predictions(kind, model, Xt, yt):
    logits = predict(model, Xt)
    preds = logits.argmax(1)
    result = {"y_true": yt.tolist(), "y_pred": preds.tolist(), "probs": logits.softmax(1).tolist()}
    (common.RESULTS_DIR / OUT / f"test_predictions_{kind}.json").write_text(json.dumps(result))
    return (preds == yt).float().mean().item()


def summarize(kind, runs, cv, model, test_acc):
    best = chosen_run(kind, runs)
    h = best["history"]
    reached = np.nonzero(np.array(h["val_acc"]) >= TARGET_ACC)[0]
    cv_acc = [fold["val_acc"][-1] for fold in cv]
    search_acc = [max(r["history"]["val_acc"]) for r in runs]
    p_mb, a_mb = param_memory_mb(model), activation_memory_mb(model)
    # weights + gradients + optimizer state (Adam keeps 2 moments, SGD-momentum keeps 1)
    n_copies = 4 if best["config"]["optimizer"] == "adam" else 3
    return {
        "config": best["config"],
        "epochs": best_epoch(best),
        "cv_mean": float(np.mean(cv_acc)),
        "cv_std": float(np.std(cv_acc)),
        "test_acc": test_acc,
        "params": count_params(model),
        "param_mb": p_mb,
        "activation_mb": a_mb,
        "train_mb": n_copies * p_mb + a_mb,
        "sec_per_epoch": float(np.mean(h["epoch_time"])),
        "sec_to_target": float(np.cumsum(h["epoch_time"])[reached[0]]) if len(reached) else None,
        "search_best_config": best_run(runs)["config"],
        "n_configs": len(runs),
        "search_min": min(search_acc),
        "search_max": max(search_acc),
    }


def print_table(summaries):
    rows = [
        ("best config", lambda s: config_name(s["config"])),
        ("epochs", lambda s: s["epochs"]),
        ("5-fold CV acc", lambda s: f"{s['cv_mean']:.4f} ± {s['cv_std']:.4f}"),
        ("test acc", lambda s: f"{s['test_acc']:.4f}"),
        ("parameters", lambda s: f"{s['params']:,}"),
        ("weights MB", lambda s: f"{s['param_mb']:.1f}"),
        ("activations MB / batch", lambda s: f"{s['activation_mb']:.1f}"),
        ("training MB (est.)", lambda s: f"{s['train_mb']:.1f}"),
        ("sec / epoch", lambda s: f"{s['sec_per_epoch']:.1f}"),
        (f"sec to {TARGET_ACC:.0%} val", lambda s: f"{s['sec_to_target']:.1f}" if s["sec_to_target"] else "never"),
        ("search val acc range", lambda s: f"{s['search_min']:.3f} – {s['search_max']:.3f} ({s['n_configs']} cfgs)"),
    ]
    print(f"\n{'':24s}{'MLP':>36s}{'CNN':>36s}")
    for label, fmt in rows:
        print(f"{label:24s}{str(fmt(summaries['mlp'])):>36s}{str(fmt(summaries['cnn'])):>36s}")


def plot_search(all_runs):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (kind, runs) in zip(axes, all_runs.items()):
        runs = sorted(runs, key=lambda r: max(r["history"]["val_acc"]))
        acc = [max(r["history"]["val_acc"]) for r in runs]
        chosen = chosen_run(kind, runs)
        colors = ["tab:red" if r is chosen else "tab:blue" if kind == "mlp" else "tab:orange" for r in runs]
        ax.barh(range(len(runs)), acc, color=colors)
        ax.set_yticks(range(len(runs)), [config_name(r["config"]) for r in runs], fontsize=7)
        ax.set_xlim(min(acc) - 0.05, max(acc) + 0.02)
        ax.set_xlabel("best validation accuracy")
        ax.set_title(f"{kind.upper()} hyperparameter search ({MODELS[kind]['epochs']} epochs)")
    save_fig(fig, "task1_search.png")


def plot_search_curves(all_runs):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row, (kind, runs) in enumerate(all_runs.items()):
        best = chosen_run(kind, runs)
        for r in runs:
            h = r["history"]
            epochs = np.arange(1, len(h["val_acc"]) + 1)
            lw, alpha = (2.5, 1) if r is best else (1, 0.35)
            label = config_name(r["config"]) if r is best else None
            axes[row, 0].plot(epochs, h["val_acc"], lw=lw, alpha=alpha, label=label)
            axes[row, 1].plot(epochs, h["val_loss"], lw=lw, alpha=alpha)
        axes[row, 0].set(xlabel="epoch", ylabel="val accuracy", title=f"{kind.upper()} search: validation accuracy")
        axes[row, 1].set(xlabel="epoch", ylabel="val loss", title=f"{kind.upper()} search: validation loss")
        axes[row, 0].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    save_fig(fig, "task1_search_curves.png")


def plot_curves(all_runs):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for kind, runs in all_runs.items():
        h = chosen_run(kind, runs)["history"]
        color = "tab:blue" if kind == "mlp" else "tab:orange"
        epochs = np.arange(1, len(h["val_acc"]) + 1)
        axes[0].plot(epochs, h["train_acc"], "--", color=color, label=f"{kind.upper()} train")
        axes[0].plot(epochs, h["val_acc"], color=color, label=f"{kind.upper()} val")
        axes[1].plot(np.cumsum(h["epoch_time"]), h["val_acc"], color=color, label=kind.upper())
    axes[0].set(xlabel="epoch", ylabel="accuracy", title="Chosen configs: learning curves")
    axes[1].set(xlabel="training time [s]", ylabel="validation accuracy", title="Accuracy vs wall-clock time")
    axes[1].axhline(TARGET_ACC, color="gray", ls=":", lw=1)
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    save_fig(fig, "task1_curves.png")


def to_image(w):
    w = w - w.amin(dim=(-3, -2, -1), keepdim=True)
    return (w / w.amax(dim=(-3, -2, -1), keepdim=True)).permute(0, 2, 3, 1).cpu().numpy()


def plot_mlp_weights(mlp):
    W = mlp[1].weight.detach()
    top = W.norm(dim=1).argsort(descending=True)[:N_MLP_WEIGHTS_SHOWN]
    images = to_image(W[top].view(-1, 3, 32, 32))
    fig, axes = plt.subplots(6, 8, figsize=(10, 7.5))
    for ax, img in zip(axes.flat, images):
        ax.imshow(img)
        ax.axis("off")
    fig.suptitle(f"MLP first-layer weights: {N_MLP_WEIGHTS_SHOWN} largest-norm neurons, each reshaped to 32×32×3")
    save_fig(fig, "task1_mlp_weights.png")


def plot_cnn_filters(cnn):
    images = to_image(cnn[0][0].weight.detach())
    fig, axes = plt.subplots(4, len(images) // 4, figsize=(10, 5))
    for ax, img in zip(axes.flat, images):
        ax.imshow(img, interpolation="nearest")
        ax.axis("off")
    fig.suptitle("CNN first-layer filters (3×3×3)")
    save_fig(fig, "task1_cnn_filters.png")


@torch.no_grad()
def plot_feature_maps(cnn, Xt, yt):
    x = Xt[FEATURE_MAP_IMAGE:FEATURE_MAP_IMAGE + 1].to(DEVICE)
    cnn.eval()
    fig, axes = plt.subplots(3, N_FEATURE_MAPS_SHOWN + 1, figsize=(14, 5))
    h = x
    for row, block in enumerate(cnn[:3]):
        h = block(h)
        axes[row, 0].imshow(denormalize(x)[0].permute(1, 2, 0).cpu())
        axes[row, 0].set_ylabel(f"block {row + 1}\n{h.shape[-1]}×{h.shape[-1]}")
        for c in range(N_FEATURE_MAPS_SHOWN):
            axes[row, c + 1].imshow(h[0, c].cpu(), cmap="viridis")
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"CNN feature maps after each block (test image: {CLASSES[yt[FEATURE_MAP_IMAGE]]})")
    save_fig(fig, "task1_feature_maps.png")


def class_maximization(model):
    model.eval()
    target = torch.arange(len(CLASSES), device=DEVICE)
    x = torch.zeros(len(CLASSES), 3, 32, 32, device=DEVICE, requires_grad=True)
    opt = torch.optim.Adam([x], lr=VIS_LR)
    for step in range(VIS_STEPS):
        # jitter + periodic blur (Olah et al.) keep the ascent from exploiting high-frequency pixel noise
        dx, dy = np.random.randint(-VIS_JITTER, VIS_JITTER + 1, 2)
        logits = model(torch.roll(x, (int(dx), int(dy)), dims=(2, 3)))
        loss = -logits.gather(1, target[:, None]).sum() + VIS_L2 * (x ** 2).sum()
        x.grad = torch.autograd.grad(loss, x)[0]
        opt.step()
        if step % VIS_BLUR_EVERY == 0:
            with torch.no_grad():
                x.copy_(gaussian_blur(x, 3, 0.5))
    with torch.no_grad():
        probs = model(x).softmax(1).gather(1, target[:, None]).squeeze(1).cpu()
    return to_image(x.detach()), probs


def plot_class_maximization(models):
    fig, axes = plt.subplots(len(models), len(CLASSES), figsize=(2 * len(CLASSES), 2.4 * len(models)))
    for row, (kind, model) in enumerate(models.items()):
        images, probs = class_maximization(model)
        for col, (img, p) in enumerate(zip(images, probs)):
            axes[row, col].imshow(img)
            axes[row, col].set_title(f"{CLASSES[col]} ({p:.2f})", fontsize=9)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        axes[row, 0].set_ylabel(kind.upper(), fontsize=12)
    fig.suptitle("Class maximization: input optimized by gradient ascent to maximize each class score "
                 "(title = resulting class probability)")
    save_fig(fig, "task1_class_maximization.png")


def main():
    X, y, Xt, yt = load_cifar10()
    tr, va = train_val_split(y)
    all_runs, models, summaries = {}, {}, {}
    for kind, spec in MODELS.items():
        runs = search(kind, X, y, tr, va)
        best = chosen_run(kind, runs)
        cfg, epochs = best["config"], best_epoch(best)
        print(f"[{kind} cv] {cfg}, {epochs} epochs")
        cv = cached(f"{OUT}/cv_{kind}.json", lambda: cross_validate(
            lambda: spec["build"](cfg), X, y, epochs, optimizer=cfg["optimizer"], lr=cfg["lr"]))
        model = final_model(kind, cfg, epochs, X, y)
        test_acc = save_test_predictions(kind, model, Xt, yt)
        all_runs[kind], models[kind] = runs, model
        summaries[kind] = summarize(kind, runs, cv, model, test_acc)

    meta = {"seed": SEED, "device": DEVICE.type, "n_train": len(tr), "n_val": len(va), "val_frac": VAL_FRAC,
            "n_folds": N_FOLDS, "n_test": len(yt), "search_epochs": {k: v["epochs"] for k, v in MODELS.items()}}
    (common.RESULTS_DIR / OUT / "summary.json").write_text(json.dumps({"meta": meta, **summaries}, indent=2))
    print_table(summaries)
    plot_search(all_runs)
    plot_search_curves(all_runs)
    plot_curves(all_runs)
    plot_mlp_weights(models["mlp"])
    plot_cnn_filters(models["cnn"])
    plot_feature_maps(models["cnn"], Xt, yt)
    plot_class_maximization(models)


if __name__ == "__main__":
    main()
