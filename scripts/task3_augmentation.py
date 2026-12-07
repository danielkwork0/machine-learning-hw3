import json

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix

from scripts import common
from scripts.common import (CLASSES, DEVICE, SEED, VAL_FRAC, build_cnn, denormalize, fit, load_cifar10, predict,
                            save_fig, set_seed, train_val_split)
from scripts.task1_cnn_vs_mlp import CNN_BASE_WIDTH
from scripts.task2_overfitting import EPOCHS, LR, OPTIMIZER, overfit_onset

OUT = "task3"
CROP_PAD = 4
ROTATION_DEG = 15
# sampling scale: < 1 zooms in, > 1 zooms out (exposing a border)
ZOOM_RANGE = (0.8, 1.2)
FLIP_P = 0.5
TRANSFORMS = ["crop", "rotation", "zoom", "hflip", "vflip"]
RUNS = {
    "none": [],
    **{t: [t] for t in TRANSFORMS},
    "all": TRANSFORMS,
    "all_no_vflip": [t for t in TRANSFORMS if t != "vflip"],
}
LABELS = {
    "none": "no augmentation",
    "crop": f"random crop (pad {CROP_PAD})",
    "rotation": f"rotation ±{ROTATION_DEG}°",
    "zoom": f"zoom ×{1 / ZOOM_RANGE[1]:.2f}–{1 / ZOOM_RANGE[0]:.2f}",
    "hflip": "horizontal flip",
    "vflip": "vertical flip",
    "all": "all five",
    "all_no_vflip": "all except vertical flip",
}
DEMO_CLASSES = ["airplane", "automobile", "cat", "horse", "ship"]


def run_dir():
    return common.RESULTS_DIR / OUT


def augment(x, transforms, flip_p=FLIP_P):
    n, dev = len(x), x.device
    if "hflip" in transforms:
        x = torch.where(torch.rand(n, 1, 1, 1, device=dev) < flip_p, x.flip(3), x)
    if "vflip" in transforms:
        x = torch.where(torch.rand(n, 1, 1, 1, device=dev) < flip_p, x.flip(2), x)
    if not {"crop", "rotation", "zoom"} & set(transforms):
        return x
    angle, scale, shift = torch.zeros(n, device=dev), torch.ones(n, device=dev), torch.zeros(n, 2, device=dev)
    if "rotation" in transforms:
        angle = torch.deg2rad(torch.empty(n, device=dev).uniform_(-ROTATION_DEG, ROTATION_DEG))
    if "zoom" in transforms:
        scale = torch.empty(n, device=dev).uniform_(*ZOOM_RANGE)
    if "crop" in transforms:
        # a whole-pixel shift of up to CROP_PAD = a random 32×32 crop of the image padded by CROP_PAD on each side
        shift = torch.randint(-CROP_PAD, CROP_PAD + 1, (n, 2), device=dev) * 2 / x.shape[-1]
    cos, sin = scale * angle.cos(), scale * angle.sin()
    theta = torch.stack([torch.stack([cos, -sin, shift[:, 0]], 1), torch.stack([sin, cos, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    # zero in normalized space is the dataset mean colour, so exposed borders come out grey
    return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)


def train_run(name, transforms, X, y, tr, va):
    hist_path, weights_path = run_dir() / f"{name}.json", run_dir() / f"{name}.pt"
    set_seed()
    model = build_cnn(CNN_BASE_WIDTH).to(DEVICE)
    if hist_path.exists() and weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
        return json.loads(hist_path.read_text()), model
    print(f"[{name}] {transforms}")
    aug = (lambda xb: augment(xb, transforms)) if transforms else None
    history = fit(model, X[tr], y[tr], X[va], y[va], EPOCHS, optimizer=OPTIMIZER, lr=LR, augment=aug)
    run_dir().mkdir(parents=True, exist_ok=True)
    hist_path.write_text(json.dumps(history))
    torch.save(model.state_dict(), weights_path)
    return history, model


def summarize(transforms, h, y_true, y_pred):
    onset, _ = overfit_onset(h["val_loss"])
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    return {
        "transforms": transforms,
        "onset_epoch": onset,
        "min_val_loss": min(h["val_loss"]),
        "final_val_loss": h["val_loss"][-1],
        "best_val_acc": max(h["val_acc"]),
        "final_train_acc": h["train_acc"][-1],
        "final_val_acc": h["val_acc"][-1],
        "final_gap": h["train_acc"][-1] - h["val_acc"][-1],
        "test_acc": float((y_pred == y_true).mean()),
        "per_class_acc": np.diag(cm).tolist(),
        "sec_per_epoch": float(np.mean(h["epoch_time"])),
    }


def print_table(summaries):
    cols = [
        ("onset", lambda s: s["onset_epoch"]),
        ("min/final val loss", lambda s: f"{s['min_val_loss']:.3f}/{s['final_val_loss']:.3f}"),
        ("final train/val", lambda s: f"{s['final_train_acc']:.3f}/{s['final_val_acc']:.3f}"),
        ("test acc", lambda s: f"{s['test_acc']:.4f}"),
        ("sec/epoch", lambda s: f"{s['sec_per_epoch']:.1f}"),
    ]
    print(f"\n{'run':16s}" + "".join(f"{c:>20s}" for c, _ in cols))
    for name, s in summaries.items():
        print(f"{name:16s}" + "".join(f"{str(fmt(s)):>20s}" for _, fmt in cols))


def plot_transforms(Xt, yt):
    idx = [int(torch.nonzero(yt == CLASSES.index(c))[0]) for c in DEMO_CLASSES]
    x = Xt[idx].to(DEVICE)
    cols = {"original": []} | {t: [t] for t in TRANSFORMS} | {"all": TRANSFORMS}
    set_seed()
    fig, axes = plt.subplots(len(idx), len(cols), figsize=(1.8 * len(cols), 1.9 * len(idx)))
    for col, (name, transforms) in enumerate(cols.items()):
        images = denormalize(augment(x, transforms, flip_p=1.0)).permute(0, 2, 3, 1).cpu()
        for row, img in enumerate(images):
            axes[row, col].imshow(img)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        axes[0, col].set_title(LABELS.get(name, name), fontsize=9)
    for row, c in enumerate(DEMO_CLASSES):
        axes[row, 0].set_ylabel(c)
    fig.suptitle("Augmentations applied to test images (one random draw each; flips forced on for the demo)")
    save_fig(fig, "task3_transforms.png")


def plot_curves(histories):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    for i, (name, h) in enumerate(histories.items()):
        epochs = np.arange(1, len(h["val_loss"]) + 1)
        style = {"color": "k" if name == "none" else f"C{i}", "lw": 2.5 if name in ("none", "all_no_vflip") else 1.2}
        axes[0].plot(epochs, h["val_loss"], label=LABELS[name], **style)
        axes[1].plot(epochs, h["val_acc"], label=LABELS[name], **style)
        axes[2].plot(epochs, np.array(h["train_acc"]) - np.array(h["val_acc"]), label=LABELS[name], **style)
    axes[0].set(xlabel="epoch", ylabel="cross-entropy loss", title="Validation loss")
    axes[1].set(xlabel="epoch", ylabel="accuracy", title="Validation accuracy")
    axes[2].set(xlabel="epoch", ylabel="train acc − val acc", title="Generalization gap")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"CNN width {CNN_BASE_WIDTH}, {EPOCHS} epochs, with and without augmentation")
    save_fig(fig, "task3_curves.png")


def plot_test_acc(summaries):
    names = sorted(summaries, key=lambda n: summaries[n]["test_acc"])
    acc = [100 * summaries[n]["test_acc"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.barh(range(len(names)), acc, color=["k" if n == "none" else "tab:orange" for n in names])
    ax.bar_label(bars, [f"{a:.1f}%" for a in acc], padding=3)
    ax.axvline(100 * summaries["none"]["test_acc"], color="k", ls=":", lw=1)
    ax.set_yticks(range(len(names)), [LABELS[n] for n in names])
    ax.set_xlim(min(acc) - 3, max(acc) + 2)
    ax.set(xlabel="test accuracy [%]", title="Test accuracy by augmentation (dotted = no augmentation)")
    ax.grid(alpha=0.3, axis="x")
    save_fig(fig, "task3_test_acc.png")


def plot_confusion(y_true, test_preds, best):
    cms = {n: 100 * confusion_matrix(y_true, test_preds[n], normalize="true") for n in ("none", best)}
    diff = cms[best] - cms["none"]
    lim = np.abs(diff).max()
    fig, axes = plt.subplots(1, 3, figsize=(20, 6), gridspec_kw={"wspace": 0.35})
    panels = [(cms["none"], LABELS["none"], "Blues", 0, 100), (cms[best], LABELS[best], "Blues", 0, 100),
              (diff, f"{LABELS[best]} − no augmentation", "RdBu", -lim, lim)]
    for ax, (cm, title, cmap, vmin, vmax) in zip(axes, panels):
        im = ax.imshow(cm, cmap=cmap, vmin=vmin, vmax=vmax)
        for i, j in np.ndindex(cm.shape):
            ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=7,
                    color="w" if cmap == "Blues" and cm[i, j] > 50 else "k")
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=8)
        ax.set(xlabel="predicted", ylabel="true", title=title)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Test confusion matrices, % of each true class (diagonal = per-class accuracy)")
    save_fig(fig, "task3_confusion.png")


def plot_per_class(summaries, best):
    base = np.array(summaries["none"]["per_class_acc"])
    shown = [best, "vflip"] if best != "vflip" else [best]
    bar_w = 0.8 / len(shown)
    x = np.arange(len(CLASSES))
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for i, name in enumerate(shown):
        delta = 100 * (np.array(summaries[name]["per_class_acc"]) - base)
        ax.bar(x + i * bar_w, delta, bar_w, label=LABELS[name], color=f"C{i + 1}")
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x + bar_w * (len(shown) - 1) / 2, CLASSES)
    ax.set(ylabel="Δ per-class test accuracy\n(run − no augmentation) [% points]", title="Per-class effect of augmentation")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    save_fig(fig, "task3_per_class.png")


def main():
    X, y, Xt, yt = load_cifar10()
    tr, va = train_val_split(y)
    plot_transforms(Xt, yt)
    y_true = yt.numpy()
    histories, summaries, test_preds = {}, {}, {}
    for name, transforms in RUNS.items():
        histories[name], model = train_run(name, transforms, X, y, tr, va)
        test_preds[name] = predict(model, Xt).argmax(1).numpy()
        summaries[name] = summarize(transforms, histories[name], y_true, test_preds[name])
    # chosen on validation accuracy so the test set stays a one-time measurement
    best = max((n for n in RUNS if n != "none"), key=lambda n: summaries[n]["final_val_acc"])

    meta = {"seed": SEED, "device": DEVICE.type, "n_train": len(tr), "n_val": len(va), "val_frac": VAL_FRAC,
            "width": CNN_BASE_WIDTH, "epochs": EPOCHS, "optimizer": OPTIMIZER, "lr": LR, "crop_pad": CROP_PAD,
            "rotation_deg": ROTATION_DEG, "zoom_range": ZOOM_RANGE, "flip_p": FLIP_P, "best_augmented": best}
    (run_dir() / "summary.json").write_text(json.dumps({"meta": meta, **summaries}, indent=2))
    (run_dir() / "test_predictions.json").write_text(
        json.dumps({"y_true": y_true.tolist(), **{n: p.tolist() for n, p in test_preds.items()}}))
    print_table(summaries)
    print(f"\nbest augmented run (by val acc): {best}")
    plot_curves(histories)
    plot_test_acc(summaries)
    plot_confusion(y_true, test_preds, best)
    plot_per_class(summaries, best)


if __name__ == "__main__":
    main()
