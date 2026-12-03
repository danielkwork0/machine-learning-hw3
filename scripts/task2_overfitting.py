import json

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from scripts import common
from scripts.common import (DEVICE, SEED, VAL_FRAC, build_cnn, count_params, fit, load_cifar10, predict, save_fig,
                            set_seed, train_val_split)
from scripts.task1_cnn_vs_mlp import CNN_BASE_WIDTH, config_name

OUT = "task2"
EPOCHS = 40
OPTIMIZER = "sgd"
LR = 0.01
LARGE_WIDTH = 64
DROPOUT = 0.5
WEIGHT_DECAY = 5e-4
ONSET_REL = 0.02
ONSET_PATIENCE = 3
GAP_THRESHOLD = 0.10

RUNS = {
    "w64": {"width": LARGE_WIDTH, "dropout": 0.0, "weight_decay": 0.0},
    "w64_dropout": {"width": LARGE_WIDTH, "dropout": DROPOUT, "weight_decay": 0.0},
    "w64_wd": {"width": LARGE_WIDTH, "dropout": 0.0, "weight_decay": WEIGHT_DECAY},
}
BASE = "w32_task1"
SIZE_RUNS = {BASE: f"width {CNN_BASE_WIDTH} (Task 1 search run)", "w64": f"width {LARGE_WIDTH}"}
REG_RUNS = {
    "w64": "no regularization",
    "w64_dropout": f"dropout p={DROPOUT}",
    "w64_wd": f"weight decay λ={WEIGHT_DECAY:g}",
}
LAYER_NAMES = ["conv1", "conv2", "conv3", "conv4", "conv5", "conv6", "fc1", "fc2"]


def run_dir():
    return common.RESULTS_DIR / OUT


def train_run(name, cfg, X, y, tr, va):
    hist_path, weights_path = run_dir() / f"{name}.json", run_dir() / f"{name}.pt"
    set_seed()
    model = build_cnn(cfg["width"], dropout=cfg["dropout"]).to(DEVICE)
    if hist_path.exists() and weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
        return json.loads(hist_path.read_text()), model
    print(f"[{name}] {cfg}")
    history = fit(model, X[tr], y[tr], X[va], y[va], EPOCHS, optimizer=OPTIMIZER, lr=LR,
                  weight_decay=cfg["weight_decay"])
    run_dir().mkdir(parents=True, exist_ok=True)
    hist_path.write_text(json.dumps(history))
    torch.save(model.state_dict(), weights_path)
    return history, model


def task1_base_history():
    # same split, optimizer, lr and init as the Task 2 runs; only its length (search epochs) differs
    cfg = {"width": CNN_BASE_WIDTH, "optimizer": OPTIMIZER, "lr": LR}
    return json.loads((common.RESULTS_DIR / "task1/search/cnn" / f"{config_name(cfg)}.json").read_text())


def overfit_onset(val_loss):
    # onset = epoch of the val-loss minimum, accepted only once val loss stays more than ONSET_REL above it
    # for ONSET_PATIENCE consecutive epochs, so a single noisy uptick does not count
    best, best_epoch, above = np.inf, 0, 0
    for epoch, loss in enumerate(val_loss):
        if loss < best:
            best, best_epoch, above = loss, epoch, 0
        elif loss > (1 + ONSET_REL) * best:
            above += 1
            if above == ONSET_PATIENCE:
                return best_epoch + 1, epoch + 1
        else:
            above = 0
    return None, None


def gap_onset(h):
    over = np.nonzero(np.array(h["train_acc"]) - np.array(h["val_acc"]) > GAP_THRESHOLD)[0]
    return int(over[0]) + 1 if len(over) else None


def layer_norms(model):
    return [m.weight.detach().norm().item() for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def summarize(cfg, h, params, test_acc=None, norms=None):
    onset, confirmed = overfit_onset(h["val_loss"])
    best = int(np.argmax(h["val_acc"]))
    return {
        **cfg,
        "epochs": len(h["val_loss"]),
        "params": params,
        "onset_epoch": onset,
        "onset_confirmed_epoch": confirmed,
        "gap_onset_epoch": gap_onset(h),
        "min_val_loss": min(h["val_loss"]),
        "final_val_loss": h["val_loss"][-1],
        "best_val_acc": h["val_acc"][best],
        "best_val_epoch": best + 1,
        "final_train_acc": h["train_acc"][-1],
        "final_val_acc": h["val_acc"][-1],
        "final_gap": h["train_acc"][-1] - h["val_acc"][-1],
        "test_acc": test_acc,
        "sec_per_epoch": float(np.mean(h["epoch_time"])),
        "layer_norms": norms,
    }


def print_table(summaries):
    cols = [
        ("params", lambda s: f"{s['params']:,}"),
        ("onset", lambda s: s["onset_epoch"]),
        ("confirmed", lambda s: s["onset_confirmed_epoch"]),
        (f"gap>{GAP_THRESHOLD:.0%}", lambda s: s["gap_onset_epoch"]),
        ("min/final val loss", lambda s: f"{s['min_val_loss']:.3f}/{s['final_val_loss']:.3f}"),
        ("best val acc (ep)", lambda s: f"{s['best_val_acc']:.4f} ({s['best_val_epoch']})"),
        ("final train/val", lambda s: f"{s['final_train_acc']:.3f}/{s['final_val_acc']:.3f}"),
        ("test acc", lambda s: f"{s['test_acc']:.4f}" if s["test_acc"] is not None else "-"),
    ]
    print(f"\n{'run':16s}" + "".join(f"{c:>20s}" for c, _ in cols))
    for name, s in summaries.items():
        print(f"{name:16s}" + "".join(f"{str(fmt(s)):>20s}" for _, fmt in cols))


def plot_curves(runs, histories, summaries, fname, title):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    for i, (name, label) in enumerate(runs.items()):
        h, s, color = histories[name], summaries[name], f"C{i}"
        epochs = np.arange(1, len(h["val_loss"]) + 1)
        gap = np.array(h["train_acc"]) - np.array(h["val_acc"])
        axes[0].plot(epochs, h["train_loss"], "--", color=color)
        axes[0].plot(epochs, h["val_loss"], color=color, label=label)
        axes[1].plot(epochs, h["train_acc"], "--", color=color)
        axes[1].plot(epochs, h["val_acc"], color=color, label=label)
        axes[2].plot(epochs, gap, color=color, label=label)
        if s["onset_epoch"]:
            axes[0].plot(s["onset_epoch"], h["val_loss"][s["onset_epoch"] - 1], "*", color=color, ms=14, mec="k")
            axes[0].plot(s["onset_confirmed_epoch"], h["val_loss"][s["onset_confirmed_epoch"] - 1], "X",
                         color=color, ms=9, mec="k")
        if s["gap_onset_epoch"]:
            axes[2].plot(s["gap_onset_epoch"], gap[s["gap_onset_epoch"] - 1], "o", color=color, ms=8, mec="k")
    axes[0].plot([], [], "k--", label="train (dashed)")
    axes[0].plot([], [], "k*", ms=12, label="onset = val-loss minimum")
    axes[0].plot([], [], "kX", ms=8, label=f"confirmed: >{ONSET_REL:.0%} above min for {ONSET_PATIENCE} epochs")
    axes[2].axhline(GAP_THRESHOLD, color="gray", ls=":", label=f"gap threshold δ={GAP_THRESHOLD:.0%}")
    axes[0].set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss (solid = validation)")
    axes[1].set(xlabel="epoch", ylabel="accuracy", title="Accuracy (solid = validation)")
    axes[2].set(xlabel="epoch", ylabel="train acc − val acc", title="Generalization gap")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    save_fig(fig, fname)


def plot_weights(models, summaries):
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
    bar_w = 0.8 / len(REG_RUNS)
    x = np.arange(len(LAYER_NAMES))
    for i, (name, label) in enumerate(REG_RUNS.items()):
        axes[0].bar(x + i * bar_w, summaries[name]["layer_norms"], bar_w, label=label, color=f"C{i}")
        weights = torch.cat([m.weight.detach().flatten().cpu() for m in models[name].modules()
                             if isinstance(m, (nn.Conv2d, nn.Linear))])
        axes[1].hist(weights.numpy(), bins=200, range=(-0.15, 0.15), histtype="step", density=True,
                     label=f"{label} (‖w‖={weights.norm():.1f})", color=f"C{i}")
    axes[0].set_xticks(x + bar_w * (len(REG_RUNS) - 1) / 2, LAYER_NAMES)
    axes[0].set(ylabel="‖W‖ (L2 norm)", title=f"Per-layer weight norm after {EPOCHS} epochs (width {LARGE_WIDTH})")
    axes[1].set(xlabel="weight value", ylabel="density", yscale="log", title="Distribution of all conv/FC weights")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    save_fig(fig, "task2_weights.png")


def plot_overfit_scores(histories, summaries):
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), gridspec_kw={"width_ratios": [2, 1, 1, 1]})
    names, labels = list(REG_RUNS), list(REG_RUNS.values())
    colors = [f"C{i}" for i in range(len(names))]
    ax = axes[0]
    for name, label, color in zip(names, labels, colors):
        h, s = histories[name], summaries[name]
        epochs = np.arange(1, len(h["val_loss"]) + 1)
        running_min = np.minimum.accumulate(h["val_loss"])
        ax.plot(epochs, h["val_loss"], color=color, label=label)
        ax.fill_between(epochs, running_min, h["val_loss"], color=color, alpha=0.15)
        if s["onset_epoch"]:
            ax.axvline(s["onset_epoch"], color=color, ls=":", lw=1.5)
    ax.set(xlabel="epoch", ylabel="validation loss",
           title="Validation loss; shaded = rise above best-so-far, dotted = onset epoch")
    ax.legend(fontsize=8)
    rise = [100 * (summaries[n]["final_val_loss"] / summaries[n]["min_val_loss"] - 1) for n in names]
    scores = [
        ("Onset epoch (val-loss minimum)\nlater = overfits later", [summaries[n]["onset_epoch"] for n in names], "{:.0f}"),
        ("Val-loss rise after minimum [%]\n(final − min) / min, lower = better", rise, "{:.0f}%"),
        ("Final train − val accuracy gap [%]\nlower = better", [100 * summaries[n]["final_gap"] for n in names],
         "{:.1f}%"),
    ]
    for ax, (title, values, fmt) in zip(axes[1:], scores):
        bars = ax.bar(range(len(names)), values, color=colors)
        ax.bar_label(bars, [fmt.format(v) for v in values])
        ax.set_xticks(range(len(names)), [l.replace(" λ=", "\nλ=").replace(" p=", "\np=") for l in labels],
                      fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.margins(y=0.15)
    for ax in axes:
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle(f"Overfitting scores (width {LARGE_WIDTH}, {EPOCHS} epochs)", y=1.04)
    save_fig(fig, "task2_overfitting_scores.png")


def main():
    X, y, Xt, yt = load_cifar10()
    tr, va = train_val_split(y)
    histories, models, summaries, test_preds = {}, {}, {}, {}
    for name, cfg in RUNS.items():
        histories[name], models[name] = train_run(name, cfg, X, y, tr, va)
        preds = predict(models[name], Xt).argmax(1)
        test_preds[name] = preds.tolist()
        summaries[name] = summarize(cfg, histories[name], count_params(models[name]),
                                    (preds == yt).float().mean().item(), layer_norms(models[name]))
    histories[BASE] = task1_base_history()
    summaries[BASE] = summarize({"width": CNN_BASE_WIDTH, "dropout": 0.0, "weight_decay": 0.0}, histories[BASE],
                                count_params(build_cnn(CNN_BASE_WIDTH)))

    meta = {"seed": SEED, "device": DEVICE.type, "n_train": len(tr), "n_val": len(va), "val_frac": VAL_FRAC,
            "epochs": EPOCHS, "optimizer": OPTIMIZER, "lr": LR, "init": "pytorch_default", "onset_rel": ONSET_REL,
            "onset_patience": ONSET_PATIENCE, "gap_threshold": GAP_THRESHOLD, "layer_names": LAYER_NAMES}
    (run_dir() / "summary.json").write_text(json.dumps({"meta": meta, **summaries}, indent=2))
    (run_dir() / "test_predictions.json").write_text(json.dumps({"y_true": yt.tolist(), **test_preds}))
    print_table(summaries)
    plot_curves(SIZE_RUNS, histories, summaries, "task2_size_curves.png",
                "Effect of model size on overfitting (no regularization)")
    plot_curves(REG_RUNS, histories, summaries, "task2_regularization_curves.png",
                f"Dropout vs weight decay on the large CNN (width {LARGE_WIDTH})")
    plot_weights(models, summaries)
    plot_overfit_scores(histories, summaries)


if __name__ == "__main__":
    main()
