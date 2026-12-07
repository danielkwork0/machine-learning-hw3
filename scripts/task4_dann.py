import io
import json
import math
import time

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts import common
from scripts.common import (CLASSES, DEVICE, EVAL_BATCH_SIZE, SEED, build_cnn, build_mlp, channel_stats, denormalize,
                            load_cifar10, make_optimizer, predict, save_fig, set_seed, train_val_split)
from scripts.task1_cnn_vs_mlp import CNN_BASE_WIDTH
from scripts.task2_overfitting import EPOCHS, LR, OPTIMIZER

OUT = "task4"
STL_DIR = common.ROOT.parent / "STL10"
# label order of the downloaded parquet files (checked by eye), not the standard STL-10 order
STL_FILE_CLASSES = ["airplane", "truck", "bird", "automobile", "cat", "deer", "dog", "horse", "monkey", "ship"]
SHARED = [c for c in CLASSES if c in STL_FILE_CLASSES]
DOMAINS = {"cifar": "CIFAR-10", "stl": "STL-10"}
DOMAIN_BATCH = 64
DOMAIN_HIDDEN = 256
LAMBDA_MAX = 1.0
LAMBDA_GAMMA = 10
# sign of lambda picks what the trunk does with the domain label: > 0 hide it, 0 ignore it, < 0 learn it
RUNS = {"cnn": 0.0, "dann": LAMBDA_MAX, "cnn_domain": -LAMBDA_MAX}
# whether the class loss sees STL's content labels; "uda" = unsupervised domain adaptation (STL labels hidden)
SETTINGS = {"supervised": True, "uda": False}
LABELS = {"mlp_t1": "Task 1 MLP (CIFAR only)", "cnn_t1": "Task 1 CNN (CIFAR only)", "cnn": "CNN",
          "dann": "DANN", "cnn_domain": "CNN + domain loss"}
SETTING_LABELS = {"supervised": "STL labels used", "uda": "STL labels hidden (UDA)"}
DEMO_CLASSES = ["airplane", "automobile", "bird", "dog", "horse", "ship"]
N_DEMO = 5
TSNE_PER_DOMAIN = 1000


def run_dir(setting=None):
    return common.RESULTS_DIR / OUT / (setting or "")


def fig_name(setting, name):
    (common.FIG_DIR / OUT / (setting or "")).mkdir(parents=True, exist_ok=True)
    return f"{OUT}/{setting}/{name}" if setting else f"{OUT}/{name}"


def keep_shared(X, y, names):
    lut = torch.tensor([SHARED.index(n) if n in SHARED else -1 for n in names])
    y = lut[y]
    return X[y >= 0], y[y >= 0]


def load_stl(split):
    table = pq.read_table(next(STL_DIR.glob(f"{split}-*.parquet")))
    images = [np.array(Image.open(io.BytesIO(r["bytes"])).convert("RGB")) for r in table.column("image").to_pylist()]
    X = F.avg_pool2d(torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255.0, 3)
    # normalized with CIFAR's stats, so STL's colour difference stays part of the domain shift
    mean, std = channel_stats()
    return keep_shared((X - mean) / std, torch.tensor(table.column("label").to_pylist()), STL_FILE_CLASSES)


def load_data():
    X, y, Xt, yt = load_cifar10()
    train = {"cifar": keep_shared(X, y, CLASSES), "stl": load_stl("train")}
    test = {"cifar": keep_shared(Xt, yt, CLASSES), "stl": load_stl("test")}
    data = {}
    for dom, (X, y) in train.items():
        tr, va = train_val_split(y)
        data[dom] = {"train": (X[tr], y[tr]), "val": (X[va], y[va]), "test": test[dom]}
    return data


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


class DANN(nn.Module):
    def __init__(self):
        super().__init__()
        cnn = build_cnn(CNN_BASE_WIDTH)
        n_features = cnn[-1].in_features
        self.features = cnn[:-1]
        self.classifier = nn.Linear(n_features, len(SHARED))
        self.domain = nn.Sequential(nn.Linear(n_features, DOMAIN_HIDDEN), nn.ReLU(), nn.Linear(DOMAIN_HIDDEN, 1))
        # at lam = 0 the domain head still trains but sends no gradient into the trunk: a plain CNN on the same
        # batches, with the head acting only as a probe of how separable its features are
        self.lam = 0.0

    def forward(self, x):
        f = self.features(x)
        return self.classifier(f), self.domain(GradReverse.apply(f, self.lam)).squeeze(1)


def lambda_at(progress, lam_max):
    return lam_max * (2 / (1 + math.exp(-LAMBDA_GAMMA * progress)) - 1)


def train_epoch(model, opt, data, epoch, lam_max, stl_labels):
    model.train()
    (Xs, ys), (Xt, yt) = data["cifar"]["train"], data["stl"]["train"]
    n_steps = len(Xs) // DOMAIN_BATCH
    perm_s = torch.randperm(len(Xs))
    # STL is ~9x smaller, so it is reshuffled and cycled to fill half of every batch
    perm_t = torch.cat([torch.randperm(len(Xt)) for _ in range(math.ceil(n_steps * DOMAIN_BATCH / len(Xt)))])
    d = torch.cat([torch.zeros(DOMAIN_BATCH), torch.ones(DOMAIN_BATCH)]).to(DEVICE)
    n_cls = 2 * DOMAIN_BATCH if stl_labels else DOMAIN_BATCH
    totals = np.zeros(3)
    for step in range(n_steps):
        model.lam = lambda_at((epoch + step / n_steps) / EPOCHS, lam_max)
        i = slice(step * DOMAIN_BATCH, (step + 1) * DOMAIN_BATCH)
        # one forward pass over both halves, so BatchNorm statistics can't differ by domain
        x = torch.cat([Xs[perm_s[i]], Xt[perm_t[i]]]).to(DEVICE)
        y = torch.cat([ys[perm_s[i]], yt[perm_t[i]]]).to(DEVICE)
        class_logits, domain_logits = model(x)
        cls_loss = F.cross_entropy(class_logits[:n_cls], y[:n_cls])
        dom_loss = F.binary_cross_entropy_with_logits(domain_logits, d)
        opt.zero_grad()
        (cls_loss + dom_loss).backward()
        opt.step()
        totals += [cls_loss.item(), dom_loss.item(), ((domain_logits > 0) == d.bool()).float().mean().item()]
    return totals / n_steps


@torch.no_grad()
def predict_both(model, X):
    model.eval()
    out = [model(X[i:i + EVAL_BATCH_SIZE].to(DEVICE)) for i in range(0, len(X), EVAL_BATCH_SIZE)]
    return torch.cat([o[0] for o in out]).cpu(), torch.cat([o[1] for o in out]).cpu()


@torch.no_grad()
def features(model, X):
    model.eval()
    return torch.cat([model.features(X[i:i + EVAL_BATCH_SIZE].to(DEVICE)) for i in range(0, len(X), EVAL_BATCH_SIZE)]).cpu()


def evaluate(model, data, split):
    out = {}
    for is_stl, dom in enumerate(DOMAINS):
        X, y = data[dom][split]
        cls, dl = predict_both(model, X)
        out[f"loss_{dom}"] = F.cross_entropy(cls, y).item()
        out[f"acc_{dom}"] = (cls.argmax(1) == y).float().mean().item()
        out[f"domain_acc_{dom}"] = ((dl > 0) == bool(is_stl)).float().mean().item()
    # mean of the per-domain rates, since the STL split is ~9x smaller
    out["domain_acc"] = (out["domain_acc_cifar"] + out["domain_acc_stl"]) / 2
    return out


def train_run(setting, name, lam_max, data):
    hist_path, weights_path = run_dir(setting) / f"{name}.json", run_dir(setting) / f"{name}.pt"
    set_seed()
    model = DANN().to(DEVICE)
    if hist_path.exists() and weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
        return json.loads(hist_path.read_text()), model
    print(f"[{setting}/{name}] lambda max {lam_max}")
    opt = make_optimizer(model, OPTIMIZER, LR)
    history = {}
    for epoch in range(EPOCHS):
        t0 = time.perf_counter()
        cls_loss, dom_loss, dom_acc = train_epoch(model, opt, data, epoch, lam_max, SETTINGS[setting])
        if DEVICE.type == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - t0
        val = evaluate(model, data, "val")
        row = {"train_cls_loss": cls_loss, "train_domain_loss": dom_loss, "train_domain_acc": dom_acc,
               "lambda": model.lam, **{f"val_{k}": v for k, v in val.items()}, "epoch_time": elapsed}
        for k, v in row.items():
            history.setdefault(k, []).append(v)
        print(f"  epoch {epoch + 1:3d}/{EPOCHS}  cls {cls_loss:.3f}  dom {dom_loss:.3f}/{dom_acc:.3f}  "
              f"val cifar {val['acc_cifar']:.3f}  stl {val['acc_stl']:.3f}  dom {val['domain_acc']:.3f}  "
              f"lam {model.lam:.2f}  {elapsed:.1f}s")
    run_dir(setting).mkdir(parents=True, exist_ok=True)
    hist_path.write_text(json.dumps(history))
    torch.save(model.state_dict(), weights_path)
    return history, model


def domain_probe(model, data):
    # a fresh linear probe on frozen features: the adversarial head can be fooled while domain info is still there
    def xy(split):
        f = [features(model, data[dom][split][0]) for dom in DOMAINS]
        return torch.cat(f).numpy(), np.repeat([0, 1], [len(x) for x in f])

    probe = LogisticRegression(max_iter=2000, class_weight="balanced").fit(*xy("val"))
    X, d = xy("test")
    pred = probe.predict(X)
    return float(np.mean([(pred[d == k] == k).mean() for k in (0, 1)]))


def pixel_stats(X):
    X = denormalize(X)
    gx, gy = (X[..., :, 1:] - X[..., :, :-1]).abs(), (X[..., 1:, :] - X[..., :-1, :]).abs()
    centre = X[..., 8:24, 8:24].flatten(2)
    border = torch.cat([X[..., :4, :].flatten(2), X[..., -4:, :].flatten(2),
                        X[..., 4:-4, :4].flatten(2), X[..., 4:-4, -4:].flatten(2)], 2)
    return {"colour": torch.cat([X.mean((2, 3)), X.std((2, 3))], 1),
            "sharpness": torch.stack([gx.mean((1, 2, 3)), gy.mean((1, 2, 3))], 1),
            "framing": torch.cat([centre.mean(2) - border.mean(2), centre.std(2) - border.std(2),
                                  (gx[..., 8:24, 8:23].mean((1, 2, 3)) - gx.mean((1, 2, 3)))[:, None]], 1)}


def pixel_probe(data):
    # same probe as domain_probe, but on hand-made image statistics instead of CNN features:
    # how far simple low-level cues alone get at telling the datasets apart
    def xy(split, keys):
        s = [pixel_stats(data[dom][split][0]) for dom in DOMAINS]
        X = torch.cat([torch.cat([si[k] for k in keys], 1) for si in s]).numpy()
        return X, np.repeat([0, 1], [len(data[dom][split][0]) for dom in DOMAINS])

    out = {}
    for keys in (["colour"], ["sharpness"], ["framing"], ["colour", "sharpness", "framing"]):
        probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        probe.fit(*xy("val", keys))
        X, d = xy("test", keys)
        pred = probe.predict(X)
        out["+".join(keys)] = float(np.mean([(pred[d == k] == k).mean() for k in (0, 1)]))
    for dom in DOMAINS:
        s = pixel_stats(data[dom]["test"][0])
        out[f"mean_rgb_{dom}"] = s["colour"][:, :3].mean(0).tolist()
        out[f"contrast_{dom}"] = float(s["colour"][:, 3:].mean())
        out[f"edge_strength_{dom}"] = float(s["sharpness"].mean())
    return out


def task1_baselines(data):
    s = json.loads((common.RESULTS_DIR / "task1" / "summary.json").read_text())
    models = {"mlp_t1": build_mlp(s["mlp"]["config"]["hidden"], s["mlp"]["config"]["dropout"]),
              "cnn_t1": build_cnn(s["cnn"]["config"]["width"])}
    keep = [CLASSES.index(c) for c in SHARED]
    out = {}
    for name, model in models.items():
        model.load_state_dict(torch.load(common.RESULTS_DIR / "task1" / f"final_{name[:3]}.pt", map_location=DEVICE))
        model.to(DEVICE)
        # a 10-class model scored on the 9 shared classes: the frog logit is dropped before the argmax
        out[name] = {f"test_acc_{dom}": float((predict(model, data[dom]["test"][0])[:, keep].argmax(1)
                                               == data[dom]["test"][1]).float().mean()) for dom in DOMAINS}
    return out


def summarize(setting, name, lam_max, h, model, data):
    s = {"lambda_max": lam_max, "sec_per_epoch": float(np.mean(h["epoch_time"])), "domain_probe_acc": domain_probe(model, data),
         "final_val_domain_head_acc": h["val_domain_acc"][-1]}
    for dom in DOMAINS:
        y = data[dom]["test"][1]
        pred = predict_both(model, data[dom]["test"][0])[0].argmax(1)
        s[f"final_val_acc_{dom}"] = h[f"val_acc_{dom}"][-1]
        s[f"test_acc_{dom}"] = float((pred == y).float().mean())
        s[f"per_class_acc_{dom}"] = [float((pred[y == k] == k).float().mean()) for k in range(len(SHARED))]
    print(f"[{setting}/{name}] test cifar {s['test_acc_cifar']:.4f}  stl {s['test_acc_stl']:.4f}  "
          f"domain probe {s['domain_probe_acc']:.3f}")
    return s


def plot_architecture():
    fig, ax = plt.subplots(figsize=(13, 4.5))
    boxes = {
        "in": (0.07, 0.5, "input batch\n64 CIFAR + 64 STL\n32×32×3"),
        "f": (0.30, 0.5, "feature extractor G_f\n(Task 1 CNN trunk)\n3 conv blocks → FC 256"),
        "y": (0.58, 0.78, "class head G_y\nLinear 256 → 9"),
        "grl": (0.50, 0.22, "GRL\nforward: identity\nbackward: × (−λ)"),
        "d": (0.72, 0.22, "domain head G_d\nMLP 256 → 256 → 1"),
        "oy": (0.88, 0.78, "class cross-entropy\nCIFAR + STL labels,\nor CIFAR only (UDA)"),
        "od": (0.92, 0.22, "domain\nCIFAR / STL\nbinary CE"),
    }
    colours = {"in": "#eeeeee", "f": "#cfe2f3", "y": "#d9ead3", "grl": "#f4cccc", "d": "#fce5cd", "oy": "#ffffff",
               "od": "#ffffff"}
    texts = {k: ax.text(x, y, text, ha="center", va="center", fontsize=9,
                        bbox={"boxstyle": "round,pad=0.5", "fc": colours[k], "ec": "k"})
             for k, (x, y, text) in boxes.items()}
    for a, b in [("in", "f"), ("f", "y"), ("f", "grl"), ("grl", "d"), ("y", "oy"), ("d", "od")]:
        # anchoring on the text artists makes the arrows start and end at the box edges
        ax.annotate("", xy=(0.5, 0.5), xycoords=texts[b], xytext=(0.5, 0.5), textcoords=texts[a],
                    arrowprops={"arrowstyle": "-|>", "patchA": texts[a].get_bbox_patch(),
                                "patchB": texts[b].get_bbox_patch(), "lw": 1.5})
    ax.text(0.5, -0.02, "λ > 0: DANN, G_f hides the domain  ·  λ = 0: plain CNN, the domain head only probes G_f  ·  "
            "λ < 0: CNN + domain loss, G_f learns the domain", ha="center", fontsize=9, style="italic")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1)
    ax.axis("off")
    ax.set_title("DANN: a CNN feature extractor shared by an MLP class head and an adversarial MLP domain head")
    save_fig(fig, fig_name(None, "architecture.png"))


def plot_samples(data):
    fig, axes = plt.subplots(len(DEMO_CLASSES), 2 * N_DEMO, figsize=(1.4 * 2 * N_DEMO, 1.5 * len(DEMO_CLASSES)))
    for row, c in enumerate(DEMO_CLASSES):
        for k, dom in enumerate(DOMAINS):
            X, y = data[dom]["test"]
            images = denormalize(X[y == SHARED.index(c)][:N_DEMO]).permute(0, 2, 3, 1)
            for j, img in enumerate(images):
                ax = axes[row, k * N_DEMO + j]
                ax.imshow(img)
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0 and j == 0:
                    ax.set_title(DOMAINS[dom], loc="left", fontsize=10)
        axes[row, 0].set_ylabel(c)
    fig.suptitle("Same classes, two domains (STL downsampled 96 → 32)")
    save_fig(fig, fig_name(None, "samples.png"))


def plot_curves(setting, histories):
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5), gridspec_kw={"wspace": 0.35})
    for i, (name, h) in enumerate(histories.items()):
        epochs = np.arange(1, len(h["epoch_time"]) + 1)
        for dom, ls in [("cifar", "-"), ("stl", "--")]:
            axes[0].plot(epochs, h[f"val_acc_{dom}"], ls, color=f"C{i}", label=f"{LABELS[name]}, {DOMAINS[dom]}")
        axes[1].plot(epochs, h["val_domain_acc"], color=f"C{i}", label=LABELS[name])
        axes[2].plot(epochs, h["train_cls_loss"], color=f"C{i}", label=LABELS[name])
    axes[1].axhline(0.5, color="k", ls=":", lw=1, label="chance")
    lam = [lambda_at(p, LAMBDA_MAX) for p in np.linspace(0, 1, 100)]
    ax_lam = axes[1].twinx()
    ax_lam.plot(np.linspace(0, EPOCHS, 100), lam, color="gray", lw=1)
    ax_lam.set_ylabel("|λ| ramp (gray)")
    axes[0].set(xlabel="epoch", ylabel="accuracy", title="Validation accuracy per domain")
    axes[1].set(xlabel="epoch", ylabel="balanced accuracy", title="Domain head on validation (0.5 = can't tell)")
    axes[2].set(xlabel="epoch", ylabel="cross-entropy", title="Train class loss")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(SETTING_LABELS[setting])
    save_fig(fig, fig_name(setting, "curves.png"))


def plot_test_acc(setting, summaries):
    names = list(summaries)
    x, bar_w = np.arange(len(names)), 0.38
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for k, dom in enumerate(DOMAINS):
        acc = [100 * summaries[n][f"test_acc_{dom}"] for n in names]
        bars = ax.bar(x + (k - 0.5) * bar_w, acc, bar_w, label=DOMAINS[dom], color=f"C{k}")
        ax.bar_label(bars, [f"{a:.1f}" for a in acc], padding=2, fontsize=8)
    ax.set_xticks(x, [LABELS[n] for n in names], fontsize=9)
    ax.set(ylabel="test accuracy [%] (9 shared classes)", title=f"Test accuracy on each domain, {SETTING_LABELS[setting]}")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    save_fig(fig, fig_name(setting, "test_acc.png"))


def plot_tsne(setting, models, data):
    g = torch.Generator().manual_seed(SEED)
    idx = {dom: torch.randperm(len(data[dom]["test"][1]), generator=g)[:TSNE_PER_DOMAIN] for dom in DOMAINS}
    X = torch.cat([data[dom]["test"][0][idx[dom]] for dom in DOMAINS])
    y = torch.cat([data[dom]["test"][1][idx[dom]] for dom in DOMAINS]).numpy()
    d = np.repeat([0, 1], TSNE_PER_DOMAIN)
    fig, axes = plt.subplots(len(models), 2, figsize=(13, 5.5 * len(models)))
    for row, (name, model) in enumerate(models.items()):
        emb = TSNE(init="pca", random_state=SEED).fit_transform(features(model, X).numpy())
        for k, dom in enumerate(DOMAINS):
            axes[row, 0].scatter(*emb[d == k].T, s=4, alpha=0.6, color=f"C{k}", label=DOMAINS[dom])
        for c in range(len(SHARED)):
            axes[row, 1].scatter(*emb[y == c].T, s=4, alpha=0.6, color=plt.cm.tab10(c), label=SHARED[c])
        axes[row, 0].set_title(f"{LABELS[name]}: coloured by domain")
        axes[row, 1].set_title(f"{LABELS[name]}: coloured by class")
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.legend(fontsize=8, markerscale=3)
    fig.suptitle(f"t-SNE of the 256-d features, {TSNE_PER_DOMAIN} test images per domain, {SETTING_LABELS[setting]}")
    save_fig(fig, fig_name(setting, "tsne.png"))


def plot_overview(baselines, summaries):
    panels = [("test_acc_cifar", "CIFAR-10 test accuracy [%]"), ("test_acc_stl", "STL-10 test accuracy [%]"),
              ("domain_probe_acc", "domain probe accuracy [%] (50 = can't tell)")]
    x, bar_w = np.arange(len(RUNS)), 0.38
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    for ax, (key, title) in zip(axes, panels):
        for k, setting in enumerate(SETTINGS):
            v = [100 * summaries[setting][n][key] for n in RUNS]
            bars = ax.bar(x + (k - 0.5) * bar_w, v, bar_w, label=SETTING_LABELS[setting], color=f"C{k + 2}")
            ax.bar_label(bars, [f"{a:.1f}" for a in v], padding=2, fontsize=8)
        if key == "domain_probe_acc":
            ax.axhline(50, color="k", ls=":", lw=1)
        else:
            for name, ls in [("cnn_t1", "--"), ("mlp_t1", ":")]:
                ax.axhline(100 * baselines[name][key], color="k", ls=ls, lw=1, label=LABELS[name])
        ax.set_xticks(x, [LABELS[n] for n in RUNS])
        ax.set_ylim(0 if key != "domain_probe_acc" else 40, 100)
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("All Task 4 runs: 3 ways of using the domain label × 2 settings")
    save_fig(fig, fig_name(None, "overview.png"))


def main():
    data = load_data()
    plot_architecture()
    plot_samples(data)
    baselines = task1_baselines(data)
    meta = {"seed": SEED, "device": DEVICE.type, "classes": SHARED, "width": CNN_BASE_WIDTH, "epochs": EPOCHS,
            "optimizer": OPTIMIZER, "lr": LR, "domain_batch": DOMAIN_BATCH, "domain_hidden": DOMAIN_HIDDEN,
            "lambda_gamma": LAMBDA_GAMMA,
            **{f"n_{split}_{dom}": len(data[dom][split][1]) for dom in DOMAINS for split in ("train", "val", "test")}}
    run_dir().mkdir(parents=True, exist_ok=True)
    (run_dir() / "baselines.json").write_text(json.dumps(baselines, indent=2))
    (run_dir() / "pixel_probe.json").write_text(json.dumps(pixel_probe(data), indent=2))
    all_summaries = {}
    for setting, stl_labels in SETTINGS.items():
        histories, models, summaries = {}, {}, {}
        for name, lam_max in RUNS.items():
            histories[name], models[name] = train_run(setting, name, lam_max, data)
            summaries[name] = summarize(setting, name, lam_max, histories[name], models[name], data)
        (run_dir(setting) / "summary.json").write_text(
            json.dumps({"meta": {**meta, "stl_labels": stl_labels}, **summaries}, indent=2))
        all_summaries[setting] = summaries
        plot_curves(setting, histories)
        plot_test_acc(setting, {**baselines, **summaries})
        plot_tsne(setting, models, data)
    plot_overview(baselines, all_summaries)


if __name__ == "__main__":
    main()
