"""Supplementary analysis for Report_Integrative_Activity.pdf.

Everything here is derived from the team's notebooks and the artifacts they saved:
  * emilio/cnn_custom.h5, emilio/cnn_baseline_lenet.h5, emilio/cnn_custom_test_probs.npy
  * juandi/model.pt
  * main/fashion_mnist_captions_noclass.json, main/fashion_mnist_captions.json

It computes what the notebooks did not print as numbers: per-model Precision/Recall/F1,
confusion matrices, Grad-CAM maps, the RNN test-set metrics, Juan Diego's training times
(by re-running his exact training code), and a late CNN+RNN fusion.

Run from the repository root:  python report/supplementary_analysis.py
"""
import json
import os
import time
from collections import Counter

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.datasets import fetch_openml
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "report", "figures")
os.makedirs(FIG, exist_ok=True)
OUT = {}

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
UPPER = [0, 2, 4, 6]


def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    pc, rc, fc, _ = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    return dict(accuracy=float((y_true == y_pred).mean()), precision=float(p), recall=float(r),
                f1=float(f), per_class_f1=fc.tolist(), per_class_recall=rc.tolist(),
                per_class_precision=pc.tolist(),
                cm=confusion_matrix(y_true, y_pred, normalize="true").tolist())


def plot_cm(cm, title, ax):
    cm = np.asarray(cm)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if cm[i, j] > 0.5 else "black")
    for i in UPPER:
        for j in UPPER:
            if i != j:
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="red", lw=1.2))
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(CLASS_NAMES, fontsize=7)
    ax.set_xlabel("Predicted", fontsize=8); ax.set_ylabel("True", fontsize=8)
    ax.set_title(title, fontsize=9)


# ---------------------------------------------------------------- data
print("Loading Fashion-MNIST (OpenML cache)...")
fm = fetch_openml(name="Fashion-MNIST", as_frame=False)
X_all = fm.data.astype("float32")
y_all = fm.target.astype(int)
X_test_raw, y_test = X_all[60000:], y_all[60000:]

# ---------------------------------------------------------------- Emilio (Keras)
print("Emilio's CNNs...")
import tensorflow as tf
from tensorflow import keras

x_test_k = (X_test_raw / 255.0).reshape(-1, 28, 28, 1)
emilio = {}
for key, fname in [("emilio_custom", "cnn_custom.h5"), ("emilio_lenet", "cnn_baseline_lenet.h5")]:
    m = keras.models.load_model(os.path.join(ROOT, "emilio", fname), compile=False)
    probs = m.predict(x_test_k, verbose=0, batch_size=512)
    emilio[key] = (m, probs)
    OUT[key] = metrics(y_test, probs.argmax(1))
    OUT[key]["params"] = int(m.count_params())
saved = np.load(os.path.join(ROOT, "emilio", "cnn_custom_test_probs.npy"))
OUT["emilio_saved_probs_match"] = float((saved.argmax(1) == emilio["emilio_custom"][1].argmax(1)).mean())
probs_emilio = saved


def gradcam_keras(model, img, layer="relu2"):
    inp = keras.Input(shape=(28, 28, 1))
    x = inp
    feat = None
    for lyr in model.layers:
        x = lyr(x)
        if lyr.name == layer:
            feat = x
    gm = keras.Model(inp, [feat, x])
    with tf.GradientTape() as tape:
        f, out = gm(img[None], training=False)
        c = int(tf.argmax(out[0]))
        score = out[0, c]
    g = tape.gradient(score, f)[0].numpy()
    f = f[0].numpy()
    w = g.mean(axis=(0, 1))
    cam = np.maximum((f * w).sum(-1), 0)
    return cam / (cam.max() + 1e-8), c


# ---------------------------------------------------------------- Juan Diego (PyTorch)
print("Juan Diego's CNN...")
X_t = torch.FloatTensor(X_all).reshape(-1, 1, 28, 28)
y_t = torch.LongTensor(y_all)
jd_model = torch.load(os.path.join(ROOT, "juandi", "model.pt"), weights_only=False)
jd_model.eval()
with torch.no_grad():
    jd_logits = torch.cat([jd_model(X_t[60000 + i:60000 + i + 1000]) for i in range(0, 10000, 1000)])
probs_jd = torch.softmax(jd_logits, 1).numpy()
OUT["jd_custom"] = metrics(y_test, probs_jd.argmax(1))
OUT["jd_custom"]["params"] = sum(p.numel() for p in jd_model.parameters() if p.requires_grad)


def gradcam_torch(model, img, upto=13):
    model.eval()
    feat = model[:upto](img[None])
    feat.retain_grad()
    out = model[upto:](feat)
    c = int(out.argmax(1))
    out[0, c].backward()
    w = feat.grad[0].mean(dim=(1, 2))
    cam = torch.relu((feat[0] * w[:, None, None]).sum(0)).detach().numpy()
    return cam / (cam.max() + 1e-8), c


# Re-run Juan Diego's exact training code to measure training time and obtain LeNet-5 metrics
from functools import partial


def jd_train(model, n_epochs=9):
    train_loader = DataLoader(TensorDataset(X_t[:50000], y_t[:50000]), batch_size=128, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    t0 = time.time()
    for _ in range(n_epochs):
        model.train()
        for xb, yb in train_loader:
            loss = crit(model(xb), yb)
            loss.backward(); opt.step(); opt.zero_grad()
    return time.time() - t0


torch.manual_seed(42)
Conv = partial(nn.Conv2d, kernel_size=3, padding="same")
jd_rerun = nn.Sequential(
    nn.BatchNorm2d(1), Conv(1, 32), nn.ReLU(), nn.MaxPool2d(2),
    Conv(32, 64), nn.ReLU(), Conv(64, 64), nn.ReLU(), nn.MaxPool2d(2),
    Conv(64, 128), nn.ReLU(), Conv(128, 128), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.BatchNorm1d(1152), nn.Linear(1152, 64), nn.ReLU(), nn.Dropout(0.5),
    nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.5), nn.Linear(32, 10))
lenet5 = nn.Sequential(
    nn.BatchNorm2d(1), nn.Conv2d(1, 6, 5, padding=2), nn.Tanh(), nn.AvgPool2d(2),
    nn.Conv2d(6, 16, 5), nn.Tanh(), nn.AvgPool2d(2), nn.Flatten(),
    nn.Linear(400, 120), nn.Tanh(), nn.Linear(120, 84), nn.Tanh(), nn.Linear(84, 10))
print("  re-running custom CNN (9 epochs)...")
OUT["jd_custom"]["train_time_s"] = jd_train(jd_rerun)
print("  re-running LeNet-5 (9 epochs)...")
t_lenet = jd_train(lenet5)
lenet5.eval(); jd_rerun.eval()
with torch.no_grad():
    pl = lenet5(X_t[60000:]).argmax(1).numpy()
    pr = jd_rerun(X_t[60000:]).argmax(1).numpy()
OUT["jd_lenet5"] = metrics(y_test, pl)
OUT["jd_lenet5"]["params"] = sum(p.numel() for p in lenet5.parameters())
OUT["jd_lenet5"]["train_time_s"] = t_lenet
OUT["jd_custom_rerun_acc"] = float((pr == y_test).mean())

# ---------------------------------------------------------------- RNN (team)
print("Team RNN...")


def run_rnn(json_name, n_epochs=30):
    import pandas as pd
    df = pd.read_json(os.path.join(ROOT, "main", json_name))
    caps, labels = df["caption"].to_numpy(), df["label_id"].to_numpy()
    words = []
    for t in caps[:50000]:
        words.extend(t.lower().split())
    vocab = {w: i + 1 for i, (w, _) in enumerate(Counter(words).most_common(10000))}
    enc = lambda texts: pad_sequence([torch.tensor([vocab.get(w, 0) for w in t.lower().split()])[:10]
                                      for t in texts], batch_first=True, padding_value=0)
    Xtr, Xva, Xte = enc(caps[:50000]), enc(caps[50000:60000]), enc(caps[60000:])
    ytr = torch.LongTensor(labels[:50000])
    yva = torch.LongTensor(labels[50000:60000])

    class Model(nn.Module):
        def __init__(self, vocab_size, n_layers=2, embed_dim=10, hidden_dim=128, dropout=0.1):
            super().__init__()
            self.embed = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=0)
            self.gru = nn.GRU(embed_dim, hidden_dim, num_layers=n_layers, batch_first=True, dropout=dropout)
            self.output = nn.Linear(hidden_dim, vocab_size)

        def forward(self, X):
            _, h = self.gru(self.embed(X))
            return self.output(h[-1])

    torch.manual_seed(42)
    model = Model(len(vocab))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=128)
    hist = []
    t0 = time.time()
    for ep in range(n_epochs):
        model.train()
        for xb, yb in loader:
            loss = crit(model(xb), yb); loss.backward(); opt.step(); opt.zero_grad()
        model.eval()
        with torch.no_grad():
            va = (model(Xva).argmax(1) == yva).float().mean().item()
        hist.append(va)
    tt = time.time() - t0
    model.eval()
    with torch.no_grad():
        logits = model(Xte)
    probs10 = torch.softmax(logits[:, :10], 1).numpy()
    m = metrics(labels[60000:], logits.argmax(1).numpy())
    m.update(params=sum(p.numel() for p in model.parameters()), train_time_s=tt,
             vocab_size=len(vocab), val_acc_history=hist,
             out_of_class_pred_rate=float((logits.argmax(1) >= 10).float().mean()))
    return m, probs10, caps[60000:]


OUT["rnn_noclass"], probs_rnn, caps_test = run_rnn("fashion_mnist_captions_noclass.json")
OUT["rnn_classed"], _, _ = run_rnn("fashion_mnist_captions.json", n_epochs=5)

# ---------------------------------------------------------------- Late fusion
print("Fusion...")


def fuse(pc, pt, alpha):
    return alpha * np.log(pc + 1e-9) + (1 - alpha) * np.log(pt + 1e-9)


# alpha chosen on nothing but a fixed value (equal weight); also report a sweep
for key, pc in [("emilio", probs_emilio), ("jd", probs_jd)]:
    OUT[f"fusion_{key}"] = metrics(y_test, fuse(pc, probs_rnn, 0.5).argmax(1))
    OUT[f"fusion_{key}_sweep"] = {a: float((fuse(pc, probs_rnn, a).argmax(1) == y_test).mean())
                                  for a in [0.5, 0.6, 0.7, 0.8, 0.9]}

# shirts fixed by text: examples
pc = probs_emilio
pf = fuse(pc, probs_rnn, 0.5)
fixed = np.where((pc.argmax(1) != y_test) & (pf.argmax(1) == y_test) & np.isin(y_test, UPPER))[0]
broken = np.where((pc.argmax(1) == y_test) & (pf.argmax(1) != y_test))[0]
OUT["fusion_emilio_fixed"] = int(len(fixed))
OUT["fusion_emilio_broken"] = int(len(broken))
OUT["fusion_examples"] = [dict(idx=int(i), caption=str(caps_test[i]), true=CLASS_NAMES[y_test[i]],
                               cnn=CLASS_NAMES[pc[i].argmax()], fused=CLASS_NAMES[pf[i].argmax()])
                          for i in fixed[:6]]
fig, axes = plt.subplots(1, 6, figsize=(12, 2.9))
for ax, ex in zip(axes, OUT["fusion_examples"]):
    ax.imshow(X_test_raw[ex["idx"]].reshape(28, 28), cmap="gray"); ax.axis("off")
    cap = ex["caption"]
    if len(cap) > 24:
        sp = cap.rfind(" ", 0, 24); cap = cap[:sp] + "\n" + cap[sp + 1:]
    ax.set_title(f"True: {ex['true']}\nCNN: {ex['cnn']}\nFused: {ex['fused']}\n\"{cap}\"", fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fusion_examples.png"), dpi=200); plt.close()

# ---------------------------------------------------------------- Figures
print("Figures...")
fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
plot_cm(OUT["emilio_custom"]["cm"], "Emilio - Custom CNN", axes[0])
plot_cm(OUT["jd_custom"]["cm"], "Juan Diego - Custom CNN", axes[1])
plot_cm(OUT["rnn_noclass"]["cm"], "Team GRU (captions without class)", axes[2])
plt.tight_layout(); plt.savefig(os.path.join(FIG, "confusion_matrices.png"), dpi=200); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
plot_cm(OUT["emilio_custom"]["cm"], "Emilio CNN alone", axes[0])
plot_cm(OUT["fusion_emilio"]["cm"], "Emilio CNN + GRU (late fusion)", axes[1])
plt.tight_layout(); plt.savefig(os.path.join(FIG, "confusion_fusion.png"), dpi=200); plt.close()

# Grad-CAM grid: one correct per upper-body class + 4 shirt errors, both CNNs
pe = probs_emilio.argmax(1); pj = probs_jd.argmax(1)
idx = [int(np.where((y_test == c) & (pe == c) & (pj == c))[0][0]) for c in UPPER]
idx += [int(i) for i in np.where((y_test == 6) & (pe != 6))[0][:4]]
xj = torch.FloatTensor(X_test_raw).reshape(-1, 1, 28, 28)
fig, axes = plt.subplots(3, len(idx), figsize=(1.7 * len(idx), 5.6))
for col, i in enumerate(idx):
    img = X_test_raw[i].reshape(28, 28)
    ce, c1 = gradcam_keras(emilio["emilio_custom"][0], x_test_k[i])
    cj, c2 = gradcam_torch(jd_model, xj[i])
    axes[0, col].imshow(img, cmap="gray"); axes[0, col].set_title(f"True: {CLASS_NAMES[y_test[i]]}", fontsize=7)
    for r, (cam, c, who) in enumerate([(ce, c1, "E"), (cj, c2, "JD")], start=1):
        axes[r, col].imshow(img, cmap="gray")
        axes[r, col].imshow(cam, cmap="jet", alpha=0.45, extent=(-.5, 27.5, 27.5, -.5))
        axes[r, col].set_title(f"{who}: {CLASS_NAMES[c]}", fontsize=7,
                               color="black" if c == y_test[i] else "red")
    for r in range(3):
        axes[r, col].axis("off")
fig.text(0.002, 0.80, "Input", rotation=90, fontsize=8)
fig.text(0.002, 0.47, "Grad-CAM\nEmilio", rotation=90, fontsize=8)
fig.text(0.002, 0.13, "Grad-CAM\nJuan Diego", rotation=90, fontsize=8)
plt.tight_layout(rect=(0.02, 0, 1, 1)); plt.savefig(os.path.join(FIG, "gradcam.png"), dpi=200); plt.close()

# RNN val accuracy curve (re-run) for both caption variants
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(range(1, 31), OUT["rnn_noclass"]["val_acc_history"], label="captions without class name")
ax.plot(range(1, 6), OUT["rnn_classed"]["val_acc_history"], label="captions with class name")
ax.set(xlabel="Epoch", ylabel="Validation accuracy", ylim=(0, 1.02)); ax.grid(alpha=.3); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "rnn_val_acc.png"), dpi=200); plt.close()

with open(os.path.join(ROOT, "report", "results.json"), "w") as f:
    json.dump(OUT, f, indent=1)
print("Done.")
for k in ["emilio_custom", "emilio_lenet", "jd_custom", "jd_lenet5", "rnn_noclass", "rnn_classed",
          "fusion_emilio", "fusion_jd"]:
    v = OUT[k]
    print(f"{k:15s} acc {v['accuracy']:.4f} P {v['precision']:.4f} R {v['recall']:.4f} F1 {v['f1']:.4f}"
          f" params {v.get('params', '-')} time {v.get('train_time_s', '-')}")
