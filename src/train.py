"""
Build the dataset, train and compare models with subject-wise cross-validation, export the browser model.

Run:  python src/train.py
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

import eeg_sim as sim
from features import extract, feature_names, welch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED, N_SUBJECTS, SECONDS_PER_STATE = 7, 24, 90

rng = np.random.default_rng(SEED)
rows, X = [], []
example = {}
for s in range(N_SUBJECTS):
    subj = sim.make_subject(rng)
    for state in sim.STATES:
        sig = sim.generate(subj, state, SECONDS_PER_STATE, rng)
        if s == 0:
            example[state] = sig
        for k, ep in enumerate(sim.epochs(sig)):
            X.append(extract(ep))
            rows.append({"subject": f"S{s+1:02d}", "state": state, "epoch": k, "alpha_peak_hz": round(subj["alpha_peak"], 2)})

X = np.array(X)
meta = pd.DataFrame(rows)
names = feature_names()
df = pd.concat([meta, pd.DataFrame(X, columns=names).round(5)], axis=1)
df.to_csv(os.path.join(ROOT, "data", "eeg_features.csv"), index=False)
y = np.array(meta["state"].tolist())
groups = np.array(meta["subject"].tolist())
print(f"Dataset: {len(df)} epochs, {N_SUBJECTS} synthetic subjects, {len(names)} features")

# Subject-wise CV: the model is always tested on people it has never seen
cv = GroupKFold(n_splits=6)
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1),
}
results, preds = {}, {}
for name, m in models.items():
    p = cross_val_predict(m, X, y, cv=cv, groups=groups)
    preds[name] = p
    results[name] = {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro")}
    print(f"{name:20s} acc={results[name]['accuracy']:.3f}  macroF1={results[name]['macro_f1']:.3f}")

best = "Logistic Regression"
print(classification_report(y, preds[best], digits=3))

# ---------- charts ----------
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
C = {"focused": "#1f5c57", "relaxed": "#4a7fb5", "drowsy": "#b5814a"}

# 1. example raw EEG
fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
t = np.arange(4 * sim.FS) / sim.FS
for ax, st in zip(axes, sim.STATES):
    sig = example[st][:, 10 * sim.FS:14 * sim.FS]
    for c, ch in enumerate(sim.CHANNELS):
        ax.plot(t, sig[c] - c * 70, lw=0.7, color=C[st])
        ax.text(-0.08, -c * 70, ch, ha="right", va="center", fontsize=8, color="#555")
    ax.set_title(st.capitalize(), loc="left", fontsize=11, color=C[st], fontweight="bold")
    ax.set_yticks([]); ax.spines[["top", "right", "left"]].set_visible(False)
axes[-1].set_xlabel("Time (s)")
fig.suptitle("Synthetic 4-channel EEG, same subject, three mental states", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results", "raw_eeg.png"), dpi=130); plt.close(fig)

# 2. average spectrum at Oz and Fz
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, ch in zip(axes, ["Fz", "Oz"]):
    ci = sim.CHANNELS.index(ch)
    for st in sim.STATES:
        eps = sim.epochs(example[st])
        ps = np.mean([welch(e[ci])[1] for e in eps], axis=0)
        f = welch(eps[0][ci])[0]
        ax.semilogy(f, ps, color=C[st], lw=1.8, label=st)
    for b, (lo, hi) in sim.BANDS.items():
        ax.axvspan(lo, hi, color="#000", alpha=0.04 if list(sim.BANDS).index(b) % 2 else 0.0)
        ax.text((lo + hi) / 2, ax.get_ylim()[1] if False else 1e2, b, ha="center", fontsize=7, color="#777")
    ax.set_xlim(1, 45); ax.set_title(f"Power spectrum at {ch}", loc="left", fontsize=11)
    ax.set_xlabel("Frequency (Hz)"); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Power (µV²/Hz)"); axes[1].legend(frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results", "spectra.png"), dpi=130); plt.close(fig)

# 3. confusion matrix
cm = confusion_matrix(y, preds[best], labels=sim.STATES, normalize="true")
fig, ax = plt.subplots(figsize=(4.6, 4))
ax.imshow(cm, cmap="Greens", vmin=0, vmax=1)
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{cm[i, j]:.0%}", ha="center", va="center", color="white" if cm[i, j] > 0.5 else "#222")
ax.set_xticks(range(3), sim.STATES); ax.set_yticks(range(3), sim.STATES)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"{best}: unseen subjects", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results", "confusion_matrix.png"), dpi=130); plt.close(fig)

# 4. top features (logistic regression coefficients)
final = models[best].fit(X, y)
lr = final.named_steps["logisticregression"]
imp = pd.Series(np.abs(lr.coef_).mean(axis=0), index=names).sort_values().tail(10)
fig, ax = plt.subplots(figsize=(6, 4))
ax.barh(imp.index, imp.values, color="#1f5c57")
ax.set_title("Most influential features", loc="left", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results", "feature_importance.png"), dpi=130); plt.close(fig)

# ---------- export ----------
sc = final.named_steps["standardscaler"]
model = {
    "classes": list(lr.classes_),
    "feature_names": names,
    "mean": sc.mean_.round(6).tolist(),
    "scale": sc.scale_.round(6).tolist(),
    "coef": lr.coef_.round(6).tolist(),
    "intercept": lr.intercept_.round(6).tolist(),
    "cv": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in results.items()},
    "n_epochs": int(len(df)), "n_subjects": N_SUBJECTS,
    "sim": {"fs": sim.FS, "channels": sim.CHANNELS, "states": sim.STATES, "bands": sim.BANDS,
            "state_amp": sim.STATE_AMP, "topo": sim.TOPO, "blink_rate": sim.BLINK_RATE,
            "blink_topo": sim.BLINK_TOPO, "noise_amp": sim.NOISE_AMP, "n_osc": sim.N_OSC,
            "freq_jitter": sim.FREQ_JITTER},
}
with open(os.path.join(ROOT, "docs", "model.json"), "w") as f:
    json.dump(model, f)
with open(os.path.join(ROOT, "results", "metrics.json"), "w") as f:
    json.dump({"results": model["cv"], "confusion_matrix": cm.round(4).tolist(), "labels": sim.STATES,
               "report": classification_report(y, preds[best], output_dict=True)}, f, indent=2)
print("Saved docs/model.json and results/")
