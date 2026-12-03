"""Tahap 5: latih/uji model fuzzy pada dataset ESC-50 terpilih.

Pemilihan parameter (jangkar fungsi keanggotaan + ambang) memakai validasi silang
per-fold (fold 1-4) hanya pada data train; fold 5 dipakai SEKALI untuk pengujian akhir.
Pemakaian:  python train.py --dataset ../dataset_impulsif
"""
import argparse, csv, itertools, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile
from impulsif.features import clip_features
from impulsif.fuzzy import FuzzyImpulse

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="../dataset_impulsif"); a = ap.parse_args()
os.makedirs("outputs", exist_ok=True); os.makedirs("model", exist_ok=True)

# ---- 1) ekstraksi fitur seluruh klip ----
rows = list(csv.DictReader(open(f"{a.dataset}/metadata.csv")))
recs = []
for r in rows:
    sr, x = wavfile.read(f"{a.dataset}/{r['filename']}")
    f = clip_features(x.astype(np.float32) / 32768, sr)
    recs.append(dict(filename=r["filename"], label=r["label"], kelas_asal=r["kelas_asal"], fold=int(r["fold"]),
                     split=r["split"], y=int(r["label"] == "impulsif"), **{k: f[k] for k in ("spike_db", "kurt", "lkurt", "peak_db")}))
df = pd.DataFrame(recs)

# ---- 2) pencarian parameter dengan CV per-fold pada data train ----
def anchors(v_neg, v_pos, qn, qp):
    lo, hi = np.percentile(v_neg, qn), np.percentile(v_pos, qp)
    if hi <= lo: hi = lo + 1e-3
    return (float(lo), float((lo + hi) / 2), float(hi))

def make(tr, qs, thr):
    sp = anchors(tr.spike_db[tr.y == 0], tr.spike_db[tr.y == 1], qs[0], qs[1])
    lk = anchors(tr.lkurt[tr.y == 0], tr.lkurt[tr.y == 1], qs[2], qs[3])
    return FuzzyImpulse(sp, lk, thr)

def acc(m, d):
    return float(np.mean((m.score_batch(d.spike_db.values, d["kurt"].values) >= m.threshold) == d.y.values))

train = df[df.split == "train"]
grid_q = list(itertools.product([50, 65, 80], [25, 40, 50], [50, 65, 80], [25, 40, 50]))  # jangkar tidak boleh terlalu sempit agar tetap "fuzzy"
grid_t = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7]
best = (-1, None)
for qs in grid_q:
    for thr in grid_t:
        s = np.mean([acc(make(train[train.fold != k], qs, thr), train[train.fold == k]) for k in sorted(train.fold.unique())])
        if s > best[0] + 1e-9: best = (s, (qs, thr))
cv_acc, (qs, thr) = best
model = make(train, qs, thr)
print(f"CV akurasi (fold 1-4): {cv_acc:.3f}  persentil={qs}  ambang={thr}")
print("jangkar spike (dB):", [round(v, 2) for v in model.spike_anchors], " jangkar log10(1+kurt):", [round(v, 2) for v in model.lkurt_anchors])

# ---- 3) pengujian akhir ----
df["score"] = model.score_batch(df.spike_db.values, df["kurt"].values)
df["pred"] = (df.score >= model.threshold).astype(int)
def metrics(d):
    tp = int(((d.pred == 1) & (d.y == 1)).sum()); tn = int(((d.pred == 0) & (d.y == 0)).sum())
    fp = int(((d.pred == 1) & (d.y == 0)).sum()); fn = int(((d.pred == 0) & (d.y == 1)).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return dict(n=len(d), accuracy=(tp + tn) / len(d), precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9),
                tn=tn, fp=fp, fn=fn, tp=tp)
test = df[df.split == "test"]
m_tr, m_te = metrics(train.assign(pred=df.loc[train.index, "pred"])), metrics(test)
per_class = test.assign(ok=(test.pred == test.y)).groupby("kelas_asal").ok.mean().round(3).to_dict()

# ablasi: satu fitur saja (ambang terbaik di train) vs gabungan fuzzy
abl = {}
for name, col in (("hanya RMS-spike", "spike_db"), ("hanya kurtosis", "kurt")):
    ts = np.unique(np.quantile(train[col], np.linspace(0.02, 0.98, 97)))
    t = max(ts, key=lambda t: np.mean((train[col] > t) == train.y))
    abl[name] = dict(threshold=float(t), test_accuracy=float(np.mean((test[col] > t) == test.y)))
abl["RMS + kurtosis + fuzzy"] = dict(threshold=model.threshold, test_accuracy=m_te["accuracy"])

info = dict(cv_accuracy=cv_acc, percentiles=list(qs), train=m_tr, test=m_te, per_class_test=per_class, ablation=abl)
model.to_json("model/model.json", extra=dict(info=info))
json.dump(info, open("outputs/metrics.json", "w"), indent=2)
df.drop(columns=["y"]).to_csv("outputs/features.csv", index=False)
test.assign(pred_label=np.where(test.pred == 1, "impulsif", "non_impulsif"))[["filename", "label", "kelas_asal", "spike_db", "kurt", "score", "pred_label"]].round(3).to_csv("outputs/prediksi_test.csv", index=False)

cm = np.array([[m_te["tn"], m_te["fp"]], [m_te["fn"], m_te["tp"]]])
fig, ax = plt.subplots(figsize=(4, 3.6)); ax.imshow(cm, cmap="Blues")
for i, j in itertools.product(range(2), range(2)): ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16, color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks([0, 1], ["non_impulsif", "impulsif"]); ax.set_yticks([0, 1], ["non_impulsif", "impulsif"])
ax.set_xlabel("Prediksi"); ax.set_ylabel("Sebenarnya"); ax.set_title(f"Confusion matrix (uji, n={len(test)})")
fig.tight_layout(); fig.savefig("outputs/confusion_matrix.png", dpi=150)
print("TRAIN", {k: round(v, 3) for k, v in m_tr.items() if isinstance(v, float)})
print("TEST ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m_te.items()})
print("per kelas (uji):", per_class); print("ablasi:", {k: round(v["test_accuracy"], 3) for k, v in abl.items()})
