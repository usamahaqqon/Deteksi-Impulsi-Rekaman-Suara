"""Visualisasi (matplotlib) untuk dashboard dan laporan."""
from __future__ import annotations
import itertools, io
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import spectrogram, welch
from .fuzzy import memberships

RED, TEAL, GRAY, BLUE = "#d1495b", "#2a9d8f", "#6b7280", "#2563eb"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.grid": True, "grid.alpha": .25})

def _shade(ax, res):
    for _, r in res["segments"].iterrows():
        if r.status == "IMPULSIF":
            ax.axvspan(r.mulai_s, r.selesai_s, color=RED, alpha=.10, lw=0)
    for _, e in res["events"].iterrows():
        ax.axvspan(e.mulai_s, e.selesai_s, color=RED, alpha=.45, lw=0)

def fig_waveform(audio, res):
    x, sr = audio.x, audio.sr
    fig, ax = plt.subplots(figsize=(9, 2.4)); t = np.arange(len(x)) / sr
    ax.plot(t, x, lw=.6, color=BLUE); _shade(ax, res)
    ax.set_xlim(0, t[-1]); ax.set_ylim(-1.05, 1.05); ax.set_xlabel("Waktu (s)"); ax.set_ylabel("Amplitudo")
    ax.set_title("Waveform  (merah muda = segmen impulsif, merah = kandidat kejadian)", fontsize=9, loc="left")
    fig.tight_layout(); return fig

def fig_spectrogram(audio):
    x, sr = audio.x, audio.sr
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 2.8), gridspec_kw=dict(width_ratios=[2.2, 1]))
    f, t, S = spectrogram(x, sr, nperseg=512, noverlap=384)
    a1.pcolormesh(t, f / 1000, 10 * np.log10(S + 1e-12), shading="auto", cmap="magma", vmin=-110, vmax=-30)
    a1.set_xlabel("Waktu (s)"); a1.set_ylabel("Frekuensi (kHz)"); a1.set_title("Spektrogram (dB)", fontsize=9, loc="left"); a1.grid(False)
    f2, P = welch(x, sr, nperseg=1024)
    a2.plot(f2 / 1000, 10 * np.log10(P + 1e-12), color=BLUE, lw=1); a2.set_xlabel("Frekuensi (kHz)"); a2.set_ylabel("dB/Hz")
    a2.set_title("Spektrum rata-rata (Welch)", fontsize=9, loc="left")
    fig.tight_layout(); return fig

def fig_curves(audio, res):
    c = res["curves"]; m = res["model"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 3.4), sharex=True)
    a1.plot(c["t"], c["db"], color=BLUE, lw=1); a1.set_ylabel("RMS (dBFS)"); _shade(a1, res)
    a2.plot(c["t"], c["kurt"], color=TEAL, lw=1); a2.set_ylabel("Kurtosis frame"); a2.set_xlabel("Waktu (s)"); _shade(a2, res)
    a1.set_title("Fitur per frame 25 ms", fontsize=9, loc="left"); a1.set_xlim(0, c["t"][-1])
    fig.tight_layout(); return fig

def fig_membership(model, spike_db, kurt):
    fig, axs = plt.subplots(1, 2, figsize=(9, 2.4))
    lk = np.log10(1 + max(kurt, 0))
    for ax, anc, v, lab, xs in ((axs[0], model.lkurt_anchors, lk, "log10(1 + kurtosis)", np.linspace(0, max(model.lkurt_anchors[2] * 1.6, lk * 1.1, 1), 300)),
                                (axs[1], model.spike_anchors, spike_db, "Lonjakan RMS (dB)", np.linspace(0, max(model.spike_anchors[2] * 1.6, spike_db * 1.1, 10), 300))):
        mu = memberships(xs, anc)
        for k, col in zip(("rendah", "sedang", "tinggi"), (TEAL, "#e9a23b", RED)):
            ax.plot(xs, mu[k], label=k, color=col, lw=1.6)
        ax.axvline(v, color="k", ls="--", lw=1); ax.set_xlabel(lab); ax.set_ylabel("derajat keanggotaan"); ax.set_ylim(-.02, 1.05)
    axs[0].legend(frameon=False, ncol=3, fontsize=8, loc="upper left")
    fig.tight_layout(); return fig

def fig_confusion(cm, title="Confusion matrix"):
    fig, ax = plt.subplots(figsize=(3.8, 3.4)); ax.imshow(cm, cmap="Blues"); ax.grid(False)
    for i, j in itertools.product(range(2), range(2)):
        ax.text(j, i, int(cm[i][j]), ha="center", va="center", fontsize=16, color="white" if cm[i][j] > np.max(cm) / 2 else "black")
    ax.set_xticks([0, 1], ["non_impulsif", "impulsif"]); ax.set_yticks([0, 1], ["non_impulsif", "impulsif"])
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Sebenarnya"); ax.set_title(title, fontsize=9)
    fig.tight_layout(); return fig

def fig_scatter(df, model):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for lab, col in (("non_impulsif", TEAL), ("impulsif", RED)):
        d = df[df.label == lab]; ax.scatter(d.spike_db, d.lkurt, s=14, alpha=.65, color=col, label=lab, lw=0)
    gx, gy = np.meshgrid(np.linspace(0, max(df.spike_db.max(), 20) * 1.05, 200), np.linspace(0, df.lkurt.max() * 1.05, 200))
    sc = model.score_batch(gx.ravel(), (10 ** gy.ravel()) - 1).reshape(gx.shape)
    ax.contour(gx, gy, sc, levels=[model.threshold], colors="k", linewidths=1.2, linestyles="--")
    ax.set_xlabel("Lonjakan RMS (dB)"); ax.set_ylabel("log10(1 + kurtosis)"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Ruang fitur & batas keputusan fuzzy (garis putus)", fontsize=9, loc="left")
    fig.tight_layout(); return fig

def to_png(fig) -> bytes:
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=130); plt.close(fig); return b.getvalue()
