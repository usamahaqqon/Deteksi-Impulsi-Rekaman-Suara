"""Dashboard Streamlit: Deteksi Kejadian Impulsif pada Rekaman Mikrofon (Soal 25.34)."""
from __future__ import annotations
import datetime, hashlib, json, os
from pathlib import Path
import numpy as np, pandas as pd, streamlit as st
from impulsif import viz
from impulsif.audio_io import load_wav, AudioError
from impulsif.fuzzy import FuzzyImpulse, RULES
from impulsif.pipeline import analyze, with_threshold
from impulsif.report import build_report

ROOT = Path(__file__).parent
HIST = ROOT / "outputs" / "histori_pengujian.csv"
st.set_page_config(page_title="Deteksi Kejadian Impulsif", page_icon="🔊", layout="wide")

@st.cache_resource
def get_model() -> FuzzyImpulse:
    return FuzzyImpulse.from_json(str(ROOT / "model" / "model.json"))

@st.cache_data
def get_features() -> pd.DataFrame:
    return pd.read_csv(ROOT / "outputs" / "features.csv")

@st.cache_data
def get_info() -> dict:
    return json.load(open(ROOT / "outputs" / "metrics.json"))

def dataset_dir() -> Path | None:
    for c in (os.environ.get("IMPULSIF_DATASET", ""), ROOT / "dataset_impulsif", ROOT.parent / "dataset_impulsif"):
        if c and (Path(c) / "metadata.csv").exists():
            return Path(c)

# Histori: secara bawaan HANYA di sesi browser pengunjung (aman untuk situs publik, nama file tidak dibagi antar pengguna).
# Untuk pemakaian lokal satu pengguna yang ingin histori tersimpan ke file: set variabel lingkungan IMPULSIF_PERSIST_HISTORY=1.
PERSIST = os.environ.get("IMPULSIF_PERSIST_HISTORY") == "1"
HIST_COLS = ["waktu", "berkas", "durasi_s", "skor", "status", "segmen_impulsif", "ambang"]

def read_hist() -> pd.DataFrame:
    if PERSIST:
        return pd.read_csv(HIST) if HIST.exists() else pd.DataFrame(columns=HIST_COLS)
    return pd.DataFrame(st.session_state.get("hist", []), columns=HIST_COLS)

def log_history(name, audio, res, thr):
    key = hashlib.md5(audio.x.tobytes()).hexdigest() + f"{thr:.2f}"
    done = st.session_state.setdefault("logged", set())
    if key in done:
        return
    done.add(key)
    row = dict(waktu=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), berkas=name, durasi_s=round(audio.duration, 2),
               skor=round(res["score"], 3), status=res["status"], segmen_impulsif=f'{res["n_flagged"]}/{len(res["segments"])}', ambang=round(thr, 2))
    if not PERSIST:
        st.session_state.setdefault("hist", []).append(row)
        return
    try:
        HIST.parent.mkdir(exist_ok=True)
        pd.concat([read_hist(), pd.DataFrame([row])]).to_csv(HIST, index=False)
    except OSError:
        pass

def confusion(df, model):
    pred = model.score_batch(df.spike_db.values, df["kurt"].values) >= model.threshold
    y = (df.label == "impulsif").values
    tp, tn, fp, fn = int((pred & y).sum()), int((~pred & ~y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(akurasi=(tp + tn) / len(df), presisi=p, recall=r, f1=2 * p * r / max(p + r, 1e-9)), np.array([[tn, fp], [fn, tp]]), pred

base_model = get_model()
info = get_info()

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🔊 Deteksi Impulsif")
st.sidebar.caption("RMS + kurtosis + fuzzy logic · Soal 25.34")
thr = st.sidebar.slider("Ambang skor alarm", 0.05, 0.95, float(base_model.threshold), 0.05,
                        help="Skor fuzzy ≥ ambang → IMPULSIF. Nilai awal = hasil pelatihan.")
model = with_threshold(base_model, thr)
ds = dataset_dir()
sources = ["Contoh uji", "Unggah WAV"] + (["Dataset ESC-50"] if ds else [])
source = st.sidebar.radio("Sumber audio", sources)

name, payload = None, None
if source == "Unggah WAV":
    up = st.sidebar.file_uploader("File WAV", type=["wav"])
    if up:
        name, payload = up.name, up.getvalue()
elif source == "Contoh uji":
    ex = sorted((ROOT / "contoh_uji").glob("*.wav"))
    if ex:
        pick = st.sidebar.selectbox("Contoh", ex, format_func=lambda p: p.stem)
        name, payload = pick.name, pick
else:
    meta = pd.read_csv(ds / "metadata.csv")
    kelas = st.sidebar.selectbox("Kelas", sorted(meta.kelas_asal.unique()))
    sub = meta[meta.kelas_asal == kelas]
    fn = st.sidebar.selectbox("Berkas", sub.filename, format_func=lambda s: Path(s).name.split("_", 3)[-1])
    name, payload = Path(fn).name, ds / fn
st.sidebar.divider()
st.sidebar.caption("Hasil berupa prototipe indikatif, bukan sertifikasi alat.")

tab_a, tab_e, tab_h, tab_t = st.tabs(["Analisis audio", "Evaluasi model", "Histori pengujian", "Tentang"])

# ------------------------------------------------------------------ tab analisis
with tab_a:
    st.title("Deteksi Kejadian Impulsif pada Rekaman Mikrofon")
    if payload is None:
        st.info("Unggah file WAV di sidebar, atau pilih contoh uji / berkas dataset.")
    else:
        try:
            audio = load_wav(payload if isinstance(payload, (bytes, bytearray)) else str(payload), name)
        except AudioError as e:
            st.error(f"Validasi gagal: {e}")
            audio = None
        if audio is not None:
            res = analyze(audio, model)
            log_history(name, audio, res, thr)
            seg, ev = res["segments"], res["events"]
            if res["status"] == "IMPULSIF":
                lokasi = ", ".join(f"{t:.2f} s" for t in ev.mulai_s.head(6)) if len(ev) else "-"
                st.error(f"🚨 **ALARM: kejadian impulsif terdeteksi** — skor {res['score']:.2f} (ambang {thr:.2f}). Perkiraan lokasi: {lokasi}")
            elif res["status"] == "WASPADA":
                st.warning(f"⚠️ **Waspada** — skor {res['score']:.2f} mendekati ambang {thr:.2f}; belum memicu alarm.")
            else:
                st.success(f"✅ **Aman** — tidak ada kejadian impulsif (skor maksimum {res['score']:.2f}, ambang {thr:.2f}).")
            for w in audio.warnings:
                st.caption("ℹ️ " + w)
            top = seg.iloc[res["top"]]
            c = st.columns(5)
            c[0].metric("Skor fuzzy maks", f"{res['score']:.2f}")
            c[1].metric("Segmen impulsif", f"{res['n_flagged']} / {len(seg)}")
            c[2].metric("Lonjakan RMS", f"{top.spike_db:.1f} dB")
            c[3].metric("Kurtosis", f"{top["kurtosis"]:.1f}")
            c[4].metric("Durasi", f"{audio.duration:.1f} s")
            st.audio(payload if isinstance(payload, (bytes, bytearray)) else str(payload), format="audio/wav")
            st.pyplot(viz.fig_waveform(audio, res), clear_figure=True)
            st.pyplot(viz.fig_spectrogram(audio), clear_figure=True)
            st.pyplot(viz.fig_curves(audio, res), clear_figure=True)
            st.subheader("Hasil per segmen")
            st.caption("Audio dipotong menjadi segmen 5 s (tumpang tindih 50%) agar konsisten dengan data latih.")
            st.dataframe(seg.style.apply(lambda r: ["background-color:#fde2e4" if r.status == "IMPULSIF" else "" for _ in r], axis=1), hide_index=True, width='stretch')
            if len(ev):
                st.subheader("Kandidat kejadian impulsif")
                st.dataframe(ev.round(3), hide_index=True, width='stretch')
            with st.expander(f"Detail inferensi fuzzy (segmen {top.mulai_s:.1f}–{top.selesai_s:.1f} s dengan skor tertinggi)"):
                d = res["details"][res["top"]]
                if d["rules"]:
                    st.pyplot(viz.fig_membership(model, top.spike_db, top["kurtosis"]), clear_figure=True)
                    mu = pd.DataFrame({"kurtosis": d["mu_kurt"], "lonjakan RMS": d["mu_spike"]}).T.round(3)
                    st.markdown("**Derajat keanggotaan**"); st.dataframe(mu)
                    rl = pd.DataFrame([dict(JIKA_kurtosis=a, DAN_lonjakan_RMS=b, MAKA=c_, kekuatan=round(w, 3)) for a, b, c_, w in d["rules"]])
                    st.markdown("**Aturan** (AND = min; keluaran Sugeno: tidak=0, mungkin=0,5, impulsif=1)")
                    st.dataframe(rl[rl.kekuatan > 0], hide_index=True)
                else:
                    st.write("Segmen hampir hening; tidak ada inferensi.")
            st.subheader("Ekspor laporan")
            b1, b2 = st.columns(2)
            b1.download_button("⬇️ Laporan HTML", build_report(name, audio, res), file_name=f"laporan_{Path(name).stem}.html", mime="text/html")
            b2.download_button("⬇️ Hasil segmen (CSV)", seg.to_csv(index=False), file_name=f"segmen_{Path(name).stem}.csv", mime="text/csv")

# ------------------------------------------------------------------ tab evaluasi
with tab_e:
    st.header("Evaluasi model pada dataset")
    df = get_features()
    which = st.radio("Data", ["Uji (fold 5)", "Latih (fold 1–4)", "Semua"], horizontal=True)
    d = df[df.split == "test"] if which.startswith("Uji") else df[df.split == "train"] if which.startswith("Latih") else df
    m, cm, pred = confusion(d, model)
    c = st.columns(5)
    c[0].metric("Akurasi", f"{m['akurasi']:.1%}"); c[1].metric("Presisi", f"{m['presisi']:.1%}")
    c[2].metric("Recall", f"{m['recall']:.1%}"); c[3].metric("F1", f"{m['f1']:.1%}"); c[4].metric("Jumlah klip", len(d))
    l, r = st.columns([1, 1.4])
    l.pyplot(viz.fig_confusion(cm, f"Confusion matrix · {which} · ambang {thr:.2f}"), clear_figure=True)
    r.pyplot(viz.fig_scatter(d, model), clear_figure=True)
    pc = d.assign(benar=(pred == (d.label == "impulsif"))).groupby(["label", "kelas_asal"]).benar.mean().mul(100).round(1).reset_index()
    pc.columns = ["label", "kelas", "akurasi (%)"]
    st.subheader("Akurasi per kelas asal"); st.dataframe(pc, hide_index=True, width='stretch')
    st.subheader("Perbandingan dengan satu fitur saja (data uji)")
    ab = pd.DataFrame([dict(metode=k, ambang=round(v["threshold"], 2), akurasi_uji=f"{v['test_accuracy']:.1%}") for k, v in info["ablation"].items()])
    st.dataframe(ab, hide_index=True)
    st.caption(f"Parameter dipilih dengan validasi silang per-fold pada fold 1–4 (akurasi CV {info['cv_accuracy']:.1%}); fold 5 hanya dipakai untuk uji akhir. "
               "Data uji hanya 80 klip, sehingga selisih beberapa persen antar metode belum bermakna secara statistik.")
    st.download_button("⬇️ Prediksi data uji (CSV)", (ROOT / "outputs" / "prediksi_test.csv").read_bytes(), file_name="prediksi_test.csv", mime="text/csv")

# ------------------------------------------------------------------ tab histori
with tab_h:
    st.header("Histori pengujian")
    h = read_hist()
    if h.empty:
        st.info("Belum ada pengujian. Setiap audio yang dianalisis dicatat otomatis di sini.")
    else:
        st.dataframe(h.iloc[::-1], hide_index=True, width='stretch')
        a, b = st.columns(2)
        a.download_button("⬇️ Unduh histori (CSV)", h.to_csv(index=False), file_name="histori_pengujian.csv", mime="text/csv")
        if b.button("🗑️ Hapus histori"):
            if PERSIST:
                HIST.unlink(missing_ok=True)
            st.session_state["hist"] = []; st.session_state["logged"] = set(); st.rerun()

# ------------------------------------------------------------------ tab tentang
with tab_t:
    st.header("Tentang sistem")
    st.markdown(f"""
**Alur sistem**
1. Pilih/unggah audio (WAV) → 2. validasi format & sampling rate (≥ 8 kHz; di-resample ke 16 kHz mono; durasi 0,5–120 s; peringatan clipping)
→ 3. preprocessing/segmentasi (segmen 5 s, tumpang tindih 50%) → 4. ekstraksi fitur (RMS & kurtosis per frame 25 ms)
→ 5. latih/uji model (fuzzy, CV per-fold) → 6. prediksi (skor 0–1, alarm) → 7. visualisasi & ekspor laporan.

**Fitur**
- *Lonjakan RMS* = 20·log10(RMS frame terbesar / median RMS frame aktif), dalam dB.
- *Kurtosis* amplitudo pada frame aktif (Fisher; derau stabil ≈ 0, bunyi impulsif jauh lebih besar). Dipakai dalam skala log10(1+k).

**Fuzzy logic (Sugeno, 9 aturan).** Tiap fitur punya himpunan *rendah/sedang/tinggi*; jangkar dipelajari dari persentil data latih
(lonjakan: {', '.join(f'{v:.1f}' for v in base_model.spike_anchors)} dB; log-kurtosis: {', '.join(f'{v:.2f}' for v in base_model.lkurt_anchors)}).
Contoh aturan: JIKA kurtosis *tinggi* DAN lonjakan *tinggi* MAKA *impulsif*. Skor ≥ ambang → alarm.

**Dataset.** 400 klip ESC-50 (5 s): impulsif = door_wood_knock, glass_breaking, clapping, mouse_click, can_opening; non-impulsif = rain, vacuum_cleaner, engine, wind, sea_waves.
Pengelompokan ini keputusan peneliti berdasarkan sifat fisik bunyi, bukan label bawaan ESC-50.

**Batasan / catatan validitas**
- Prototipe indikatif, bukan sertifikasi alat.
- Dilatih hanya pada 10 kelas ESC-50; bunyi lain (mis. ucapan keras) belum diuji dan dapat salah diklasifikasi.
- Recall terendah pada *clapping* dan *mouse_click* (lonjakan RMS kecil dibanding derau latar).
- Kelas non-impulsif terdiri dari derau stabil; bunyi non-impulsif yang berfluktuasi tidak terwakili.
""")
