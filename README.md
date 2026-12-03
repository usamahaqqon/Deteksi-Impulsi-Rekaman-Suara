# Soal 25.34 — Deteksi Kejadian Impulsif pada Rekaman Mikrofon

Metode minimal: **RMS + kurtosis + fuzzy logic** · Luaran: **dashboard Streamlit**

## Menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py          # dashboard (model sudah terlatih, contoh uji disertakan)
python train.py --dataset ../dataset_impulsif   # opsional: latih ulang dari dataset
```
Letakkan folder `dataset_impulsif/` (dari paket dataset) di samping folder proyek ini atau di dalamnya
agar sumber "Dataset ESC-50" muncul di dashboard. Tanpa dataset, dashboard tetap berjalan (contoh uji / unggah WAV).

## Struktur
| Berkas | Fungsi |
|---|---|
| `impulsif/audio_io.py` | tahap 1-2: unggah & validasi format/sampling rate |
| `impulsif/features.py` | tahap 3-4: segmentasi, RMS, kurtosis |
| `impulsif/fuzzy.py` | fuzzy Sugeno, 9 aturan, skor 0-1 |
| `impulsif/pipeline.py` | segmen -> fitur -> skor -> status & lokasi kejadian |
| `impulsif/viz.py`, `report.py` | visualisasi & laporan HTML |
| `train.py` | tahap 5: pencarian parameter (CV per fold) + uji akhir |
| `app.py` | dashboard: unggah WAV, waveform, spektrogram/spektrum, fitur, prediksi, confusion matrix, histori, alarm, ekspor |
| `model/model.json` | parameter fuzzy hasil latih |
| `outputs/` | metrics.json, features.csv, prediksi_test.csv, confusion_matrix.png |
| `contoh_uji/` | 5 contoh WAV (fold uji) |

## Hasil (data uji: fold 5 ESC-50, 80 klip)
Akurasi 87,5% · presisi 100% · recall 75% · F1 85,7% (CV fold 1-4: 87,2%).
Pembanding satu fitur: hanya kurtosis 90,0%, hanya lonjakan RMS 87,5% — pada 80 klip selisih ini belum bermakna.
Recall rendah terutama pada `clapping` dan `mouse_click`.

## Catatan validitas
- Prototipe indikatif, bukan sertifikasi alat.
- Pengelompokan impulsif/non-impulsif adalah keputusan peneliti (sifat fisik bunyi), bukan label bawaan ESC-50.
- Hanya 10 kelas ESC-50; bunyi lain (mis. ucapan keras) belum diuji.
- ESC-50: CC BY-NC 3.0 (Piczak, 2015).

## Deploy ke Streamlit Community Cloud (gratis)
1. Buat repositori GitHub baru (mis. `deteksi-impulsif`) dan unggah **seluruh isi folder ini** (termasuk `.streamlit/`, `model/`, `outputs/`, `contoh_uji/`, `impulsif/`).
   Folder `dataset_impulsif/` tidak perlu diunggah; dashboard tetap berjalan dengan "Contoh uji" dan "Unggah WAV".
2. Buka https://share.streamlit.io, login dengan GitHub, klik **Create app** -> **Deploy a public app from GitHub**.
3. Isi: Repository = repo tadi, Branch = `main`, Main file path = `app.py`.
4. Buka **Advanced settings**, pilih Python 3.12 (atau 3.11), lalu **Deploy**. Build pertama memakan beberapa menit.
5. Alamat publik berbentuk `https://<nama-app>.streamlit.app`.

Catatan:
- Histori pengujian disimpan per sesi browser (tidak dibagi antar pengunjung). Untuk pemakaian lokal dengan histori tersimpan ke file, set `IMPULSIF_PERSIST_HISTORY=1`.
- Aplikasi gratis akan "tidur" bila lama tidak dikunjungi; buka ulang untuk membangunkannya.
