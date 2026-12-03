"""Tahap 7: ekspor laporan HTML mandiri (gambar tertanam)."""
from __future__ import annotations
import base64, datetime, html
from . import viz

def build_report(name: str, audio, res: dict) -> str:
    m = res["model"]; seg = res["segments"]; ev = res["events"]
    figs = [("Waveform", viz.fig_waveform(audio, res)), ("Spektrogram & spektrum", viz.fig_spectrogram(audio)), ("Fitur per frame", viz.fig_curves(audio, res))]
    imgs = "".join(f'<h3>{t}</h3><img style="max-width:100%" src="data:image/png;base64,{base64.b64encode(viz.to_png(f)).decode()}">' for t, f in figs)
    color = {"IMPULSIF": "#d1495b", "WASPADA": "#e9a23b", "AMAN": "#2a9d8f"}[res["status"]]
    evh = ev.round(3).to_html(index=False) if len(ev) else "<p>Tidak ada kandidat kejadian impulsif.</p>"
    w = "".join(f"<li>{html.escape(x)}</li>" for x in audio.warnings) or "<li>Tidak ada peringatan.</li>"
    return f"""<!doctype html><html lang="id"><meta charset="utf-8"><title>Laporan deteksi impulsif</title>
<style>body{{font:14px/1.5 system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;color:#1f2937}}
table{{border-collapse:collapse}}td,th{{border:1px solid #d1d5db;padding:4px 10px;text-align:right}}th{{background:#f3f4f6}}
.badge{{display:inline-block;padding:.3rem .8rem;border-radius:6px;color:#fff;font-weight:700;background:{color}}}</style>
<h1>Laporan Deteksi Kejadian Impulsif</h1>
<p>Berkas: <b>{html.escape(name)}</b> &middot; durasi {audio.duration:.2f} s &middot; dibuat {datetime.datetime.now():%Y-%m-%d %H:%M}</p>
<p><span class="badge">{res['status']}</span> &nbsp; skor fuzzy maksimum <b>{res['score']:.3f}</b> (ambang {m.threshold:.2f}); {res['n_flagged']} dari {len(seg)} segmen impulsif.</p>
<h2>Hasil per segmen</h2>{seg.to_html(index=False)}
<h2>Kandidat kejadian impulsif</h2>{evh}
<h2>Visualisasi</h2>{imgs}
<h2>Metode</h2><p>Fitur: lonjakan RMS (dB) dan kurtosis amplitudo pada frame 25 ms. Keputusan: fuzzy logic Sugeno dengan 9 aturan
(jangkar lonjakan RMS {tuple(round(v,2) for v in m.spike_anchors)} dB; jangkar log10(1+kurtosis) {tuple(round(v,2) for v in m.lkurt_anchors)}).</p>
<h3>Catatan audio</h3><ul>{w}</ul>
<p><i>Hasil berupa prototipe indikatif, bukan sertifikasi alat.</i></p></html>"""
