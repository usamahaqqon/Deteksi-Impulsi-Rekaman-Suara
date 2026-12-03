"""Tahap 1-2: unggah audio dan validasi format & sampling rate."""
from __future__ import annotations
import io
from dataclasses import dataclass, field
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd
from . import TARGET_SR, ACTIVE_RMS

MIN_DUR, MAX_DUR, MIN_SR = 0.5, 120.0, 8000

class AudioError(ValueError):
    """Audio tidak lolos validasi (pesan siap ditampilkan ke pengguna)."""

@dataclass
class LoadedAudio:
    x: np.ndarray                 # mono, float [-1, 1], TARGET_SR
    sr: int
    orig_sr: int
    orig_channels: int
    duration: float
    warnings: list[str] = field(default_factory=list)

def load_wav(src, name: str = "audio.wav") -> LoadedAudio:
    """src: path, bytes, atau file-like. Melempar AudioError bila tidak valid."""
    if not name.lower().endswith(".wav"):
        raise AudioError("Format tidak didukung: gunakan file .wav (PCM).")
    try:
        if isinstance(src, (bytes, bytearray)):
            src = io.BytesIO(src)
        x, sr = sf.read(src, dtype="float32", always_2d=True)
    except Exception as e:  # file rusak / bukan WAV sungguhan
        raise AudioError("File tidak dapat dibaca: rusak atau bukan format WAV yang valid.") from e
    ch = x.shape[1]
    x = x.mean(axis=1)
    dur = len(x) / sr
    if sr < MIN_SR:
        raise AudioError(f"Sampling rate {sr} Hz terlalu rendah (minimal {MIN_SR} Hz).")
    if dur < MIN_DUR:
        raise AudioError(f"Durasi {dur:.2f} s terlalu pendek (minimal {MIN_DUR} s).")
    if dur > MAX_DUR:
        raise AudioError(f"Durasi {dur:.0f} s terlalu panjang (maksimal {MAX_DUR:.0f} s).")
    w: list[str] = []
    if np.mean(np.abs(x) >= 0.999) > 1e-3:
        w.append("Terdeteksi clipping (>0,1% sampel di batas amplitudo); fitur kurtosis bisa bias.")
    if np.sqrt(np.mean(x ** 2)) < ACTIVE_RMS:
        raise AudioError("Rekaman hampir hening (RMS di bawah -60 dBFS); tidak ada yang dapat dianalisis.")
    if sr != TARGET_SR:
        g = gcd(sr, TARGET_SR)
        x = resample_poly(x, TARGET_SR // g, sr // g).astype(np.float32)
        w.append(f"Di-resample dari {sr} Hz ke {TARGET_SR} Hz.")
    if ch > 1:
        w.append(f"{ch} kanal dirata-ratakan menjadi mono.")
    return LoadedAudio(x=x, sr=TARGET_SR, orig_sr=sr, orig_channels=ch, duration=len(x) / TARGET_SR, warnings=w)
