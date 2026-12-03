"""Tahap 3-4: preprocessing/segmentasi dan ekstraksi fitur (RMS, kurtosis)."""
from __future__ import annotations
import numpy as np
from scipy.stats import kurtosis
from . import TARGET_SR, SEGMENT_S, HOP_S, FRAME_S, ACTIVE_RMS

def frame_signal(x: np.ndarray, sr: int = TARGET_SR, frame_s: float = FRAME_S) -> np.ndarray:
    n = int(frame_s * sr)
    m = len(x) // n
    return x[: m * n].reshape(m, n)

def segment(x: np.ndarray, sr: int = TARGET_SR, seg_s: float = SEGMENT_S, hop_s: float = HOP_S):
    """Potong sinyal menjadi segmen berurutan [(mulai_detik, array), ...].
    Audio yang lebih pendek dari satu segmen dianalisis utuh."""
    L, H = int(seg_s * sr), int(hop_s * sr)
    if len(x) <= L:
        return [(0.0, x)]
    starts = list(range(0, len(x) - L + 1, H))
    if starts[-1] + L < len(x):          # ekor yang tersisa tetap dianalisis
        starts.append(len(x) - L)
    return [(s / sr, x[s:s + L]) for s in starts]

def frame_curves(x: np.ndarray, sr: int = TARGET_SR):
    """RMS (dBFS) dan kurtosis per frame 25 ms + sumbu waktu (tengah frame)."""
    fr = frame_signal(x, sr)
    rms = np.sqrt((fr ** 2).mean(axis=1))
    with np.errstate(all="ignore"):
        k = kurtosis(fr, axis=1)
    k = np.nan_to_num(k, nan=0.0)
    t = (np.arange(len(rms)) + 0.5) * FRAME_S
    return t, 20 * np.log10(np.maximum(rms, 1e-6)), k, rms

def clip_features(x: np.ndarray, sr: int = TARGET_SR) -> dict:
    """Fitur tingkat segmen untuk fuzzy logic.
    spike_db : lonjakan RMS = RMS frame terbesar dibanding median RMS frame aktif (dB)
    kurt     : kurtosis (Fisher) amplitudo pada frame aktif; derau stabil ~ 0, impuls >> 0
    """
    fr = frame_signal(x, sr)
    rms = np.sqrt((fr ** 2).mean(axis=1))
    act = rms > ACTIVE_RMS
    if act.sum() < 2:
        return dict(spike_db=0.0, kurt=0.0, lkurt=0.0, peak_db=-120.0, active_frac=float(act.mean()) if len(act) else 0.0, silent=True)
    a = rms[act]
    spike = 20 * np.log10(a.max() / np.median(a))
    k = float(kurtosis(fr[act].ravel()))
    return dict(spike_db=float(spike), kurt=k, lkurt=float(np.log10(1 + max(k, 0.0))),
                peak_db=float(20 * np.log10(a.max())), active_frac=float(act.mean()), silent=False)
