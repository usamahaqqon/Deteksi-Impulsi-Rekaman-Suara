"""Tahap 5-6: fuzzy logic (Sugeno) dari RMS-spike dan kurtosis -> skor impulsif 0..1."""
from __future__ import annotations
import json
from dataclasses import dataclass, asdict
import numpy as np

SETS = ("rendah", "sedang", "tinggi")
OUT_LEVEL = {"tidak": 0.0, "mungkin": 0.5, "impulsif": 1.0}
# Basis aturan: (kurtosis, spike RMS) -> keluaran
RULES = [
    ("tinggi", "tinggi", "impulsif"),
    ("tinggi", "sedang", "mungkin"),
    ("sedang", "tinggi", "mungkin"),
    ("sedang", "sedang", "mungkin"),
    ("tinggi", "rendah", "tidak"),
    ("sedang", "rendah", "tidak"),
    ("rendah", "tinggi", "tidak"),
    ("rendah", "sedang", "tidak"),
    ("rendah", "rendah", "tidak"),
]

def memberships(v, anchors: tuple[float, float, float]) -> dict:
    """anchors = (lo, mid, hi). rendah: 1 s/d lo lalu turun ke 0 di mid;
    sedang: segitiga lo-mid-hi; tinggi: naik dari mid ke 1 di hi.
    Menerima skalar maupun array numpy."""
    lo, mid, hi = anchors
    v = np.asarray(v, dtype=float)
    def ramp(a, b):  # 0 di a, 1 di b
        return np.clip((v - a) / (b - a), 0, 1) if b > a else (v >= b).astype(float)
    return {"rendah": 1 - ramp(lo, mid),
            "sedang": np.minimum(ramp(lo, mid), 1 - ramp(mid, hi)),
            "tinggi": ramp(mid, hi)}

@dataclass
class FuzzyImpulse:
    spike_anchors: tuple[float, float, float] = (5.0, 10.0, 18.0)   # dB
    lkurt_anchors: tuple[float, float, float] = (0.4, 1.0, 1.6)     # log10(1+kurtosis)
    threshold: float = 0.5

    def infer(self, spike_db: float, kurt: float) -> dict:
        lk = float(np.log10(1 + max(kurt, 0.0)))
        mk = {k: float(v) for k, v in memberships(lk, self.lkurt_anchors).items()}
        ms = {k: float(v) for k, v in memberships(spike_db, self.spike_anchors).items()}
        num = den = 0.0
        fired = []
        for ck, cs, out in RULES:
            w = min(mk[ck], ms[cs])        # AND = min
            fired.append((ck, cs, out, w))
            num += w * OUT_LEVEL[out]
            den += w
        score = num / den if den > 1e-9 else 0.0
        return dict(score=float(score), mu_kurt=mk, mu_spike=ms, rules=fired)

    def score_batch(self, spike_db, kurt):
        """Versi vektor (array numpy) dari infer()['score']; dipakai saat pelatihan."""
        mk = memberships(np.log10(1 + np.maximum(np.asarray(kurt, float), 0)), self.lkurt_anchors)
        ms = memberships(spike_db, self.spike_anchors)
        num = den = 0.0
        for ck, cs, out in RULES:
            w = np.minimum(mk[ck], ms[cs]); num = num + w * OUT_LEVEL[out]; den = den + w
        return np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)

    def score(self, spike_db: float, kurt: float) -> float:
        return self.infer(spike_db, kurt)["score"]

    def status(self, score: float) -> str:
        if score >= self.threshold:
            return "IMPULSIF"
        if score >= self.threshold - 0.15:
            return "WASPADA"
        return "AMAN"

    def predict(self, spike_db: float, kurt: float) -> int:
        return int(self.score(spike_db, kurt) >= self.threshold)

    # --- penyimpanan model ---
    def to_json(self, path: str, extra: dict | None = None):
        d = asdict(self); d.update(extra or {})
        json.dump(d, open(path, "w"), indent=2)

    @classmethod
    def from_json(cls, path: str) -> "FuzzyImpulse":
        d = json.load(open(path))
        return cls(tuple(d["spike_anchors"]), tuple(d["lkurt_anchors"]), float(d["threshold"]))
