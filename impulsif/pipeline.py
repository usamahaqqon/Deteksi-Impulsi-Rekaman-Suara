"""Tahap 3-6 digabung: segmentasi -> fitur -> fuzzy -> keputusan + lokasi kejadian."""
from __future__ import annotations
import dataclasses
import numpy as np
import pandas as pd
from . import TARGET_SR, SEGMENT_S, ACTIVE_RMS
from .audio_io import LoadedAudio
from .features import segment, clip_features, frame_curves
from .fuzzy import FuzzyImpulse

def with_threshold(model: FuzzyImpulse, thr: float) -> FuzzyImpulse:
    return dataclasses.replace(model, threshold=float(thr))

def analyze(audio: LoadedAudio, model: FuzzyImpulse) -> dict:
    t, db, kf, rms = frame_curves(audio.x, audio.sr)
    rows, events, details = [], [], []
    for t0, s in segment(audio.x, audio.sr):
        t1 = t0 + len(s) / audio.sr
        f = clip_features(s, audio.sr)
        inf = model.infer(f["spike_db"], f["kurt"]) if not f["silent"] else dict(score=0.0, mu_kurt={}, mu_spike={}, rules=[])
        st = model.status(inf["score"])
        rows.append(dict(mulai_s=round(t0, 2), selesai_s=round(t1, 2), spike_db=round(f["spike_db"], 2),
                         kurtosis=round(f["kurt"], 2), skor=round(inf["score"], 3), status=st))
        details.append(inf)
        if st == "IMPULSIF":   # lokasi kandidat impuls: frame yang menonjol di atas median segmen
            m = (t >= t0) & (t < t1) & (rms > ACTIVE_RMS)
            if m.any():
                med = np.median(db[m]); cand = m & (db > med + model.spike_anchors[1])
                idx = np.flatnonzero(cand)
                if len(idx):
                    groups = np.split(idx, np.flatnonzero(np.diff(idx) > 4) + 1)   # gabung frame berdekatan (<=100 ms)
                    for g in groups:
                        events.append(dict(mulai_s=float(t[g[0]] - 0.0125), selesai_s=float(t[g[-1]] + 0.0125),
                                           puncak_db=float(db[g].max()), kurtosis_frame=float(kf[g].max())))
    seg = pd.DataFrame(rows)
    ev = pd.DataFrame(events).drop_duplicates(subset=["mulai_s"]) if events else pd.DataFrame(columns=["mulai_s", "selesai_s", "puncak_db", "kurtosis_frame"])
    top = int(seg.skor.values.argmax())
    score = float(seg.skor.max())
    return dict(segments=seg, events=ev.reset_index(drop=True), details=details, top=top, score=score,
                status=model.status(score), n_flagged=int((seg.status == "IMPULSIF").sum()),
                curves=dict(t=t, db=db, kurt=kf), model=model)
