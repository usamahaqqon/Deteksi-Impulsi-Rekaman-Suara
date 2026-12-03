"""Deteksi kejadian impulsif pada rekaman mikrofon (RMS + kurtosis + fuzzy logic)."""
TARGET_SR = 16000
SEGMENT_S = 5.0     # sama dengan durasi klip ESC-50 yang dipakai untuk melatih
HOP_S = 2.5         # tumpang tindih 50% agar kejadian di batas segmen tetap tertangkap
FRAME_S = 0.025     # frame 25 ms untuk RMS dan kurtosis
ACTIVE_RMS = 1e-3   # frame di bawah ~ -60 dBFS dianggap hening
