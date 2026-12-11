"""Synthetic 'wingbeat' clips for tests/demos: 3 pretend species (different fundamental + harmonics),
2 recording domains: 'lab' (clean) and 'field' (noisy + different microphone tilt)."""
import numpy as np

SPECIES = {"aedes": 480.0, "anopheles": 380.0, "culex": 580.0}


def make_clip(species, domain, sr=8000, dur=2.0, rng=None):
    rng = rng or np.random.default_rng()
    t = np.arange(int(sr * dur)) / sr
    f0 = SPECIES[species] * rng.uniform(0.93, 1.07)
    f = f0 * (1 + 0.02 * np.sin(2 * np.pi * rng.uniform(0.5, 2) * t))
    phase = 2 * np.pi * np.cumsum(f) / sr
    x = sum((0.5 ** k) * np.sin((k + 1) * phase) for k in range(4))
    if domain == "lab":
        x = x + rng.normal(0, 0.15, len(t))
    else:  # field: much more noise + a coloured (low-pass tilted) microphone response
        x = x + rng.normal(0, 0.9, len(t))
        spec = np.fft.rfft(x)
        tilt = 1.0 / (1.0 + (np.fft.rfftfreq(len(x), 1 / sr) / rng.uniform(600, 1200)) ** 2)
        x = np.fft.irfft(spec * tilt, len(x))
    return (x / (np.abs(x).max() + 1e-9)).astype(np.float32), sr
