"""Audio -> features. numpy-only DSP (no librosa/numba), so it also runs on locked-down laptops.
Mel bins are defined in Hz, so clips with different sample rates give comparable features."""
import numpy as np


def read_wav(path):
    """Returns (mono float32 waveform in [-1, 1], sample_rate)."""
    from scipy.io import wavfile
    sr, x = wavfile.read(path)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / float(np.iinfo(x.dtype).max)
    else:
        x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, int(sr)


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=float) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=float) / 2595.0) - 1.0)


def mel_filterbank(sr, n_fft, n_mels=40, fmin=100.0, fmax=4000.0):
    fmax = min(fmax, sr / 2.0)
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz = _mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        c = max(c, l + 1)
        r = max(r, c + 1)
        for k in range(l, min(c, fb.shape[1])):
            fb[m - 1, k] = (k - l) / (c - l)
        for k in range(c, min(r, fb.shape[1])):
            fb[m - 1, k] = (r - k) / (r - c)
    return fb


def spectrogram(x, sr, win_s=0.032, hop_s=0.016):
    """Power spectrogram: returns (power[n_freq, n_frames], freqs_hz)."""
    n_fft = 1 << int(np.ceil(np.log2(max(32, win_s * sr))))
    hop = max(1, int(hop_s * sr))
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    n_frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * np.hanning(n_fft)[None, :]
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return power.T, np.fft.rfftfreq(n_fft, 1.0 / sr)


def log_mel(x, sr, n_mels=40, fmin=100.0, fmax=4000.0, cmn=True):
    """Log-mel spectrogram (n_mels, n_frames). cmn=True subtracts each band's mean over time,
    which removes constant microphone/background colouration (helps across recording domains)."""
    power, _ = spectrogram(x, sr)
    n_fft = (power.shape[0] - 1) * 2
    fb = mel_filterbank(sr, n_fft, n_mels, fmin, fmax)
    lm = np.log(fb @ power + 1e-10)
    if cmn:
        lm = lm - lm.mean(axis=1, keepdims=True)
    return lm


def clip_features(x, sr, n_mels=40, cmn=True, peak_band=(150.0, 1500.0)):
    """Fixed-length vector for a clip of any length:
    per-band mean/std of log-mel + dominant-frequency statistics (wingbeat tone & harmonics)."""
    x = np.asarray(x, dtype=np.float32)
    x = x - x.mean()
    lm = log_mel(x, sr, n_mels=n_mels, cmn=cmn)
    power, freqs = spectrogram(x, sr)
    band = (freqs >= peak_band[0]) & (freqs <= min(peak_band[1], sr / 2.0))
    pk = freqs[band][power[band].argmax(axis=0)]
    tonal = power[band].max(axis=0) / (power[band].sum(axis=0) + 1e-12)   # how "pure" the tone is
    stats = [np.median(pk), pk.std(), np.mean(tonal), np.percentile(pk, 25), np.percentile(pk, 75)]
    return np.concatenate([lm.mean(axis=1), lm.std(axis=1), stats])
