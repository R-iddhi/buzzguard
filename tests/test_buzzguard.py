import numpy as np
from buzzguard.features import clip_features, log_mel, mel_filterbank
from buzzguard.evaluate import domain_shift_eval, expected_calibration_error, abstain_curve
from buzzguard.synth import make_clip, SPECIES


def _dataset(n_per=40, seed=0):
    rng = np.random.default_rng(seed)
    X, y, d = [], [], []
    for dom in ("lab", "field"):
        for sp in SPECIES:
            for _ in range(n_per):
                x, sr = make_clip(sp, dom, rng=rng)
                X.append(clip_features(x, sr)); y.append(sp); d.append(dom)
    return np.array(X), np.array(y), np.array(d)


def test_features_fixed_length_and_sample_rate_independent():
    rng = np.random.default_rng(1)
    a, sr1 = make_clip("aedes", "lab", sr=8000, dur=2.0, rng=rng)
    b, sr2 = make_clip("aedes", "lab", sr=16000, dur=1.3, rng=rng)
    fa, fb = clip_features(a, sr1), clip_features(b, sr2)
    assert fa.shape == fb.shape and not np.isnan(fa).any() and not np.isnan(fb).any()
    assert abs(fa[-5] - fb[-5]) < 80     # dominant frequency (Hz) agrees across sample rates


def test_dominant_frequency_tracks_species():
    rng = np.random.default_rng(2)
    peaks = {}
    for sp in SPECIES:
        x, sr = make_clip(sp, "lab", rng=rng)
        peaks[sp] = clip_features(x, sr)[-5]
    assert peaks["anopheles"] < peaks["aedes"] < peaks["culex"]


def test_filterbank_shape_and_log_mel():
    fb = mel_filterbank(8000, 256, n_mels=40)
    assert fb.shape == (40, 129) and (fb.sum(axis=1) > 0).all()
    x, sr = make_clip("culex", "lab", rng=np.random.default_rng(3))
    assert log_mel(x, sr).shape[0] == 40


def test_domain_shift_pipeline_and_calibration():
    X, y, d = _dataset()
    clf, res = domain_shift_eval(X, y, d, "lab", "field")
    assert res["in_domain"]["accuracy"] > 0.9
    assert 0.0 <= res["out_of_domain"]["ece"] <= 1.0
    cov = [c["coverage"] for c in res["out_of_domain"]["abstain_curve"]]
    assert cov == sorted(cov, reverse=True) and cov[0] == 1.0
    print("in-domain acc %.3f | out-of-domain acc %.3f" %
          (res["in_domain"]["accuracy"], res["out_of_domain"]["accuracy"]))


def test_ece_perfect_and_bad():
    assert expected_calibration_error([1.0, 1.0], [1, 1]) == 0.0
    assert expected_calibration_error([1.0, 1.0], [0, 0]) == 1.0
    assert abstain_curve([0.9, 0.2], [1, 0])[0]["coverage"] == 1.0
