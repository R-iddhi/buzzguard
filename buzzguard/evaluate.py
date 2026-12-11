"""Honest evaluation: train on one recording domain (e.g. lab), test on another (e.g. field),
plus calibration and 'abstain when unsure' analysis."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def make_model(seed=0):
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                  class_weight="balanced_subsample", random_state=seed)


def expected_calibration_error(conf, correct, n_bins=10):
    """Average gap between confidence and actual accuracy (0 = perfectly calibrated)."""
    conf, correct = np.asarray(conf), np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)


def abstain_curve(conf, correct, thresholds=(0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    conf, correct = np.asarray(conf), np.asarray(correct, dtype=float)
    out = []
    for t in thresholds:
        m = conf >= t
        out.append({"threshold": t, "coverage": float(m.mean()),
                    "accuracy_on_answered": float(correct[m].mean()) if m.any() else None})
    return out


def _summ(y, pred, conf):
    correct = pred == y
    return {"n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "ece": expected_calibration_error(conf, correct),
            "abstain_curve": abstain_curve(conf, correct)}


def domain_shift_eval(X, y, domain, train_domain, test_domain, seed=0):
    """In-domain: 5-fold cross-validated predictions inside train_domain.
    Out-of-domain: fit on all of train_domain, predict test_domain (never seen)."""
    X, y, domain = np.asarray(X), np.asarray(y), np.asarray(domain)
    tr, te = domain == train_domain, domain == test_domain
    clf = make_model(seed)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    proba_in = cross_val_predict(clf, X[tr], y[tr], cv=cv, method="predict_proba")
    classes = np.unique(y[tr])
    in_pred, in_conf = classes[proba_in.argmax(1)], proba_in.max(1)

    clf.fit(X[tr], y[tr])
    proba_out = clf.predict_proba(X[te])
    out_pred, out_conf = clf.classes_[proba_out.argmax(1)], proba_out.max(1)
    return clf, {"train_domain": train_domain, "test_domain": test_domain,
                 "in_domain": _summ(y[tr], in_pred, in_conf),
                 "out_of_domain": _summ(y[te], out_pred, out_conf)}
