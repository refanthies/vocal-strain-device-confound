"""Leave-one-singer-out pipeline for vocal strain classification from pre-computed features.

The functions below reproduce the analysis of the paper from the public feature files
(``handcrafted_frames.npz`` and ``wavlm_embeddings.npz``) without access to the raw audio.
"""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

SEED = 42
POS_LABEL = "Moderate-Severe"
N_AUG = 2                      # simulated-device copies per training recording
FPS_HC = 100                   # hand-crafted frames per second (10 ms hop)
CUT_SEC, SEG_SEC, SEG_HOP_SEC = 7.0, 3.0, 1.0
FEATURE_SETS = ["MFCC_mean", "MFCC-CMS + VQ", "WavLM"]
DURATION_MODES = ["cut", "full", "segments"]
MODELS = ["LogReg", "SVM", "kNN", "RandomForest", "XGBoost"]
VQ_LLD = ["Loudness_sma3", "alphaRatio_sma3", "hammarbergIndex_sma3", "spectralFlux_sma3",
          "F0semitoneFrom27.5Hz_sma3nz", "jitterLocal_sma3nz", "shimmerLocaldB_sma3nz",
          "HNRdBACF_sma3nz", "logRelF0-H1-H2_sma3nz", "logRelF0-H1-A3_sma3nz"]


class Dataset:
    """Metadata and features of the 87 singers (one recording each)."""

    def __init__(self, data_dir: str | Path):
        data_dir = Path(data_dir)
        self.meta = pd.read_csv(data_dir / "metadata.csv").sort_values("singer_id").reset_index(drop=True)
        self.ids = self.meta["singer_id"].tolist()
        self.y = (self.meta["label"] == POS_LABEL).astype(int).to_numpy()
        self.device = (self.meta["recording_source"] == "singer-submitted").astype(int).to_numpy()
        self._hc = np.load(data_dir / "handcrafted_frames.npz")
        self._wv = np.load(data_dir / "wavlm_embeddings.npz")
        self._tables: dict = {}

    def hc(self, sid, compress, aug):
        k = "%s__c%d_a%d__" % (sid, int(compress), aug or 0)
        return {n: self._hc[k + n] for n in ("mfcc", "cpp", "lld")}

    def wv(self, sid, compress, aug):
        k = "%s__c%d_a%d__" % (sid, int(compress), aug or 0)
        return {n: self._wv[k + n] for n in ("per_second", "full", "layers_full")}

    def table(self, fs, mode="full", compress=False, augment=False):
        key = (fs, mode, compress, augment)
        if key not in self._tables:
            self._tables[key] = make_table(self, *key)
        return self._tables[key]


def windows(n_units, fps):
    cut, seg, hop = int(CUT_SEC * fps), int(SEG_SEC * fps), int(SEG_HOP_SEC * fps)
    return {"cut": [(0, min(n_units, cut))],
            "full": [(0, n_units)],
            "segments": [(s, s + seg) for s in range(0, n_units - seg + 1, hop)] or [(0, n_units)]}


def hc_vector(r, a, b, fs):
    mf = r["mfcc"][a:b]
    if fs == "MFCC_mean":
        return mf.mean(axis=0)
    c = mf - r["mfcc"].mean(axis=0)                                 # per-recording CMS
    d1 = librosa.feature.delta(c.T, width=9, mode="nearest").T if len(c) >= 9 else np.zeros_like(c)
    d2 = librosa.feature.delta(c.T, width=9, order=2, mode="nearest").T if len(c) >= 9 else np.zeros_like(c)
    cms = np.concatenate([c.std(0), stats.skew(c, 0), stats.kurtosis(c, 0), d1.std(0), d2.std(0)])
    L, cpp = r["lld"][a:b], r["cpp"][a:b]
    col = {n: k for k, n in enumerate(VQ_LLD)}
    f0 = L[:, col["F0semitoneFrom27.5Hz_sma3nz"]]
    v = f0 > 0 if (f0 > 0).sum() >= 10 else np.ones(len(L), bool)   # voiced frames
    g = lambda n: L[v, col[n]]
    df0 = np.abs(np.diff(f0[v])); df0 = df0[df0 < 2]
    loud = L[:, col["Loudness_sma3"]]
    vq = np.array([
        g("jitterLocal_sma3nz").mean(), g("shimmerLocaldB_sma3nz").mean(),
        g("HNRdBACF_sma3nz").mean(), g("HNRdBACF_sma3nz").std(),
        cpp[v].mean(), cpp[v].std(),
        df0.mean() if len(df0) else 0.0, f0[v].std(),
        loud.std() / (loud.mean() + 1e-6), g("spectralFlux_sma3").mean() / (loud.mean() + 1e-6),
        g("logRelF0-H1-H2_sma3nz").mean(), g("logRelF0-H1-A3_sma3nz").mean(),
        g("alphaRatio_sma3").std(), g("hammarbergIndex_sma3").std(), v.mean()])
    return np.concatenate([cms, vq])


def make_table(ds: Dataset, fs, mode, compress, augment):
    """Rows = blocks (whole recording or 3-s segments) of original and augmented recordings.
    groups = singer index (for LOSO); is_orig = row comes from the original recording."""
    augs = [None] + (list(range(1, N_AUG + 1)) if augment else [])
    X, groups, is_orig = [], [], []
    for i, sid in enumerate(ds.ids):
        for a in augs:
            if fs == "WavLM":
                r = ds.wv(sid, compress, a)
                blocks = windows(len(r["per_second"]), 1)[mode]
                X += [r["full"] if mode == "full" else r["per_second"][s:e].mean(axis=0) for s, e in blocks]
            else:
                r = ds.hc(sid, compress, a)
                blocks = windows(len(r["mfcc"]), FPS_HC)[mode]
                X += [hc_vector(r, s, e, fs) for s, e in blocks]
            groups += [i] * len(blocks)
            is_orig += [a is None] * len(blocks)
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return X, np.array(groups), np.array(is_orig)


def make_model(name, n_features, seed=SEED):
    if name == "LogReg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.01 if n_features > 200 else 1.0, max_iter=5000))
    if name == "SVM":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
    if name == "kNN":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=9))
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=1)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, random_state=seed, n_jobs=1, verbosity=0)
    raise ValueError(name)


def positive_score(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return 1 / (1 + np.exp(-model.decision_function(X)))


def loso(X, groups, is_orig, y_singer, device, model_name, device_norm=False, seed=SEED):
    """Leave-one-singer-out; returns one score in (0, 1) per singer.
    Device normalization and standardization use training singers only."""
    y_rows, dev_rows = y_singer[groups], device[groups]
    score = np.zeros(len(y_singer))
    with threadpool_limits(1):
        for i in range(len(y_singer)):
            tr, te = groups != i, (groups == i) & is_orig
            Xtr, Xte = X[tr], X[te]
            if device_norm:
                Xtr = Xtr.copy()
                for d in (0, 1):
                    mu = Xtr[dev_rows[tr] == d].mean(axis=0)
                    Xtr[dev_rows[tr] == d] -= mu
                    if device[i] == d:
                        Xte = Xte - mu
            model = make_model(model_name, X.shape[1], seed).fit(Xtr, y_rows[tr])
            score[i] = positive_score(model, Xte).mean()
    return score


def evaluate(y, score):
    pred = (score >= 0.5).astype(int)
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0), "F1-score": f1_score(y, pred, zero_division=0),
            "MCC": matthews_corrcoef(y, pred), "AUC": roc_auc_score(y, score)}


def fleiss_kappa(ratings: np.ndarray) -> float:
    """ratings: (n_items, n_raters) array of 0/1 labels."""
    n = ratings.shape[1]
    counts = np.stack([(ratings == 0).sum(1), (ratings == 1).sum(1)], axis=1)
    p_i = ((counts ** 2).sum(1) - n) / (n * (n - 1))
    p_j = counts.sum(0) / counts.sum()
    pe = (p_j ** 2).sum()
    return float((p_i.mean() - pe) / (1 - pe))
