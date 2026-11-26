"""Feature extraction from raw recordings (requires the audio files, which are not public).

This module documents exactly how ``handcrafted_frames.npz`` and ``wavlm_embeddings.npz`` were
produced: preprocessing, singing-onset detection, optional Audacity-style compressor,
simulated-device augmentation, MFCC/voice-quality frames, and WavLM Base+ embeddings.

Usage:
    python src/features_from_audio.py --audio-csv my_recordings.csv --out ../data
    # my_recordings.csv: columns singer_id, path
"""
import argparse
import zlib

import librosa
import numpy as np
import pandas as pd
import scipy.signal as ss

SEED = 42
SR = 16000
HPF_HZ = 60
FRAME_HOP, FRAME_WIN, N_FFT = 160, 400, 512
TARGET_RMS = 0.1
ONSET_TOP_DB, ONSET_MIN_SEC = 35, 0.25
COMPRESSOR = dict(threshold_db=-12.0, noise_floor_db=-40.0, ratio=2.0, attack_s=0.2, release_s=1.0,
                  makeup_gain=True, peak_based=False)
N_AUG = 2
N_MFCC, N_MELS, FMIN, FMAX = 20, 40, 60, 7600
WAVLM_NAME = "microsoft/wavlm-base-plus"
WAVLM_LAYERS = list(range(6, 13))
WAVLM_FPS = 50
VQ_LLD = ["Loudness_sma3", "alphaRatio_sma3", "hammarbergIndex_sma3", "spectralFlux_sma3",
          "F0semitoneFrom27.5Hz_sma3nz", "jitterLocal_sma3nz", "shimmerLocaldB_sma3nz",
          "HNRdBACF_sma3nz", "logRelF0-H1-H2_sma3nz", "logRelF0-H1-A3_sma3nz"]
VARIANTS = [(c, a) for c in (False, True) for a in [None] + list(range(1, N_AUG + 1))]


def load_audio(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    y = y - np.mean(y)                                              # DC offset removal
    b, a = ss.butter(4, HPF_HZ / (SR / 2), btype="high")
    return ss.filtfilt(b, a, y).astype(np.float32)


def find_singing(y):
    """Singing onset and offset (s): first/last run of active frames lasting >= 0.25 s."""
    rms = librosa.feature.rms(y=y, frame_length=FRAME_WIN, hop_length=FRAME_HOP)[0]
    db = 20 * np.log10(rms + 1e-10)
    active = db > np.percentile(db, 95) - ONSET_TOP_DB
    k = int(ONSET_MIN_SEC * SR / FRAME_HOP)
    idx = np.flatnonzero(np.convolve(active.astype(int), np.ones(k, int), "valid") == k)
    if len(idx) == 0:
        return 0.0, len(y) / SR
    return idx[0] * FRAME_HOP / SR, min(len(y), (idx[-1] + k) * FRAME_HOP) / SR


def audacity_compressor(y, threshold_db=-12.0, noise_floor_db=-40.0, ratio=2.0, attack_s=0.2,
                        release_s=1.0, makeup_gain=True, peak_based=False):
    """Compressor with the default parameters of the Audacity Compressor effect."""
    peak = 10 ** (-1 / 20)
    y = y / (np.max(np.abs(y)) + 1e-9) * peak
    hop = 128
    n = int(np.ceil(len(y) / hop))
    frames = np.pad(y, (0, n * hop - len(y))).reshape(n, hop)
    level = np.abs(frames).max(axis=1) if peak_based else np.sqrt((frames ** 2).mean(axis=1))
    level_db = 20 * np.log10(level + 1e-10)
    a_att, a_rel = np.exp(-hop / (attack_s * SR)), np.exp(-hop / (release_s * SR))
    env, e = np.empty(n), level_db[0]
    for i, x in enumerate(level_db):
        a = a_att if x > e else a_rel
        e = a * e + (1 - a) * x
        env[i] = e
    gain_db = -np.maximum(env - threshold_db, 0.0) * (1 - 1 / ratio)
    gain_db[env < noise_floor_db] = 0.0
    gain = np.interp(np.arange(len(y)), (np.arange(n) + 0.5) * hop, 10 ** (gain_db / 20))
    out = y * gain
    if makeup_gain:
        out = out / (np.max(np.abs(out)) + 1e-9) * peak
    return out.astype(np.float32)


def simulate_device(y, rng):
    """Augmentation: low-pass, high-pass, spectral tilt, and background noise."""
    out = y.copy()
    if rng.random() < 0.6:
        b, a = ss.butter(4, rng.uniform(3500, 7500) / (SR / 2), btype="low")
        out = ss.lfilter(b, a, out)
    b, a = ss.butter(2, rng.uniform(60, 250) / (SR / 2), btype="high")
    out = ss.lfilter(b, a, out)
    alpha = rng.uniform(-0.5, 0.5)
    out = ss.lfilter([1, -alpha], [1], out) if alpha > 0 else ss.lfilter([1], [1, alpha], out)
    snr = rng.uniform(25, 40)
    out = out + rng.normal(0, np.sqrt(np.mean(out ** 2) / 10 ** (snr / 10)), len(out))
    return out.astype(np.float32)


def preprocess(path, key, compress=False, aug=None):
    """Returns the RMS-normalized sung portion. ``key`` seeds the augmentation."""
    y = load_audio(path)
    on, off = find_singing(y)
    if aug is not None:
        y = simulate_device(y, np.random.default_rng(zlib.crc32(("%s|%d|%d" % (key, aug, SEED)).encode())))
    if compress:
        y = audacity_compressor(y, **COMPRESSOR)
    y = y[int(on * SR):int(off * SR)]
    y = y * (TARGET_RMS / (np.sqrt(np.mean(y ** 2)) + 1e-9))
    return np.clip(y, -1, 1).astype(np.float32)


def cepstral_peak_prominence(y):
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=FRAME_HOP)) + 1e-9
    ceps = np.fft.irfft(20 * np.log10(S), axis=0)
    lo, hi = SR // 1000, SR // 60
    seg, q = ceps[lo:hi], np.arange(lo, hi) / SR
    coef = np.linalg.lstsq(np.vstack([q, np.ones_like(q)]).T, seg, rcond=None)[0]
    pk = seg.argmax(axis=0)
    return (seg[pk, np.arange(seg.shape[1])] - (coef[0] * q[pk] + coef[1])).astype(np.float32)


def handcrafted_frames(y_p):
    import opensmile
    mfcc = librosa.feature.mfcc(y=y_p, sr=SR, n_mfcc=N_MFCC, n_fft=N_FFT, win_length=FRAME_WIN,
                                hop_length=FRAME_HOP, n_mels=N_MELS, fmin=FMIN, fmax=FMAX).T
    cpp = cepstral_peak_prominence(y_p)
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.LowLevelDescriptors)
    lld = smile.process_signal(y_p, SR)[VQ_LLD].to_numpy()
    T = min(len(mfcc), len(cpp), len(lld))
    return {"mfcc": mfcc[:T].astype(np.float32), "cpp": cpp[:T], "lld": lld[:T].astype(np.float32)}


class WavLMEmbedder:
    def __init__(self):
        import torch
        from transformers import AutoFeatureExtractor, WavLMModel
        self.torch = torch
        self.fe = AutoFeatureExtractor.from_pretrained(WAVLM_NAME)
        self.model = WavLMModel.from_pretrained(WAVLM_NAME).eval()

    def __call__(self, y_p):
        chunks = []
        with self.torch.no_grad():
            for s in range(0, len(y_p), 20 * SR):                  # 20-s chunks to save memory
                ch = y_p[s:s + 20 * SR]
                if len(ch) < SR // 2 and chunks:
                    break
                hs = self.model(**self.fe(ch, sampling_rate=SR, return_tensors="pt"),
                                output_hidden_states=True).hidden_states
                chunks.append(self.torch.stack(hs)[:, 0].numpy())  # (13 layers, frames, 768)
        H = np.concatenate(chunks, axis=1)
        Hm = H[WAVLM_LAYERS].mean(axis=0)                           # mean of layers 6-12
        n_sec = max(1, Hm.shape[0] // WAVLM_FPS)
        return {"per_second": np.stack([Hm[k * WAVLM_FPS:(k + 1) * WAVLM_FPS].mean(0) for k in range(n_sec)]),
                "full": Hm.mean(axis=0), "layers_full": H.mean(axis=1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-csv", required=True, help="CSV with columns singer_id, path")
    ap.add_argument("--out", default="../data")
    args = ap.parse_args()
    rec = pd.read_csv(args.audio_csv)
    emb = WavLMEmbedder()
    hc, wv = {}, {}
    for sid, path in zip(rec["singer_id"], rec["path"]):
        for c, a in VARIANTS:
            y_p = preprocess(path, sid, c, a)
            k = "%s__c%d_a%d__" % (sid, int(c), a or 0)
            hc.update({k + n: v for n, v in handcrafted_frames(y_p).items()})
            wv.update({k + n: v.astype(np.float32) for n, v in emb(y_p).items()})
        print("done:", sid)
    np.savez_compressed(f"{args.out}/handcrafted_frames.npz", **hc)
    np.savez_compressed(f"{args.out}/wavlm_embeddings.npz", **wv)


if __name__ == "__main__":
    main()
