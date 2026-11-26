"""Reproduce the results of the paper from the public feature files.

Usage:
    python run_experiments.py --data ../data            # main results (about 10-30 min)
    python run_experiments.py --data ../data --n-perm 1000 --seeds   # + permutation test and 5-seed runs
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).parent / "src"))
from pipeline import (FEATURE_SETS, DURATION_MODES, MODELS, SEED, Dataset, evaluate,  # noqa: E402
                      fleiss_kappa, loso)


def run_grid(ds, configs, n_jobs):
    out = Parallel(n_jobs=n_jobs)(delayed(loso)(
        *ds.table(c["fs"], c["mode"], c["compress"], c["augment"]), ds.y, ds.device,
        c["model"], c["device_norm"]) for c in configs)
    return pd.DataFrame([{**c, **evaluate(ds.y, s)} for c, s in zip(configs, out)]), out


def wilson(k, n, z=1.959964):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def svm_perm_fold(i, X, g, o, device, label_sets):
    """RBF-SVM fold for many label permutations: the kernel does not depend on the labels."""
    with threadpool_limits(1):
        tr, te = g != i, (g == i) & o
        Xtr, Xte = X[tr].copy(), X[te]
        dev_tr = device[g[tr]]
        for d in (0, 1):
            mu = Xtr[dev_tr == d].mean(axis=0)
            Xtr[dev_tr == d] -= mu
            if device[i] == d:
                Xte = Xte - mu
        sc = StandardScaler().fit(Xtr)
        A, B = sc.transform(Xtr), sc.transform(Xte)
        gamma = 1.0 / (A.shape[1] * A.var())
        K, Kt = rbf_kernel(A, A, gamma=gamma), rbf_kernel(B, A, gamma=gamma)
        res = np.empty(len(label_sets))
        for k, lab in enumerate(label_sets):
            d = SVC(C=1.0, kernel="precomputed").fit(K, lab[g[tr]]).decision_function(Kt)
            res[k] = (1 / (1 + np.exp(-d))).mean()
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data", help="folder with metadata.csv and the .npz feature files")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-perm", type=int, default=0, help="number of label permutations (paper: 1000)")
    ap.add_argument("--seeds", action="store_true", help="also run RF/XGBoost with 5 seeds (Experiment A)")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ds = Dataset(args.data)
    y, dev, N = ds.y, ds.device, len(ds.y)
    print("Singers: %d (MS = %d, NM = %d); self-recorded = %d, singer-submitted = %d" % (
        N, y.sum(), N - y.sum(), (dev == 0).sum(), (dev == 1).sum()))

    raters = [c for c in ("rater_1", "rater_2", "rater_3") if c in ds.meta]
    if len(raters) == 3:
        R = ds.meta[raters].to_numpy().astype(int)
        print("Fleiss' kappa = %.3f; unanimous on %d of %d; majority vote equals label: %s" % (
            fleiss_kappa(R), ((R.sum(1) == 0) | (R.sum(1) == 3)).sum(), N, bool(((R.sum(1) >= 2) == y).all())))

    # Device-confound check (Fig. 3)
    rows, self_idx = [], np.flatnonzero(dev == 0)
    for fs in FEATURE_SETS:
        X, g, o = ds.table(fs)
        s_dev = loso(X, g, o, dev, dev, "LogReg")
        s_str = loso(X, g, o, y, dev, "LogReg")
        s_sub = loso(X[self_idx], np.arange(len(self_idx)), np.ones(len(self_idx), bool), y[self_idx],
                     dev[self_idx], "LogReg")
        rows.append({"feature_set": fs, "source_balanced_acc": balanced_accuracy_score(dev, s_dev >= 0.5),
                     "strain_acc_all": accuracy_score(y, s_str >= 0.5),
                     "strain_acc_within_self_recorded": accuracy_score(y[self_idx], s_sub >= 0.5)})
    dc = pd.DataFrame(rows); dc.to_csv(out / "device_confound_check.csv", index=False)
    print("\nDevice-confound check (LogReg)\n", (dc.set_index("feature_set") * 100).round(1))

    # Experiment A (Table III)
    cfg = [dict(fs=fs, mode="full", compress=False, augment=False, model=m, device_norm=dn)
           for fs in FEATURE_SETS for dn in (False, True) for m in MODELS]
    A, _ = run_grid(ds, cfg, args.jobs); A.to_csv(out / "expA_feature_model.csv", index=False)
    print("\nExperiment A, accuracy (%)\n", (A.pivot_table(index=["fs", "device_norm"], columns="model",
                                                             values="Accuracy")[MODELS] * 100).round(1))
    if args.seeds:
        seeds = [42, 7, 123, 2024, 31337]
        jobs = [(fs, m, dn, s) for fs in FEATURE_SETS for m in ("RandomForest", "XGBoost") for dn in (False, True) for s in seeds]
        sc = Parallel(n_jobs=args.jobs)(delayed(loso)(*ds.table(fs), y, dev, m, dn, s) for fs, m, dn, s in jobs)
        t = pd.DataFrame([dict(fs=fs, model=m, device_norm=dn, seed=s, Accuracy=accuracy_score(y, v >= 0.5))
                          for (fs, m, dn, s), v in zip(jobs, sc)])
        t.to_csv(out / "expA_seeds.csv", index=False)
        print((t.groupby(["fs", "model", "device_norm"])["Accuracy"].agg(["mean", "std"]) * 100).round(1))

    # Experiment B (Table IVa)
    cfg = [dict(fs=fs, mode=mo, compress=False, augment=False, model=m, device_norm=True)
           for fs in FEATURE_SETS for mo in DURATION_MODES for m in ("LogReg", "SVM")]
    B, _ = run_grid(ds, cfg, args.jobs); B.to_csv(out / "expB_duration.csv", index=False)
    print("\nExperiment B, accuracy (%)\n", (B.pivot_table(index=["fs", "model"], columns="mode",
                                                             values="Accuracy")[DURATION_MODES] * 100).round(1))
    best_mode = B[B.fs == "WavLM"].groupby("mode")["Accuracy"].mean().idxmax()

    # Experiment C (Table IVb)
    cfg = [dict(fs="WavLM", mode=best_mode, compress=c, augment=a, model=m, device_norm=True)
           for c in (False, True) for a in (False, True) for m in ("LogReg", "SVM")]
    C, _ = run_grid(ds, cfg, args.jobs); C.to_csv(out / "expC_compressor_augmentation.csv", index=False)
    tabC = C.pivot_table(index=["compress", "augment"], columns="model", values="Accuracy")
    print("\nExperiment C, accuracy (%%) [%s]\n" % best_mode, (tabC * 100).round(1))
    mean_C = tabC.mean(axis=1).round(4)
    best_c, best_a = sorted(mean_C.index, key=lambda k: (-mean_C[k], k[0], k[1]))[0]
    final = dict(fs="WavLM", mode=best_mode, compress=bool(best_c), augment=bool(best_a), device_norm=True)
    print("Final configuration:", final)

    # Final models and baseline (Table V)
    F, sF = run_grid(ds, [dict(**final, model=m) for m in MODELS], args.jobs)
    Bs, sB = run_grid(ds, [dict(fs="MFCC_mean", mode="full", compress=False, augment=False, model=m,
                                device_norm=False) for m in MODELS], args.jobs)
    F.to_csv(out / "final_model_metrics.csv", index=False); Bs.to_csv(out / "baseline_mfcc_mean_metrics.csv", index=False)
    met = ["Accuracy", "Precision", "Recall", "F1-score", "MCC", "AUC"]
    print("\nFinal configuration\n", F.set_index("model")[met].round(3))
    print("\nMFCC_mean baseline\n", Bs.set_index("model")[met].round(3))
    bi = int(F.sort_values(["Accuracy", "AUC"], ascending=False).index[0]); best = MODELS[bi]
    bb = int(Bs.sort_values(["Accuracy", "AUC"], ascending=False).index[0])
    ok, okb = (sF[bi] >= 0.5) == y, (sB[bb] >= 0.5) == y
    pd.DataFrame({"singer_id": ds.ids, "label": y, "score_final_" + best: sF[bi],
                  "score_baseline_" + MODELS[bb]: sB[bb]}).to_csv(out / "per_singer_scores.csv", index=False)

    # Statistical tests
    k = int(ok.sum()); lo, hi = wilson(k, N)
    b, c = int((ok & ~okb).sum()), int((~ok & okb).sum())
    print("\nBest model: %s, accuracy %.1f%% (%d/%d), 95%% Wilson CI %.1f-%.1f%%" % (best, 100 * k / N, k, N, 100 * lo, 100 * hi))
    print("Binomial test vs 50%%: p = %.2g" % stats.binomtest(k, N, 0.5, alternative="greater").pvalue)
    print("McNemar vs baseline (%s): %d vs %d discordant, p = %.3f" % (
        MODELS[bb], b, c, stats.binomtest(min(b, c), b + c, 0.5).pvalue))
    if args.n_perm and best == "SVM":
        X, g, o = ds.table(final["fs"], final["mode"], final["compress"], final["augment"])
        perms = np.array([np.random.default_rng(SEED + 10_000 + i).permutation(y) for i in range(args.n_perm)])
        cols = Parallel(n_jobs=args.jobs)(delayed(svm_perm_fold)(i, X, g, o, dev, perms) for i in range(N))
        ps = np.array(cols).T
        acc = np.array([accuracy_score(perms[i], ps[i] >= 0.5) for i in range(args.n_perm)])
        print("Permutation test (%d): mean %.1f%%, 95th pct %.1f%%, p = %.4f" % (
            args.n_perm, 100 * acc.mean(), 100 * np.percentile(acc, 95), (1 + (acc >= k / N).sum()) / (1 + args.n_perm)))

    # Subgroups (Table VI and voice groups)
    rows = []
    for col in [c for c in ("recording_source", "sex", "voice_type") if c in ds.meta]:
        for name, grp in ds.meta.groupby(col):
            idx = grp.index.to_numpy()
            rows.append({"variable": col, "group": name, "n": len(idx), "n_MS": int(y[idx].sum()),
                         "acc_final": ok[idx].mean(), "acc_baseline": okb[idx].mean()})
    sub = pd.DataFrame(rows); sub.to_csv(out / "subgroup_accuracy.csv", index=False)
    print("\nSubgroups\n", sub.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
