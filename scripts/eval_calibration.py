"""
Is the shown risk percentage honest, and would one "temperature" T make it
more honest? Pre-registered in reports/calibration/REPORT_RU.md.

  K  p' = sigmoid(logit_stacker / T): T > 1 softer, T < 1 more confident;
     the verdict at 0.5 never changes (sigmoid(0) = 0.5).

1. Nested cross-validation on the TRAINING set only (app.py's
   training_data, 2,802 messages): outer GroupKFold(5, shuffled) by
   template, 3 repeats; in every outer fold the whole system (5 inner
   folds + stacker) is trained on 4/5 and scores the held-out 1/5, like the
   live model scores new messages. T is fitted on these scores by log-loss;
   its gain is measured cross-fitted (T fitted without the scored fold).
2. The test sets, with T fixed from step 1: the jury's 282 messages (model
   trained on its training part, as fraud_model.train_site_model does) and,
   with the model trained on everything (like the site), the 2,574 real UCI
   SMS, family, bank, Kazakhstan-schemes, remote-access and news tests:
   log-loss, Brier, ECE, and the counts at the site's thresholds 0.3 / 0.5 / 0.8.

Writes reports/calibration/results.json.
Run:  python scripts/eval_calibration.py      (about 15 minutes)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import fraud_eval as fe  # noqa: E402
import fraud_model as fm  # noqa: E402

OUT = ROOT / "reports" / "calibration"
NEWS_PATH = ROOT / "data" / "schemes" / "news_kz_test.csv"
REPEATS = 3
OUTER_FOLDS = 5
CUTS = (0.3, 0.5, 0.8)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def stacker_logit(model: fm.FraudEnsemble, texts) -> np.ndarray:
    s = model.score(list(texts))
    return model.stacker.decision_function(fm._stack_matrix(s))


def log_loss(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p):
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def ece(y, p, bins=10):
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).sum()
                     for b in range(bins) if (idx == b).any()) / len(p))


def metrics(y, z, t=1.0):
    p = sigmoid(np.asarray(z) / t)
    return {"log_loss": round(log_loss(y, p), 5), "brier": round(brier(y, p), 5), "ece": round(ece(y, p), 5)}


def fit_temperature(y, z) -> float:
    res = minimize_scalar(lambda lt: log_loss(y, sigmoid(np.asarray(z) / np.exp(lt))),
                          bounds=(np.log(0.2), np.log(5.0)), method="bounded", options={"xatol": 1e-6})
    return float(np.exp(res.x))


def fit(texts, y):
    texts = list(texts)
    return fm.FraudEnsemble().fit(texts, np.asarray(y), fm.featurise(texts), fm.template_groups(texts))


def band_counts(y, z, t):
    p = sigmoid(np.asarray(z) / t)
    y = np.asarray(y)
    out = {}
    for c in CUTS:
        out[f"genuine_at_or_above_{c}"] = int(((p >= c) & (y == 0)).sum())
        out[f"scams_below_{c}"] = int(((p < c) & (y == 1)).sum())
    return out


def main():
    df = fe.load_dataset()
    extra = fm.extra_training_examples()
    texts = df["text"].tolist() + [t for t, _ in extra]
    y = np.array(df["label"].tolist() + [label for _, label in extra])
    groups = fm.template_groups(texts)
    out = {"n_train": len(texts), "repeats": REPEATS, "outer_folds": OUTER_FOLDS}

    # 1. nested cross-validation on the training set
    oof = np.zeros((REPEATS, len(texts)))
    fold_of = np.zeros((REPEATS, len(texts)), dtype=int)
    for r in range(REPEATS):
        for k, (tr, te) in enumerate(GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=r).split(texts, y, groups)):
            m = fit([texts[i] for i in tr], y[tr])
            oof[r, te] = stacker_logit(m, [texts[i] for i in te])
            fold_of[r, te] = k
            print(f"repeat {r} fold {k} done", flush=True)
    t_all = fit_temperature(np.tile(y, REPEATS), oof.ravel())
    cross = []
    for r in range(REPEATS):
        zr = np.zeros(len(texts))
        for k in range(OUTER_FOLDS):
            held = fold_of[r] == k
            tk = fit_temperature(y[~held], oof[r, ~held])
            zr[held] = oof[r, held] / tk
        cross.append({"A": metrics(y, oof[r]), "K_cross_fitted": metrics(y, zr), "T_fitted_on_all": metrics(y, oof[r], t_all)})
    mean = {k: {m: round(float(np.mean([c[k][m] for c in cross])), 5) for m in ("log_loss", "brier", "ece")}
            for k in ("A", "K_cross_fitted", "T_fitted_on_all")}
    out["nested_cv"] = {"temperature": round(t_all, 4), "per_repeat": cross, "mean": mean,
                        "log_loss_gain_cross_fitted": round(1 - mean["K_cross_fitted"]["log_loss"] / mean["A"]["log_loss"], 4),
                        "reliability_A": reliability(np.tile(y, REPEATS), sigmoid(oof.ravel())),
                        "reliability_K": reliability(np.tile(y, REPEATS), sigmoid(oof.ravel() / t_all))}
    print("nested", json.dumps(out["nested_cv"]["mean"]), "T", t_all, flush=True)
    write(out)

    # 2. test sets, T fixed
    n_written = len(df)
    w_feats = fm.featurise(texts[:n_written])
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=fm.EVAL_TEST_SIZE, random_state=fm.MODEL_RANDOM_STATE)
                  .split(w_feats, y[:n_written], fm.template_groups(texts[:n_written])))
    tr_all = np.concatenate([tr, np.arange(n_written, len(texts))])
    m = fit([texts[i] for i in tr_all], y[tr_all])
    zj = stacker_logit(m, [texts[i] for i in te])
    yj = y[te]
    out["jury_test"] = {"A": {**metrics(yj, zj), **band_counts(yj, zj, 1.0)},
                        "K": {**metrics(yj, zj, t_all), **band_counts(yj, zj, t_all)}}
    print("jury", out["jury_test"], flush=True)

    full = fit(texts, y)
    sets = {}
    hold = fm.load_real_holdout()
    sets["uci_holdout"] = (hold["text"].tolist(), hold["label"].astype(int).to_numpy())
    fam = fm.load_family_test()
    fam = fam[fam["note"].isin(["family", "relative_scam"])]
    sets["family_test"] = (fam["text"].tolist(), fam["label"].astype(int).to_numpy())
    bank = fm.load_bank_notifications_test()
    sets["bank_test"] = (bank["text"].tolist(), bank["label"].astype(int).to_numpy())
    st = fm.load_kz_schemes_test()
    st = st[st["note"] != "ambiguous_friend"]
    sets["schemes_test"] = (st["text"].tolist(), st["label"].astype(int).to_numpy())
    rat = fm.load_remote_access_test()
    rat = rat[rat["note"] != "warning"]
    sets["remote_access_test"] = (rat["text"].tolist(), rat["label"].astype(int).to_numpy())
    news = pd.read_csv(NEWS_PATH, dtype={"text": str})
    sets["news"] = (news["text"].tolist(), news["label"].astype(int).to_numpy())
    pooled_y, pooled_z = [yj], [zj]
    for name, (tx, yy) in sets.items():
        z = stacker_logit(full, tx)
        out[name] = {"A": {**metrics(yy, z), **band_counts(yy, z, 1.0)},
                     "K": {**metrics(yy, z, t_all), **band_counts(yy, z, t_all)}}
        pooled_y.append(yy)
        pooled_z.append(z)
        print(name, out[name], flush=True)
    py, pz = np.concatenate(pooled_y), np.concatenate(pooled_z)
    out["site_thresholds_all_sets"] = {}
    for k, t in (("A", 1.0), ("K", t_all)):
        b = band_counts(py, pz, t)
        out["site_thresholds_all_sets"][k] = {
            **b, "errors_at_0.3": b["genuine_at_or_above_0.3"] + b["scams_below_0.3"],
            "verdicts_at_0.5_flagged": int((sigmoid(pz / t) >= 0.5).sum())}
    print("thresholds", out["site_thresholds_all_sets"], flush=True)
    write(out)


def reliability(y, p, bins=10):
    idx = np.minimum((np.asarray(p) * bins).astype(int), bins - 1)
    return [{"bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}", "n": int((idx == b).sum()),
             "mean_predicted": round(float(np.asarray(p)[idx == b].mean()), 4),
             "fraction_fraud": round(float(np.asarray(y)[idx == b].mean()), 4)}
            for b in range(bins) if (idx == b).any()]


def write(out):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", OUT / "results.json", flush=True)


if __name__ == "__main__":
    main()
