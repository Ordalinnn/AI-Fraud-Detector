"""
Does adding the Kazakhstan-schemes file (data/schemes/kz_schemes_train.csv,
scripts/make_kz_schemes.py) catch the scams Kazakhstan news reported in
2025-2026 without new false alarms?

Compares two systems that differ ONLY in that file:
  A  current training data before it (app.py `data` + 400 real UCI SMS +
     195 bank notifications)
  B  the same + data/schemes/kz_schemes_train.csv
on
  1. the jury's 282 test messages (same split as scripts/run_jury_evaluation.py;
     each system trained on the other 1 116 written messages + its extras),
     and the same on 10 other group splits (seeds 0-9), so one lucky split
     cannot decide,
  2. data/schemes/news_kz_test.csv - 30 texts quoted word for word in
     Kazakhstan news (15 written scam messages, 13 phone-call phrases,
     2 genuine government SMS); never trained on,
  3. data/schemes/kz_schemes_test.csv - 61 RU/KZ messages written separately
     from the templates (30 scams, 29 genuine look-alikes, 2 ambiguous
     "lend me money" messages from a real friend, reported apart),
  4. data/bank/bank_notifications_test.csv (52) and the 2 574 real UCI SMS
     never used in training,
(2-4: systems trained on everything, like the live site; raw ensemble
probability at 0.5, without the one-time-code cap, as in
scripts/eval_bank_notifications.py). Also reports how close each test text
is to its nearest training template (char 3-5-gram cosine).

Writes reports/kz_schemes/results.json.
Run:  python scripts/eval_kz_schemes.py            (about 10 minutes)
      python scripts/eval_kz_schemes.py --seeds 0  (skip the 10 extra splits)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import fraud_eval as fe  # noqa: E402
import fraud_model as fm  # noqa: E402

OUT = ROOT / "reports" / "kz_schemes"
NEWS_PATH = ROOT / "data" / "schemes" / "news_kz_test.csv"


def fit(texts, y):
    texts = list(texts)
    return fm.FraudEnsemble().fit(texts, np.asarray(y), fm.featurise(texts), fm.template_groups(texts))


def split_eval(texts, y, feats, groups, extras, seed):
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=fm.EVAL_TEST_SIZE, random_state=seed).split(feats, y, groups))
    res = {}
    for name, ex in extras.items():
        m = fit([texts[i] for i in tr] + [t for t, _ in ex], np.concatenate([y[tr], [l for _, l in ex]]))
        p = (m.score([texts[i] for i in te])["final"] >= 0.5).astype(int)
        yt = y[te]
        res[name] = {"n": int(len(te)), "accuracy": round(float((p == yt).mean()), 4),
                     "TP": int(((p == 1) & (yt == 1)).sum()), "FN": int(((p == 0) & (yt == 1)).sum()),
                     "FP": int(((p == 1) & (yt == 0)).sum()), "TN": int(((p == 0) & (yt == 0)).sum())}
    return res


def nearest_similarity(test_texts, train_texts):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(list(train_texts) + list(test_texts))
    return cosine_similarity(vec.transform(test_texts), vec.transform(train_texts)).max(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10, help="extra group splits (0 = only the jury split)")
    args = ap.parse_args()

    df = fe.load_dataset()
    texts, y = df["text"].tolist(), df["label"].to_numpy()
    base = fm.load_real_training_sample() + fm.load_bank_notifications()
    schemes = fm.load_kz_schemes()
    if not schemes:
        raise SystemExit("data/schemes/kz_schemes_train.csv missing: run scripts/make_kz_schemes.py")
    extras = {"A": base, "B": base + schemes}
    out = {"n_written": len(texts), "n_schemes_train": len(schemes),
           "n_schemes_train_fraud": int(sum(l for _, l in schemes))}

    feats, groups = fm.featurise(texts), fm.template_groups(texts)
    out["jury_test"] = split_eval(texts, y, feats, groups, extras, fm.MODEL_RANDOM_STATE)
    print("jury", out["jury_test"], flush=True)
    if args.seeds:
        runs = [split_eval(texts, y, feats, groups, extras, s) for s in range(args.seeds)]
        acc = {k: [r[k]["accuracy"] for r in runs] for k in extras}
        diff = np.array(acc["B"]) - np.array(acc["A"])
        out["other_splits"] = {"seeds": list(range(args.seeds)), "runs": runs,
                               "mean_accuracy": {k: round(float(np.mean(v)), 4) for k, v in acc.items()},
                               "B_minus_A": {"mean": round(float(diff.mean()), 4), "better": int((diff > 0).sum()),
                                             "same": int((diff == 0).sum()), "worse": int((diff < 0).sum())}}
        print("splits", out["other_splits"]["mean_accuracy"], out["other_splits"]["B_minus_A"], flush=True)

    news = pd.read_csv(NEWS_PATH, dtype={"text": str})
    st = fm.load_kz_schemes_test()
    bank = fm.load_bank_notifications_test()
    hold = fm.load_real_holdout()
    for name, ex in extras.items():
        m = fit(texts + [t for t, _ in ex], np.concatenate([y, [l for _, l in ex]]))
        news[name] = m.score(news["text"].tolist())["final"]
        st[name] = m.score(st["text"].tolist())["final"]
        sb = m.score(bank["text"].tolist())["final"]
        sh = m.score(hold["text"].tolist())["final"]
        hl = hold["label"].astype(int).to_numpy()
        out.setdefault("bank_test", {})[name] = {
            "safe_false_alarms": int(((sb >= .5) & (bank["label"] == 0)).sum()), "safe": int((bank["label"] == 0).sum()),
            "fraud_caught": int(((sb >= .5) & (bank["label"] == 1)).sum()), "fraud": int((bank["label"] == 1).sum())}
        out.setdefault("real_holdout", {})[name] = {
            "ham_false_alarms": int(((sh >= .5) & (hl == 0)).sum()), "ham": int((hl == 0).sum()),
            "spam_flagged": int(((sh >= .5) & (hl == 1)).sum()), "spam": int((hl == 1).sum())}

    def counts(frame, col):
        return {"caught": int((frame[col] >= .5).sum()), "total": int(len(frame))}

    written = news[(news["label"] == 1) & (news["channel"] != "звонок")]
    calls = news[news["channel"] == "звонок"]
    clean = news[news["label"] == 0]
    out["news"] = {k: {"written_scams": counts(written, k),
                       "written_scams_ru": counts(written[written["language"] == "ru"], k),
                       "written_scams_kz": counts(written[written["language"] == "kz"], k),
                       "call_phrases": counts(calls, k),
                       "genuine_false_alarms": counts(clean, k)} for k in extras}
    main_st = st[st["note"] != "ambiguous_friend"]
    out["schemes_test"] = {k: {"scams": counts(main_st[main_st["label"] == 1], k),
                               "scams_kz": counts(main_st[(main_st["label"] == 1) & (main_st["language"] == "kz")], k),
                               "genuine_false_alarms": counts(main_st[main_st["label"] == 0], k),
                               "ambiguous_flagged": counts(st[st["note"] == "ambiguous_friend"], k)} for k in extras}
    train_texts = [t for t, _ in schemes]
    for key, frame in (("news", news), ("schemes_test", st)):
        sim = nearest_similarity(frame["text"].tolist(), train_texts)
        frame["nearest_train_sim"] = sim
        out[key + "_nearest_train_similarity"] = {"median": round(float(np.median(sim)), 3), "max": round(float(sim.max()), 3)}
    out["news_messages"] = news[["text", "label", "language", "channel", "A", "B", "nearest_train_sim"]].round(4).to_dict("records")
    out["schemes_test_messages"] = st[["text", "label", "language", "note", "A", "B", "nearest_train_sim"]].round(4).to_dict("records")
    for k in ("news", "schemes_test", "bank_test", "real_holdout"):
        print(k, out[k], flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", OUT / "results.json")


if __name__ == "__main__":
    main()
