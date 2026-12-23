"""
Does adding the family-messages file (data/family/family_train.csv,
scripts/make_family_messages.py) stop false alarms on everyday family chat
without letting "mum, it's me, send money" scams through?

Compares two systems that differ ONLY in that file:
  A  current training data before it (app.py `data` + 400 real UCI SMS +
     195 bank notifications + the Kazakhstan-schemes file)
  B  the same + data/family/family_train.csv
on
  1. the jury's 282 test messages (same split as scripts/run_jury_evaluation.py;
     each system trained on the other 1 116 written messages + its extras),
     and the same on 10 other group splits (seeds 0-9), so one lucky split
     cannot decide,
  2. data/family/family_test.csv - 70 RU/KZ messages written separately
     from the templates, before them: 42 genuine family messages, 24
     relative-in-trouble scams, 4 ambiguous ones from a real relative
     (a new number, 2 000 for the bus) reported apart,
  3. data/schemes/news_kz_test.csv (30 texts quoted in Kazakhstan news),
     data/schemes/kz_schemes_test.csv (61), data/bank/bank_notifications_test.csv
     (52) and the 2 574 real UCI SMS never used in training,
(2-3: systems trained on everything, like the live site; raw ensemble
probability, without the one-time-code cap, as in the other eval scripts).
"Flagged" = probability >= 0.5, the site's default threshold (the verdict
turns red); "not low" = >= 0.3, where the site stops saying "no clear signs"
(fraud_logic.risk_level: low < 0.6 x threshold). Also reports how close
each test text is to its nearest family template (char 3-5-gram cosine).

Writes reports/family/results.json.
Run:  python scripts/eval_family.py            (about 10 minutes)
      python scripts/eval_family.py --seeds 0  (skip the 10 extra splits)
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

OUT = ROOT / "reports" / "family"
NEWS_PATH = ROOT / "data" / "schemes" / "news_kz_test.csv"
FLAG, NOT_LOW = 0.5, 0.3


def fit(texts, y):
    texts = list(texts)
    return fm.FraudEnsemble().fit(texts, np.asarray(y), fm.featurise(texts), fm.template_groups(texts))


def split_eval(texts, y, feats, groups, extras, seed):
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=fm.EVAL_TEST_SIZE, random_state=seed).split(feats, y, groups))
    res = {}
    for name, ex in extras.items():
        m = fit([texts[i] for i in tr] + [t for t, _ in ex], np.concatenate([y[tr], [l for _, l in ex]]))
        p = (m.score([texts[i] for i in te])["final"] >= FLAG).astype(int)
        yt = y[te]
        res[name] = {"n": int(len(te)), "accuracy": round(float((p == yt).mean()), 4),
                     "TP": int(((p == 1) & (yt == 1)).sum()), "FN": int(((p == 0) & (yt == 1)).sum()),
                     "FP": int(((p == 1) & (yt == 0)).sum()), "TN": int(((p == 0) & (yt == 0)).sum())}
    return res


def nearest_similarity(test_texts, train_texts):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(list(train_texts) + list(test_texts))
    return cosine_similarity(vec.transform(test_texts), vec.transform(train_texts)).max(axis=1)


def counts(scores, cut=FLAG):
    scores = np.asarray(scores, dtype=float)
    return {"flagged": int((scores >= cut).sum()), "total": int(len(scores))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10, help="extra group splits (0 = only the jury split)")
    args = ap.parse_args()

    df = fe.load_dataset()
    texts, y = df["text"].tolist(), df["label"].to_numpy()
    base = fm.load_real_training_sample() + fm.load_bank_notifications() + fm.load_kz_schemes()
    family = fm.load_family_messages()
    if not family:
        raise SystemExit("data/family/family_train.csv missing: run scripts/make_family_messages.py")
    extras = {"A": base, "B": base + family}
    out = {"n_written": len(texts), "n_family_train": len(family),
           "n_family_train_fraud": int(sum(l for _, l in family)),
           "flag_threshold": FLAG, "not_low_threshold": NOT_LOW}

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

    fam = fm.load_family_test()
    news = pd.read_csv(NEWS_PATH, dtype={"text": str})
    st = fm.load_kz_schemes_test()
    bank = fm.load_bank_notifications_test()
    hold = fm.load_real_holdout()
    for name, ex in extras.items():
        m = fit(texts + [t for t, _ in ex], np.concatenate([y, [l for _, l in ex]]))
        fam[name] = m.score(fam["text"].tolist())["final"]
        news[name] = m.score(news["text"].tolist())["final"]
        st[name] = m.score(st["text"].tolist())["final"]
        sb = m.score(bank["text"].tolist())["final"]
        sh = m.score(hold["text"].tolist())["final"]
        hl = hold["label"].astype(int).to_numpy()
        out.setdefault("bank_test", {})[name] = {
            "safe_false_alarms": int(((sb >= FLAG) & (bank["label"] == 0)).sum()), "safe": int((bank["label"] == 0).sum()),
            "fraud_caught": int(((sb >= FLAG) & (bank["label"] == 1)).sum()), "fraud": int((bank["label"] == 1).sum())}
        out.setdefault("real_holdout", {})[name] = {
            "ham_false_alarms": int(((sh >= FLAG) & (hl == 0)).sum()), "ham": int((hl == 0).sum()),
            "spam_flagged": int(((sh >= FLAG) & (hl == 1)).sum()), "spam": int((hl == 1).sum())}

    def part(note, lang=None):
        rows = fam[fam["note"] == note]
        return rows if lang is None else rows[rows["language"] == lang]

    out["family_test"] = {k: {
        "family_false_alarms_ru": counts(part("family", "ru")[k]),
        "family_false_alarms_kz": counts(part("family", "kz")[k]),
        "family_not_low_ru": counts(part("family", "ru")[k], NOT_LOW),
        "family_not_low_kz": counts(part("family", "kz")[k], NOT_LOW),
        "relative_scams_caught_ru": counts(part("relative_scam", "ru")[k]),
        "relative_scams_caught_kz": counts(part("relative_scam", "kz")[k]),
        "ambiguous_flagged": counts(fam[fam["note"].str.startswith("ambiguous")][k]),
        "family_mean_probability": round(float(part("family")[k].mean()), 4),
        "relative_scams_min_probability": round(float(part("relative_scam")[k].min()), 4),
    } for k in extras}

    written = news[(news["label"] == 1) & (news["channel"] != "звонок")]
    calls = news[news["channel"] == "звонок"]
    clean = news[news["label"] == 0]
    out["news"] = {k: {"written_scams_caught": counts(written[k]), "call_phrases_caught": counts(calls[k]),
                       "genuine_false_alarms": counts(clean[k])} for k in extras}
    main_st = st[st["note"] != "ambiguous_friend"]
    out["schemes_test"] = {k: {"scams_caught": counts(main_st[main_st["label"] == 1][k]),
                               "genuine_false_alarms": counts(main_st[main_st["label"] == 0][k]),
                               "ambiguous_flagged": counts(st[st["note"] == "ambiguous_friend"][k])} for k in extras}

    sim = nearest_similarity(fam["text"].tolist(), [t for t, _ in family])
    fam["nearest_train_sim"] = sim
    out["family_test_nearest_train_similarity"] = {"median": round(float(np.median(sim)), 3), "max": round(float(sim.max()), 3)}
    out["family_test_messages"] = fam[["text", "label", "language", "note", "A", "B", "nearest_train_sim"]].round(4).to_dict("records")
    for k in ("family_test", "news", "schemes_test", "bank_test", "real_holdout"):
        print(k, out[k], flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", OUT / "results.json")


if __name__ == "__main__":
    main()
