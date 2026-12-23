"""
Does adding the remote-access file (data/schemes/remote_access_train.csv,
scripts/make_remote_access_messages.py) teach the model the "install
AnyDesk / share your screen" and "rent out your card" schemes without new
false alarms on screen sharing at work, IT staff, rent ads and the rest,
and without losses elsewhere? (20.12.2026: it does not pass - the live
model is A; reports/remote_access/REPORT_RU.md.)

Compares two systems that differ ONLY in that file:
  A  current training data before it (app.py `data` + 400 real UCI SMS +
     the bank-notification, Kazakhstan-schemes and family files)
  B  the same + data/schemes/remote_access_train.csv
on
  1. the jury's 282 test messages (same split as scripts/run_jury_evaluation.py;
     each system trained on the other 1 116 written messages + its extras),
     and the same on 10 other group splits (seeds 0-9),
  2. data/schemes/remote_access_test.csv - 60 RU/KZ messages written before
     the templates: 28 scams (remote access, screen sharing, game bonus,
     card rental), 1 card-rental ad quoted by the Astana police (NUR.KZ,
     27.07.2025), 28 genuine look-alikes, 3 anti-fraud warnings reported apart,
  3. data/family/family_test.csv (70), data/schemes/news_kz_test.csv (30),
     data/schemes/kz_schemes_test.csv (61), data/bank/bank_notifications_test.csv
     (52) and the 2 574 real UCI SMS never used in training,
(2-3: systems trained on everything, like the live site; raw ensemble
probability, as in the other eval scripts). "Flagged" = probability >= 0.5,
the site's default threshold.
  4. with --model-seeds: 2-3 again for A and B trained with other random
     seeds of the models (fraud_model.MODEL_RANDOM_STATE), to tell a real
     difference on the small sets from chance.

Writes reports/remote_access/results.json.
Run:  python scripts/eval_remote_access.py            (about 10 minutes)
      python scripts/eval_remote_access.py --seeds 0  (skip the 10 extra splits)
      python scripts/eval_remote_access.py --model-seeds 1 7 13 21 99   (+ about 10 minutes)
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

OUT = ROOT / "reports" / "remote_access"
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


def write(out):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", OUT / "results.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10, help="extra group splits (0 = only the jury split)")
    ap.add_argument("--model-seeds", type=int, nargs="*", default=[], help="other model seeds for checks 2-3")
    args = ap.parse_args()

    df = fe.load_dataset()
    texts, y = df["text"].tolist(), df["label"].to_numpy()
    base = (fm.load_real_training_sample() + fm.load_bank_notifications() + fm.load_kz_schemes()
            + fm.load_family_messages())
    ra = fm.load_remote_access()
    if not ra:
        raise SystemExit("data/schemes/remote_access_train.csv missing: run scripts/make_remote_access_messages.py")
    extras = {"A": base, "B": base + ra}
    out = {"n_written": len(texts), "n_remote_access_train": len(ra),
           "n_remote_access_train_fraud": int(sum(l for _, l in ra)), "flag_threshold": FLAG}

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

    rat = fm.load_remote_access_test()
    fam = fm.load_family_test()
    news = pd.read_csv(NEWS_PATH, dtype={"text": str})
    st = fm.load_kz_schemes_test()
    bank = fm.load_bank_notifications_test()
    hold = fm.load_real_holdout()
    for name, ex in extras.items():
        m = fit(texts + [t for t, _ in ex], np.concatenate([y, [l for _, l in ex]]))
        rat[name] = m.score(rat["text"].tolist())["final"]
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

    scam_notes = ["remote_access", "game_bonus", "card_rental"]
    ok_notes = ["screen_share_ok", "it_support_ok", "app_help_ok", "rent_ok", "job_ok"]
    out["remote_access_test"] = {k: {
        **{f"caught_{n}": counts(rat[rat["note"] == n][k]) for n in scam_notes},
        "caught_all_written_scams": counts(rat[rat["note"].isin(scam_notes)][k]),
        "caught_written_scams_ru": counts(rat[rat["note"].isin(scam_notes) & (rat["language"] == "ru")][k]),
        "caught_written_scams_kz": counts(rat[rat["note"].isin(scam_notes) & (rat["language"] == "kz")][k]),
        "news_quote_probability": round(float(rat[rat["note"] == "news_quote"][k].iloc[0]), 4),
        **{f"false_alarms_{n}": counts(rat[rat["note"] == n][k]) for n in ok_notes},
        "false_alarms_all_genuine": counts(rat[rat["note"].isin(ok_notes)][k]),
        "warnings_flagged": counts(rat[rat["note"] == "warning"][k]),
    } for k in extras}

    out["family_test"] = {k: {
        "family_false_alarms": counts(fam[fam["note"] == "family"][k]),
        "relative_scams_caught": counts(fam[fam["note"] == "relative_scam"][k]),
        "ambiguous_flagged": counts(fam[fam["note"].str.startswith("ambiguous")][k]),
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

    sim = nearest_similarity(rat["text"].tolist(), [t for t, _ in ra])
    rat["nearest_train_sim"] = sim
    out["remote_access_test_nearest_train_similarity"] = {"median": round(float(np.median(sim)), 3),
                                                          "max": round(float(sim.max()), 3)}
    out["remote_access_test_messages"] = rat[["text", "label", "language", "note", "A", "B",
                                              "nearest_train_sim"]].round(4).to_dict("records")
    for k in ("remote_access_test", "family_test", "news", "schemes_test", "bank_test", "real_holdout"):
        print(k, out[k], flush=True)
    write(out)

    if args.model_seeds:
        scam = rat["note"].isin(scam_notes).to_numpy()
        ok = rat["note"].isin(ok_notes).to_numpy()
        w, c, g = (written.index, calls.index, clean.index)
        main_mask = (st["note"] != "ambiguous_friend").to_numpy()
        runs = {k: [] for k in extras}
        default_seed = fm.MODEL_RANDOM_STATE
        try:
            for seed in args.model_seeds:
                fm.MODEL_RANDOM_STATE = seed
                for name, ex in extras.items():
                    m = fit(texts + [t for t, _ in ex], np.concatenate([y, [l for _, l in ex]]))
                    pr = m.score(rat["text"].tolist())["final"] >= FLAG
                    pn = pd.Series(m.score(news["text"].tolist())["final"] >= FLAG, index=news.index)
                    pb = m.score(bank["text"].tolist())["final"] >= FLAG
                    ps = m.score(st["text"].tolist())["final"] >= FLAG
                    pf = m.score(fam["text"].tolist())["final"] >= FLAG
                    runs[name].append({
                        "seed": seed,
                        "remote_access_scams_caught": int(pr[scam].sum()), "remote_access_false_alarms": int(pr[ok].sum()),
                        "news_written_caught": int(pn[w].sum()), "news_calls_caught": int(pn[c].sum()),
                        "news_genuine_false_alarms": int(pn[g].sum()),
                        "bank_false_alarms": int((pb & (bank["label"] == 0).to_numpy()).sum()),
                        "bank_fraud_caught": int((pb & (bank["label"] == 1).to_numpy()).sum()),
                        "schemes_caught": int((ps & main_mask & (st["label"] == 1).to_numpy()).sum()),
                        "schemes_false_alarms": int((ps & main_mask & (st["label"] == 0).to_numpy()).sum()),
                        "family_false_alarms": int((pf & (fam["note"] == "family").to_numpy()).sum()),
                        "relative_scams_caught": int((pf & (fam["note"] == "relative_scam").to_numpy()).sum())})
                    print("model seed", seed, name, runs[name][-1], flush=True)
        finally:
            fm.MODEL_RANDOM_STATE = default_seed
        keys = [k for k in runs["A"][0] if k != "seed"]
        out["other_model_seeds"] = {"seeds": args.model_seeds, "runs": runs,
                                    "mean": {n: {k: round(float(np.mean([r[k] for r in rs])), 2) for k in keys}
                                             for n, rs in runs.items()}}
        print("model seeds mean", out["other_model_seeds"]["mean"], flush=True)

    write(out)


if __name__ == "__main__":
    main()
