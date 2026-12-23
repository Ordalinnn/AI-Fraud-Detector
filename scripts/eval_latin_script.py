"""
Does the Latin-script step (translit.py) catch Russian and Kazakh messages
written in Latin letters, without losses anywhere else? Pre-registered in
reports/latin_script/REPORT_RU.md.

  A  the live system without the step (fraud_logic.TRANSLIT_INPUT = False)
  B  the same with the step

No training message is converted (checked below), so A and B are the SAME
trained models; only the processing of new messages differs. Every model
is trained once and scores the messages both ways.

1. Gates on the original test sets (as scripts/eval_remote_access.py):
   the jury's 282 messages and 10 other group splits; with the model trained
   on everything: the 2,574 real UCI SMS, family, bank, Kazakhstan-schemes,
   remote-access and news tests; again with 5 other model seeds.
2. Target: mechanical Latin-script copies (scripts/translit_copies.py) of
   the Russian and Kazakh messages of the jury test, schemes, family, bank
   and remote-access tests (news is not copied), six conventions, on seed
   42 and the 5 other seeds.

Writes reports/latin_script/results.json.
Run:  python scripts/eval_latin_script.py      (about 30 minutes on 4 CPUs)
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import fraud_eval as fe  # noqa: E402
import fraud_logic as fl  # noqa: E402
import fraud_model as fm  # noqa: E402
import translit  # noqa: E402
from translit_copies import CONVENTIONS, HELD_OUT_CONVENTIONS, conventions_for, transliterate  # noqa: E402

OUT = ROOT / "reports" / "latin_script"
NEWS_PATH = ROOT / "data" / "schemes" / "news_kz_test.csv"
FLAG = 0.5
MODEL_SEEDS = [1, 7, 13, 21, 99]


def fit(texts, y):
    texts = list(texts)
    return fm.FraudEnsemble().fit(texts, np.asarray(y), fm.featurise(texts), fm.template_groups(texts))


def score_both(model, texts):
    """(A, B) final probabilities: without and with the Latin-script step."""
    out = []
    for flag in (False, True):
        fl.TRANSLIT_INPUT = flag
        out.append(np.asarray(model.score(list(texts))["final"], dtype=float))
    fl.TRANSLIT_INPUT = True
    return out


def n_converted(texts):
    return int(sum(translit.is_translit(fl.normalize_text(t)) for t in texts))


def lang_of(x):
    x = str(x).lower()
    return "kz" if x in ("kz", "kk") else x


def copies(frame, set_name):
    """Latin-script copies of the Russian/Kazakh rows: [(convention, text, label, original)]."""
    rows = []
    for t, label, lang in zip(frame["text"], frame["label"], frame["language"]):
        lang = lang_of(lang)
        if lang not in ("ru", "kz"):
            continue
        for c in conventions_for(lang):
            seed = zlib.crc32(f"{set_name}|{t}".encode("utf-8"))
            rows.append((c, transliterate(t, c, lang == "kz", seed), int(label), t))
    return rows


def target_counts(model, rows):
    """Per convention and pooled: scams caught and genuine flagged, A and B,
    and the same messages in Cyrillic (native: A = B there)."""
    if not rows:
        return {}
    conv = np.array([r[0] for r in rows])
    y = np.array([r[2] for r in rows])
    a, b = score_both(model, [r[1] for r in rows])
    nat = score_both(model, [r[3] for r in rows])[1]
    conv_flag = np.array([translit.is_translit(fl.normalize_text(r[1])) for r in rows])

    def block(mask):
        s, g = mask & (y == 1), mask & (y == 0)
        return {"scams": int(s.sum()), "genuine": int(g.sum()),
                "A_caught": int((a[s] >= FLAG).sum()), "B_caught": int((b[s] >= FLAG).sum()),
                "native_caught": int((nat[s] >= FLAG).sum()),
                "A_false_alarms": int((a[g] >= FLAG).sum()), "B_false_alarms": int((b[g] >= FLAG).sum()),
                "native_false_alarms": int((nat[g] >= FLAG).sum()),
                "converted": int(conv_flag[mask].sum())}

    out = {c: block(conv == c) for c in CONVENTIONS if (conv == c).any()}
    out["all"] = block(np.ones(len(rows), dtype=bool))
    out["held_out_conventions"] = block(np.isin(conv, HELD_OUT_CONVENTIONS))
    return out


def add(a, b):
    return {k: a.get(k, 0) + b.get(k, 0) for k in set(a) | set(b)}


def pooled(per_set):
    tot = {}
    for res in per_set.values():
        for c, blk in res.items():
            tot[c] = add(tot.get(c, {}), blk)
    for blk in tot.values():
        for side in ("A", "B", "native"):
            blk[f"{side}_recall"] = round(blk[f"{side}_caught"] / blk["scams"], 4) if blk["scams"] else None
            blk[f"{side}_fa_rate"] = round(blk[f"{side}_false_alarms"] / blk["genuine"], 4) if blk["genuine"] else None
    return tot


def main():
    df = fe.load_dataset()
    texts, y = df["text"].tolist(), df["label"].to_numpy()
    extra = fm.extra_training_examples()
    all_train = texts + [t for t, _ in extra]
    out = {"flag_threshold": FLAG, "training_texts_converted": n_converted(all_train)}
    if out["training_texts_converted"]:
        raise SystemExit("a training text is converted: A and B would need separate training")
    print("training texts converted: 0", flush=True)

    feats, groups = fm.featurise(texts), fm.template_groups(texts)

    def split(seed):
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=fm.EVAL_TEST_SIZE, random_state=seed).split(feats, y, groups))
        m = fit([texts[i] for i in tr] + [t for t, _ in extra], np.concatenate([y[tr], [l for _, l in extra]]))
        a, b = score_both(m, [texts[i] for i in te])
        yt = y[te]
        res = {}
        for k, p in (("A", a), ("B", b)):
            p = (p >= FLAG).astype(int)
            res[k] = {"n": int(len(te)), "accuracy": round(float((p == yt).mean()), 4),
                      "TP": int(((p == 1) & (yt == 1)).sum()), "FN": int(((p == 0) & (yt == 1)).sum()),
                      "FP": int(((p == 1) & (yt == 0)).sum()), "TN": int(((p == 0) & (yt == 0)).sum())}
        res["converted"] = n_converted([texts[i] for i in te])
        return m, te, res

    m_jury, te, out["jury_test"] = split(fm.MODEL_RANDOM_STATE)
    print("jury", out["jury_test"], flush=True)
    jury_frame = df.iloc[te].reset_index(drop=True)
    jury_rows = copies(jury_frame, "jury")
    target_seed42 = {"jury_test": target_counts(m_jury, jury_rows)}

    runs = []
    for s in range(10):
        runs.append(split(s)[2])
        print("split", s, runs[-1], flush=True)
    acc = {k: [r[k]["accuracy"] for r in runs] for k in ("A", "B")}
    diff = np.array(acc["B"]) - np.array(acc["A"])
    out["other_splits"] = {"seeds": list(range(10)), "runs": runs,
                           "mean_accuracy": {k: round(float(np.mean(v)), 4) for k, v in acc.items()},
                           "B_minus_A": {"mean": round(float(diff.mean()), 4), "better": int((diff > 0).sum()),
                                         "same": int((diff == 0).sum()), "worse": int((diff < 0).sum())},
                           "converted": int(sum(r["converted"] for r in runs))}

    hold = fm.load_real_holdout()
    fam = fm.load_family_test()
    news = pd.read_csv(NEWS_PATH, dtype={"text": str})
    st = fm.load_kz_schemes_test()
    bank = fm.load_bank_notifications_test()
    rat = fm.load_remote_access_test()
    written = (news["label"] == 1) & (news["channel"] != "звонок")
    calls = news["channel"] == "звонок"
    clean = news["label"] == 0

    def gates(model):
        g = {}
        a, b = score_both(model, hold["text"].tolist())
        hl = hold["label"].astype(int).to_numpy()
        g["real_holdout"] = {k: {"ham_false_alarms": int(((p >= FLAG) & (hl == 0)).sum()),
                                 "spam_flagged": int(((p >= FLAG) & (hl == 1)).sum())} for k, p in (("A", a), ("B", b))}
        g["real_holdout"]["converted"] = n_converted(hold["text"].tolist())
        a, b = score_both(model, fam["text"].tolist())
        g["family_test"] = {k: {"family_false_alarms": int(((p >= FLAG) & (fam["note"] == "family").to_numpy()).sum()),
                                "relative_scams_caught": int(((p >= FLAG) & (fam["note"] == "relative_scam").to_numpy()).sum())}
                            for k, p in (("A", a), ("B", b))}
        g["family_test"]["converted"] = n_converted(fam["text"].tolist())
        a, b = score_both(model, news["text"].tolist())
        g["news"] = {k: {"written_scams_caught": int(((p >= FLAG) & written.to_numpy()).sum()),
                         "call_phrases_caught": int(((p >= FLAG) & calls.to_numpy()).sum()),
                         "genuine_false_alarms": int(((p >= FLAG) & clean.to_numpy()).sum())} for k, p in (("A", a), ("B", b))}
        g["news"]["converted"] = n_converted(news["text"].tolist())
        a, b = score_both(model, st["text"].tolist())
        main_mask = (st["note"] != "ambiguous_friend").to_numpy()
        g["schemes_test"] = {k: {"scams_caught": int(((p >= FLAG) & main_mask & (st["label"] == 1).to_numpy()).sum()),
                                 "genuine_false_alarms": int(((p >= FLAG) & main_mask & (st["label"] == 0).to_numpy()).sum())}
                             for k, p in (("A", a), ("B", b))}
        g["schemes_test"]["converted"] = n_converted(st["text"].tolist())
        a, b = score_both(model, bank["text"].tolist())
        g["bank_test"] = {k: {"safe_false_alarms": int(((p >= FLAG) & (bank["label"] == 0).to_numpy()).sum()),
                              "fraud_caught": int(((p >= FLAG) & (bank["label"] == 1).to_numpy()).sum())}
                          for k, p in (("A", a), ("B", b))}
        g["bank_test"]["converted"] = n_converted(bank["text"].tolist())
        a, b = score_both(model, rat["text"].tolist())
        scam = rat["note"].isin(["remote_access", "game_bonus", "card_rental"]).to_numpy()
        ok = rat["note"].isin(["screen_share_ok", "it_support_ok", "app_help_ok", "rent_ok", "job_ok"]).to_numpy()
        g["remote_access_test"] = {k: {"scams_caught": int(((p >= FLAG) & scam).sum()),
                                       "false_alarms": int(((p >= FLAG) & ok).sum())} for k, p in (("A", a), ("B", b))}
        g["remote_access_test"]["converted"] = n_converted(rat["text"].tolist())
        return g

    fam_t = fam[fam["note"].isin(["family", "relative_scam"])]
    st_t = st[st["note"] != "ambiguous_friend"]
    rat_t = rat[rat["note"] != "warning"]
    test_rows = {"schemes_test": copies(st_t, "schemes"), "family_test": copies(fam_t, "family"),
                 "bank_test": copies(bank, "bank"), "remote_access_test": copies(rat_t, "remote_access")}
    out["n_copies"] = {"jury_test": len(jury_rows), **{k: len(v) for k, v in test_rows.items()}}

    full = fit(all_train, np.array(df["label"].tolist() + [l for _, l in extra]))
    out["gates_seed42"] = gates(full)
    print("gates", json.dumps(out["gates_seed42"], ensure_ascii=False), flush=True)
    for k, rows in test_rows.items():
        target_seed42[k] = target_counts(full, rows)
    out["target_seed42"] = {"per_set": target_seed42, "pooled": pooled(target_seed42)}
    print("target seed 42", json.dumps(out["target_seed42"]["pooled"], ensure_ascii=False), flush=True)
    examples = [{"convention": r[0], "latin": r[1], "after_step": fl.prepare_text(r[1]), "label": r[2]}
                for r in (test_rows["schemes_test"][:6] + test_rows["family_test"][:3])]
    out["examples"] = examples
    write(out)

    seed_runs = []
    default_seed = fm.MODEL_RANDOM_STATE
    try:
        for seed in MODEL_SEEDS:
            fm.MODEL_RANDOM_STATE = seed
            m = fit(all_train, np.array(df["label"].tolist() + [l for _, l in extra]))
            te_set = set(te.tolist())
            mj = fit([texts[i] for i in range(len(texts)) if i not in te_set] + [t for t, _ in extra],
                     np.concatenate([np.delete(y, te), [l for _, l in extra]]))
            tgt = {"jury_test": target_counts(mj, jury_rows), **{k: target_counts(m, rows) for k, rows in test_rows.items()}}
            seed_runs.append({"seed": seed, "gates": gates(m), "target_pooled": pooled(tgt)})
            print("seed", seed, json.dumps(seed_runs[-1]["gates"], ensure_ascii=False),
                  json.dumps(seed_runs[-1]["target_pooled"]["all"]), flush=True)
    finally:
        fm.MODEL_RANDOM_STATE = default_seed
    out["other_model_seeds"] = {"seeds": MODEL_SEEDS, "runs": seed_runs}
    write(out)


def write(out):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", OUT / "results.json", flush=True)


if __name__ == "__main__":
    main()
