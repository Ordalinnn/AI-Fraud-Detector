"""
How does the detector treat anti-fraud warnings ("МВД предупреждает: никому не
сообщайте код"), and scams dressed up as them ("Осторожно, мошенники! ...
назовите код нашему специалисту")?

data/schemes/warnings_check.csv holds 58 genuine warnings (label 0) and 58
look-alike scams (label 1), hand-written in Russian, Kazakh and English in six
rounds (column `round`, see reports/warnings/REPORT_RU.md). None of them is in
the training data.

Reports, for the live model (trained on everything, like the site):
  1. how many genuine warnings it flags (false alarms) and how many look-alike
     scams it catches,
  2. how often fraud_logic.has_warning_language() - the check behind the
     "this reads like a warning" note - fires on the warnings, on the
     look-alike scams and on every labelled message in the repository (the
     note should be rare on ordinary messages).

Writes reports/warnings/results.json.
Run:  python scripts/eval_warnings.py   (a couple of minutes)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import fraud_eval as fe  # noqa: E402
import fraud_logic as fl  # noqa: E402
import fraud_model as fm  # noqa: E402

OUT = ROOT / "reports" / "warnings"
WARNINGS_PATH = ROOT / "data" / "schemes" / "warnings_check.csv"
NEWS_PATH = ROOT / "data" / "schemes" / "news_kz_test.csv"


def labelled_sets() -> dict:
    df = fe.load_dataset()
    bank = fm.load_bank_notifications_test()
    schemes = fm.load_kz_schemes_test()
    news = pd.read_csv(NEWS_PATH, dtype={"text": str})
    hold = fm.load_real_holdout()
    return {
        "app_written": list(zip(df["text"], df["label"])),
        "real_train_sample": fm.load_real_training_sample(),
        "bank_train": fm.load_bank_notifications(),
        "bank_test": list(zip(bank["text"], bank["label"])),
        "kz_schemes_train": fm.load_kz_schemes(),
        "kz_schemes_test": list(zip(schemes["text"], schemes["label"])),
        "family_train": fm.load_family_messages(),
        "news_kz": list(zip(news["text"], news["label"])),
        "uci_holdout": list(zip(hold["text"], hold["label"].astype(int))),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    w = pd.read_csv(WARNINGS_PATH, dtype={"text": str})
    w["note"] = [fl.has_warning_language(t) for t in w["text"]]

    df = fe.load_dataset()
    extra = fm.extra_training_examples()
    texts = df["text"].tolist() + [t for t, _ in extra]
    y = np.array(df["label"].tolist() + [label for _, label in extra])
    model = fm.FraudEnsemble().fit(texts, y)
    w["score"] = model.score(w["text"].tolist())["final"]

    def block(frame):
        return {"total": int(len(frame)),
                "model_flags": int((frame["score"] >= .5).sum()),
                "note_shown": int(frame["note"].sum())}

    out = {
        "warnings": {
            "genuine": block(w[w["label"] == 0]),
            "lookalike_scams": block(w[w["label"] == 1]),
            "by_language": {lang: {"genuine": block(g[g["label"] == 0]), "lookalike_scams": block(g[g["label"] == 1])}
                            for lang, g in w.groupby("language")},
        },
        "note_on_labelled_data": {},
    }
    for name, rows in labelled_sets().items():
        rows = [(t, int(label)) for t, label in rows]
        out["note_on_labelled_data"][name] = {
            "scams": sum(1 for _, label in rows if label == 1),
            "scams_with_note": sum(1 for t, label in rows if label == 1 and fl.has_warning_language(t)),
            "safe": sum(1 for _, label in rows if label == 0),
            "safe_with_note": sum(1 for t, label in rows if label == 0 and fl.has_warning_language(t)),
        }
    (OUT / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["warnings"], ensure_ascii=False, indent=1))
    print(json.dumps(out["note_on_labelled_data"], ensure_ascii=False))


if __name__ == "__main__":
    main()
