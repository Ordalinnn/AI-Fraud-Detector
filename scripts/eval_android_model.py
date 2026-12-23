"""
The Android app before and after it runs the website's full model
(reports/android_model/REPORT_RU.md):

  A  before: the light character model alone (assets/char_model.tsv),
     no Latin-letter step
  B  after: the site's full model (assets/ensemble_model.bin,
     FraudRules.kt, Translit.kt, EnsembleScorer.kt); a message recognised as
     a genuine one-time-code SMS gets no warning at any setting

"Warned" = the app would show a warning at its sensitivity setting, i.e.
probability >= 0.35 (high), 0.5 (normal, the default), 0.8 (only obvious).
B is computed with the site's saved model: the Kotlin code gives the same
probabilities (EnsembleScorerTest, difference < 1e-9), so these are the
phone's numbers.

Data (none of it was used for training the models that score it):
  jury        the jury's 282 hand-written messages; for this set only, A and
              B are trained on the other messages (the split of the site's
              sidebar and of reports/mobile_model.json)
  sms         2,574 real English SMS (UCI) - 2,242 ordinary, 332 spam
  bank, kz_schemes, family, remote_access, news  the project's test files,
              main rows as in the other reports
  code_sms    one-time-code messages, 18 genuine and 24 scams dressed as one
  warnings    58 genuine police / bank warnings
  latin       machine-made Latin-letter copies of the Russian and Kazakh
              messages of jury, bank, kz_schemes, family and remote_access
              (six spellings, scripts/translit_copies.py)

Writes reports/android_model/results.json.
Run:  python scripts/eval_android_model.py     (about 1 minute)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import export_mobile_model as light  # noqa: E402
import fraud_eval as fe  # noqa: E402
import fraud_logic as fl  # noqa: E402
import fraud_model as fm  # noqa: E402
from build_android_model import read_header  # noqa: E402
from eval_latin_script import copies  # noqa: E402

OUT = ROOT / "reports" / "android_model"
ASSETS = ROOT / "android" / "app" / "src" / "main" / "assets"
NEWS_PATH = ROOT / "data" / "schemes" / "news_kz_test.csv"
SETTINGS = {"high": 0.35, "normal": 0.5, "obvious": 0.8}


def load_light(path: Path) -> dict:
    """The exact model file of the app, for export_mobile_model.reference_proba."""
    m = {"vocab": {}, "normalize": False}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or (line.startswith("#") and "\t" not in line):
            continue
        p = line.split("\t")
        if p[0] == "intercept" and len(p) == 2:
            m["intercept"] = float(p[1])
        elif p[0] == "normalize" and len(p) == 2:
            m["normalize"] = p[1] == light.NORMALIZE_TAG
        elif p[0] == "ngram_range" and len(p) == 3:
            m["n_min"], m["n_max"] = int(p[1]), int(p[2])
        else:
            m["vocab"][p[0]] = (float(p[1]), float(p[2]))
    return m


class System:
    """probabilities + which messages the app never warns about."""

    def __init__(self, probs, quiet=None):
        self.p = np.asarray(probs, dtype=float)
        self.quiet = np.zeros(len(self.p), bool) if quiet is None else np.asarray(quiet, bool)

    def warned(self, threshold):
        return (self.p >= threshold) & ~self.quiet


def full_system(model, texts):
    texts = list(texts)
    quiet = [fl.is_code_notification(t) for t in texts]
    return System(model.score(texts)["final"], quiet)


def counts(sys_a, sys_b, y):
    """{setting: {A: caught/false alarms, B: ...}} + totals."""
    y = np.asarray(y)
    out = {"scams": int((y == 1).sum()), "ordinary": int((y == 0).sum())}
    for name, thr in SETTINGS.items():
        out[name] = {}
        for k, s in (("A", sys_a), ("B", sys_b)):
            w = s.warned(thr)
            out[name][k] = {"caught": int((w & (y == 1)).sum()), "false_alarms": int((w & (y == 0)).sum())}
    return out


def main():
    df = fe.load_dataset()
    texts, y = df["text"].tolist(), df["label"].to_numpy()
    extra = fm.extra_training_examples()
    all_texts = texts + [t for t, _ in extra]
    all_y = np.concatenate([y, [label for _, label in extra]])
    fingerprint = fm.training_fingerprint(all_texts, all_y)
    loaded = fm.load_site_model(fingerprint)
    if loaded is None:
        raise SystemExit(f"site model not usable: {fm.site_model_problem(fingerprint)}")
    full = loaded[0]
    assert read_header()["training_fingerprint"] == fingerprint, "run scripts/build_android_model.py"
    old = load_light(ASSETS / "char_model.tsv")

    def systems(rows):
        rows = list(rows)
        return System([light.reference_proba(t, old) for t in rows]), full_system(full, rows)

    # the jury's 282: models trained without them, as in the site's sidebar
    feats, groups = fm.featurise(texts), fm.template_groups(texts)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=fm.EVAL_TEST_SIZE,
                                    random_state=fm.MODEL_RANDOM_STATE).split(feats, y, groups))
    tr_texts = [texts[i] for i in tr] + [t for t, _ in extra]
    tr_y = np.concatenate([y[tr], [label for _, label in extra]])
    a_jury = light.build_pipeline().fit(tr_texts, tr_y)
    b_jury = fm.FraudEnsemble().fit(tr_texts, tr_y, fm.featurise(tr_texts), fm.template_groups(tr_texts))
    te_texts = [texts[i] for i in te]
    out = {"settings": SETTINGS, "training_fingerprint": fingerprint, "sets": {}}
    sets = out["sets"]
    sets["jury"] = counts(System(a_jury.predict_proba(te_texts)[:, 1]), full_system(b_jury, te_texts), y[te])

    # everything else: the exact files in the app
    hold = fm.load_real_holdout()
    bank = fm.load_bank_notifications_test()
    st = fm.load_kz_schemes_test()
    st = st[st["note"] != "ambiguous_friend"]
    fam = fm.load_family_test()
    fam = fam[fam["note"].isin(["family", "relative_scam"])]
    rat = fm.load_remote_access_test()
    rat = rat[rat["note"].isin(["remote_access", "game_bonus", "card_rental", "screen_share_ok", "it_support_ok",
                                "app_help_ok", "rent_ok", "job_ok"])]
    news = pd.read_csv(NEWS_PATH, dtype={"text": str})
    code = pd.read_csv(ROOT / "data" / "bank" / "code_sms_check.csv", dtype={"text": str})
    warn = pd.read_csv(ROOT / "data" / "schemes" / "warnings_check.csv", dtype={"text": str})
    for name, frame in (("sms", hold), ("bank", bank), ("kz_schemes", st), ("family", fam), ("remote_access", rat),
                        ("news", news), ("code_sms", code), ("warnings", warn[warn["label"] == 0])):
        sets[name] = counts(*systems(frame["text"]), frame["label"].astype(int))

    # Latin-letter copies (A has no step for them); jury copies with the jury models
    jury_frame = df.iloc[te].reset_index(drop=True)
    a_all, b_all, y_all = [], [], []
    for name, frame in (("jury", jury_frame), ("bank", bank), ("schemes", st), ("family", fam), ("remote_access", rat)):
        rows = copies(frame, name)
        lat, lab = [r[1] for r in rows], [r[2] for r in rows]
        if name == "jury":
            a, b = System(a_jury.predict_proba(lat)[:, 1]), full_system(b_jury, lat)
        else:
            a, b = systems(lat)
        a_all.append(a)
        b_all.append(b)
        y_all += lab
    pool = lambda parts: System(np.concatenate([s.p for s in parts]), np.concatenate([s.quiet for s in parts]))  # noqa: E731
    sets["latin"] = counts(pool(a_all), pool(b_all), y_all)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, r in sets.items():
        print(f"{name:14s} scams {r['scams']:4d}, ordinary {r['ordinary']:4d}")
        for s in SETTINGS:
            print("   " + f"{s:8s}", "  ".join(
                f"{k}: caught {r[s][k]['caught']:4d}, false alarms {r[s][k]['false_alarms']:3d}" for k in ("A", "B")))


if __name__ == "__main__":
    main()
