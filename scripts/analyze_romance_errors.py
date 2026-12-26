"""
How well are romance scams caught when that scam type was never in training?

    python scripts/analyze_romance_errors.py      # ~3-5 min, writes reports/romance_error_analysis.json

Two recalls for the romance family on the project's 1,398 hand-written messages:
  * unseen-type (leave-one-family-out, as in run_jury_evaluation.py section 2b):
    no romance message, nor anything from its template groups, in training
  * in-distribution (group 5-fold CV over all messages): other romance
    templates ARE in training, the message's own template group is not
plus the rule-feature profile of romance vs other scams vs legit messages.
Nothing is tuned; no model file is changed.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import fraud_eval as fe  # noqa: E402
import fraud_model as fm  # noqa: E402

spec = importlib.util.spec_from_file_location("rje", ROOT / "scripts" / "run_jury_evaluation.py")
rje = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rje)
ROMANCE = "Романтические / знакомства"
KEYS = ["urgent_count", "secret_count", "threat_count", "reward_count"]


def main():
    df = fe.load_dataset()
    texts, y = df["text"].tolist(), df["label"].to_numpy().astype(int)
    feats, groups = fm.featurise(texts), fm.template_groups(texts)
    fam = df["category"].map(rje.scam_family).to_numpy()
    rom = np.where((fam == ROMANCE) & (y == 1))[0]  # scams only (28 label-0 rows carry the tag)

    # unseen-type: same split as run_jury_evaluation.section2 (2b)
    test_mask = np.isin(groups, list(set(groups[rom].tolist())))
    tr = np.where(~test_mask)[0]
    ens = fm.FraudEnsemble().fit([texts[i] for i in tr], y[tr], feats.iloc[tr], groups[tr])
    s_lofo = ens.score([texts[i] for i in rom], feats.iloc[rom])
    # in-distribution: group 5-fold CV over everything
    oof = np.zeros(len(texts))
    for a, b in GroupKFold(n_splits=5).split(feats, y, groups):
        e = fm.FraudEnsemble().fit([texts[i] for i in a], y[a], feats.iloc[a], groups[a])
        oof[b] = e.score([texts[i] for i in b], feats.iloc[b])["final"]

    kw = (feats[KEYS].sum(axis=1) > 0).to_numpy()
    num = feats.select_dtypes("number")
    other_fraud = (y == 1) & (fam != ROMANCE)
    profile = {c: {"romance": float(num[c].iloc[rom].mean()), "other_scams": float(num[c][other_fraud].mean()),
                   "legit": float(num[c][y == 0].mean())} for c in num.columns}
    caught = s_lofo["final"] >= 0.5
    out = {
        "n_romance": int(len(rom)), "n_train_unseen_split": int(len(tr)),
        "romance_by_language": df["language"].iloc[rom].value_counts().to_dict(),
        "recall_unseen_type": {k: float(np.mean(s_lofo[k] >= 0.5)) for k in ["final", "char", "tfidf", "lr", "rf", "gb", "mlp"]},
        "recall_in_distribution_cv_final": float(np.mean(oof[rom] >= 0.5)),
        "recall_in_distribution_cv_final_other_scams": float(np.mean(oof[other_fraud] >= 0.5)),
        "false_alarm_rate_cv_final": float(np.mean(oof[y == 0] >= 0.5)),
        "unseen_recall_by_language": {l: float(np.mean(caught[(df["language"].iloc[rom] == l).to_numpy()]))
                                      for l in df["language"].iloc[rom].unique()},
        "keyword_hit_rate": {"romance": float(kw[rom].mean()), "other_scams": float(kw[other_fraud].mean()),
                             "legit": float(kw[y == 0].mean())},
        "keyword_hit_rate_romance_missed_vs_caught": [float(kw[rom][~caught].mean()) if (~caught).any() else None,
                                                      float(kw[rom][caught].mean()) if caught.any() else None],
        "feature_profile": profile,
        "missed_examples": [texts[i][:110] for i in rom[~caught][:6]],
        "median_risk_missed_unseen": float(np.median(s_lofo["final"][~caught])) if (~caught).any() else None,
    }
    (ROOT / "reports" / "romance_error_analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    top = sorted(profile, key=lambda c: -abs(profile[c]["romance"] - profile[c]["other_scams"]))[:8]
    print(json.dumps({k: v for k, v in out.items() if k != "feature_profile"}, ensure_ascii=False, indent=1))
    print("largest feature gaps romance vs other scams:", {c: {k: round(v, 3) for k, v in profile[c].items()} for c in top})


if __name__ == "__main__":
    main()
