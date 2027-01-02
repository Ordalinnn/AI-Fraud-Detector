"""
Evaluates the production model on REAL collected messages (see README.md in
this folder for the collection protocol) and compares it with two simple
baselines on the same messages.

    python eval/real_world/evaluate_real.py eval/real_world/data/collected.csv
    python eval/real_world/evaluate_real.py a.csv b.csv --out-dir reports

Writes reports/real_world_eval.md and reports/real_world_eval.json:
  * overall, per-language, per-scam-category and per-channel precision /
    recall / F1 / false-alarm rate with bootstrap 95% CIs
  * confusion matrices
  * systems: the stacked ensemble the app uses ("final"); the best single
    model, chosen BEFORE seeing real data from the project's own held-out
    test (reports/jury_evaluation/results.json); a keyword-rule baseline
    (flag if any urgency/secret/threat/reward word - the same rule as
    fraud_eval.score_split's "baseline")
  * paired comparison final vs each baseline (bootstrap CI of the F1/recall
    difference, exact McNemar test)

Per-category numbers use "that category's scams + ALL legit messages", so
precision means "of the messages flagged in this comparison, how many were
scams of this category" and the false-alarm rate is shared by all categories.

Input columns (README.md): text, label (scam/legit or 1/0), language
(kk/ru/en/mixed), scam_category, channel, date_month. The older
data/real/team_real_messages_TEMPLATE.csv layout (label 1/0, scam_type,
date_collected) is accepted too.

Files whose name or `source` column says SYNTHETIC get a loud banner and are
written to *_SYNTHETIC.* so a test fixture can never pass for a real result.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from csv_input import read_table  # noqa: E402

# English slugs for the project's scam families
# (scripts/run_jury_evaluation.py FAMILY_RULES), plus "other".
CATEGORIES = {
    "bank_card": "Банк / карта / колл-центр банка",
    "delivery_gov_relative": "Доставка / госорганы / родственник в беде",
    "investment_crypto_job": "Инвестиции / крипта / работа",
    "tech_support": "Техподдержка / устройство",
    "romance": "Романтические / знакомства",
    "qr_fines_tolls": "QR-коды / штрафы / платные дороги",
    "accounts_sim_messengers": "Аккаунты / SIM / мессенджеры",
    "prizes_tax_inheritance": "Призы / налоги / наследство / лотереи",
    "brand_subscription": "Подделка брендов / подписки",
    "business_email_invoice": "Бизнес-почта / счета / зарплата",
    "rental_marketplace": "Аренда / маркетплейсы / покупки",
    "debt_court_utility_charity": "Долги / суды / коммуналка / благотворительность",
    "other": "Прочее / новый тип",
}
LANGUAGES = ("kk", "ru", "en", "mixed")
CHANNELS = ("sms", "telegram", "whatsapp", "call-transcript", "email", "other")
_LABELS = {"scam": 1, "fraud": 1, "1": 1, "legit": 0, "safe": 0, "ham": 0, "0": 0}
CONSENT = ("own", "yes", "public")  # own message / owner agreed / published official warning
SMALL_N = 30
DEFAULT_OUT = ROOT / "reports"
JURY_RESULTS = ROOT / "reports" / "jury_evaluation" / "results.json"
SINGLE_MODELS = ("lr", "rf", "gb", "tfidf", "char", "mlp")


# ------------------------------------------------------------------ input
def load_real_csv(paths) -> pd.DataFrame:
    """Reads and validates one or more collected CSVs; raises ValueError
    listing every bad row."""
    frames = []
    for p in [paths] if isinstance(paths, (str, Path)) else paths:
        table, delimiter = read_table(p)
        f = pd.read_csv(io.StringIO(table), sep=delimiter, dtype=str, keep_default_na=False)
        f["_file"] = Path(p).name
        # older data/real layout (also written by the "this is a mistake"
        # buttons): free-text scam_type, date as 2026-12-24 or 24.12.2026
        if "scam_category" not in f and "scam_type" in f:
            kind = f["scam_type"].str.strip().str.lower()
            f["scam_category"] = kind.where(kind.isin(list(CATEGORIES)), "other")
        if "date_month" not in f and "date_collected" in f:
            f["date_month"] = (f["date_collected"].str.strip()
                               .str.replace(r"^\d{1,2}\.(\d{2})\.(\d{4})$", r"\2-\1", regex=True).str.slice(0, 7))
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    if "text" not in df or "label" not in df:
        raise ValueError("need at least columns text,label")
    for col in ("language", "scam_category", "channel", "date_month", "source"):
        if col not in df:
            df[col] = ""
    df["text"] = df["text"].str.strip()
    df = df[df["text"] != ""].reset_index(drop=True)

    import fraud_eval as fe
    errors = []
    labels, langs, cats, chans = [], [], [], []
    for i, r in df.iterrows():
        lab = _LABELS.get(str(r["label"]).strip().lower())
        if lab is None:
            errors.append(f"row {i + 2}: label '{r['label']}' (use scam/legit)")
        lang = str(r["language"]).strip().lower() or fe.detect_language(r["text"])
        lang = "mixed" if lang == "other" else lang
        if lang not in LANGUAGES:
            errors.append(f"row {i + 2}: language '{lang}' (use {'/'.join(LANGUAGES)})")
        cat = str(r["scam_category"]).strip().lower()
        if lab == 1:
            cat = cat or "other"
            if cat not in CATEGORIES:
                errors.append(f"row {i + 2}: scam_category '{cat}' (use one of {', '.join(CATEGORIES)})")
        else:
            cat = ""
        chan = str(r["channel"]).strip().lower() or "other"
        if chan not in CHANNELS:
            errors.append(f"row {i + 2}: channel '{chan}' (use {'/'.join(CHANNELS)})")
        if "consent" in df and str(r["consent"]).strip().lower() not in CONSENT:
            errors.append(f"row {i + 2}: consent '{r['consent']}' (use {'/'.join(CONSENT)}; no consent = do not use)")
        if r["date_month"] and not re.fullmatch(r"\d{4}-\d{2}", str(r["date_month"]).strip()):
            errors.append(f"row {i + 2}: date_month '{r['date_month']}' (use YYYY-MM)")
        labels.append(lab)
        langs.append(lang)
        cats.append(cat)
        chans.append(chan)
    if errors:
        raise ValueError("invalid rows:\n  " + "\n  ".join(errors[:50]))
    df["label"], df["language"], df["scam_category"], df["channel"] = labels, langs, cats, chans
    dup = df["text"].duplicated()
    if dup.any():
        print(f"note: dropping {int(dup.sum())} duplicate text(s)")
        df = df[~dup].reset_index(drop=True)
    return df


def is_synthetic(df: pd.DataFrame, paths) -> bool:
    names = [str(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)]
    # bool(): pandas gives a numpy value here, and the JSON report cannot hold it
    return any("SYNTHETIC" in n.upper() for n in names) or bool(df["source"].str.upper().str.contains("SYNTHETIC").any())


# ----------------------------------------------------------------- models
def best_single_model(results_path: Path = JURY_RESULTS) -> str:
    """Single model with the best F1 on the project's own held-out jury test
    - fixed before any real message is seen, so the comparison is not tuned
    on the real data."""
    try:
        table = json.loads(Path(results_path).read_text(encoding="utf-8"))["section1_same_test"]["table"]
        return max((k for k in SINGLE_MODELS if k in table), key=lambda k: table[k]["f1"])
    except Exception:
        return "char"


def keyword_baseline(texts) -> np.ndarray:
    import fraud_model as fm
    f = fm.featurise(list(texts))
    hits = f["urgent_count"] + f["secret_count"] + f["threat_count"] + f["reward_count"]
    return (hits > 0).astype(float).to_numpy()


def production_scorer(allow_train: bool = True):
    """texts -> {system: probability}. Uses the app's prebuilt model when it
    matches today's training data and libraries; otherwise trains the same
    model (~1 min) unless allow_train is False."""
    import fraud_eval as fe
    import fraud_model as fm
    data = fe.load_dataset()
    extra = fm.extra_training_examples()
    texts = data["text"].tolist() + [t for t, _ in extra]
    y = data["label"].astype(int).tolist() + [int(l) for _, l in extra]
    loaded = fm.load_site_model(fm.training_fingerprint(texts, y))
    if loaded is not None:
        model, how = loaded[0], "prebuilt models/site_model.pkl.gz"
    elif allow_train:
        model, how = fm.FraudEnsemble().fit(texts, np.asarray(y)), "retrained (prebuilt file not usable)"
    else:
        raise RuntimeError("prebuilt site model not usable: " + str(fm.site_model_problem(fm.training_fingerprint(texts, y))))
    best = best_single_model()

    def score(batch):
        s = model.score(list(batch))
        return {"final": s["final"], f"single_{best}": s[best], "keyword_baseline": keyword_baseline(batch)}

    score.description = how
    return score


# ---------------------------------------------------------------- metrics
def _div(a, b):
    return float(a) / b if b else None


def binary_metrics(y, pred) -> dict:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    p, r = _div(tp, tp + fp), _div(tp, tp + fn)
    f1 = 2 * p * r / (p + r) if p is not None and r is not None and (p + r) else (0.0 if tp + fp + fn else None)
    return {"n": int(len(y)), "n_scam": int(y.sum()), "n_legit": int((y == 0).sum()),
            "confusion": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
            "precision": p, "recall": r, "f1": f1, "accuracy": _div(tp + tn, len(y)),
            "false_alarm_rate": _div(fp, fp + tn)}


METRICS = ("precision", "recall", "f1", "accuracy", "false_alarm_rate")


def bootstrap_ci(y, pred, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile bootstrap 95% CI for every metric (resampling messages)."""
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    rng = np.random.default_rng(seed)
    draws = {m: [] for m in METRICS}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        m = binary_metrics(y[idx], pred[idx])
        for k in METRICS:
            if m[k] is not None:
                draws[k].append(m[k])
    return {k: ([float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))] if len(v) >= n_boot // 2 else None)
            for k, v in draws.items()}


def paired_diff(y, pred_a, pred_b, metric: str, n_boot: int = 2000, seed: int = 0) -> dict:
    y, a, b = (np.asarray(x).astype(int) for x in (y, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        ma, mb = binary_metrics(y[idx], a[idx])[metric], binary_metrics(y[idx], b[idx])[metric]
        if ma is not None and mb is not None:
            diffs.append(ma - mb)
    point_a, point_b = binary_metrics(y, a)[metric], binary_metrics(y, b)[metric]
    return {"metric": metric,
            "diff": None if point_a is None or point_b is None else point_a - point_b,
            "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))] if diffs else None}


def mcnemar(y, pred_a, pred_b) -> dict:
    from scipy.stats import binomtest
    y, a, b = (np.asarray(x).astype(int) for x in (y, pred_a, pred_b))
    ca, cb = a == y, b == y
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p = 1.0 if n01 + n10 == 0 else float(binomtest(n01, n01 + n10, 0.5).pvalue)
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "p_value": p}


def _block(y, pred, n_boot, seed):
    m = binary_metrics(y, pred)
    m["ci95"] = bootstrap_ci(y, pred, n_boot, seed)
    m["small_sample"] = m["n"] < SMALL_N
    return m


def evaluate(df: pd.DataFrame, scores: dict, threshold: float = 0.5, n_boot: int = 2000, seed: int = 0) -> dict:
    """All numbers for the report. `scores`: system -> probability per row."""
    y = df["label"].to_numpy().astype(int)
    out = {"n": int(len(df)), "n_scam": int(y.sum()), "n_legit": int((y == 0).sum()), "threshold": threshold,
           "counts": {"language": df["language"].value_counts().to_dict(),
                      "scam_category": df.loc[df.label == 1, "scam_category"].value_counts().to_dict(),
                      "channel": df["channel"].value_counts().to_dict()},
           "systems": {}, "comparisons": {}}
    preds = {k: (np.asarray(v, dtype=float) >= threshold).astype(int) for k, v in scores.items()}
    legit = y == 0
    for k, pred in preds.items():
        sysres = {"overall": _block(y, pred, n_boot, seed), "per_language": {}, "per_category": {}, "per_channel": {}}
        for lang in LANGUAGES:
            m = (df["language"] == lang).to_numpy()
            if m.any():
                sysres["per_language"][lang] = _block(y[m], pred[m], n_boot, seed)
        for cat in sorted(set(df.loc[df.label == 1, "scam_category"])):
            m = ((df["scam_category"] == cat).to_numpy() & (y == 1)) | legit
            sysres["per_category"][cat] = _block(y[m], pred[m], n_boot, seed)
        for ch in CHANNELS:
            m = (df["channel"] == ch).to_numpy()
            if m.any():
                sysres["per_channel"][ch] = _block(y[m], pred[m], n_boot, seed)
        out["systems"][k] = sysres
    if "final" in preds:
        for k in preds:
            if k != "final":
                out["comparisons"][f"final_vs_{k}"] = {
                    "f1": paired_diff(y, preds["final"], preds[k], "f1", n_boot, seed),
                    "recall": paired_diff(y, preds["final"], preds[k], "recall", n_boot, seed),
                    "false_alarm_rate": paired_diff(y, preds["final"], preds[k], "false_alarm_rate", n_boot, seed),
                    "mcnemar": mcnemar(y, preds["final"], preds[k])}
    return out


# ----------------------------------------------------------------- report
def _f(x):
    return "n/a" if x is None else f"{x:.3f}"


def _ci(m, k):
    c = m["ci95"].get(k)
    return f"{_f(m[k])} [{_f(c[0])}, {_f(c[1])}]" if c else _f(m[k])


def _table(rows: dict, first: str) -> list[str]:
    lines = [f"| {first} | n (scam/legit) | precision | recall | F1 | false-alarm rate |", "|---|---|---|---|---|---|"]
    for name, m in rows.items():
        flag = " ⚠ small n" if m["small_sample"] else ""
        lines.append(f"| {name}{flag} | {m['n']} ({m['n_scam']}/{m['n_legit']}) | {_ci(m, 'precision')} | "
                     f"{_ci(m, 'recall')} | {_ci(m, 'f1')} | {_ci(m, 'false_alarm_rate')} |")
    return lines


def render_markdown(res: dict, meta: dict) -> str:
    L = []
    if meta["synthetic"]:
        L += ["# ⚠ SYNTHETIC TEST FIXTURE — NOT A REAL-WORLD RESULT ⚠", "",
              "These numbers come from invented test messages. Do not quote them anywhere.", ""]
    L += ["# Real-world evaluation", "",
          f"Input: {', '.join(meta['files'])} (sha256 {meta['sha256'][:12]}…), {res['n']} messages "
          f"({res['n_scam']} scam / {res['n_legit']} legit). Threshold {res['threshold']}. "
          f"Model: {meta['model']}. 95% CIs: percentile bootstrap over messages ({meta['n_boot']} resamples).", "",
          f"Best single model `{meta['best_single']}` was fixed beforehand from the project's own held-out test, "
          "not chosen on this data. Groups with fewer than 30 messages are marked ⚠: their CIs are wide.", ""]
    L += ["## Overall", ""] + _table({k: v["overall"] for k, v in res["systems"].items()}, "system") + [""]
    for k, v in res["systems"].items():
        c = v["overall"]["confusion"]
        L += [f"Confusion matrix `{k}`: TP={c['TP']} FP={c['FP']} FN={c['FN']} TN={c['TN']}", ""]
    for section, title, first in (("per_language", "By language", "language"),
                                  ("per_category", "By scam category (category's scams + all legit)", "category"),
                                  ("per_channel", "By channel", "channel")):
        L += [f"## {title}", ""]
        for k, v in res["systems"].items():
            L += [f"### `{k}`", ""] + _table(v[section], first) + [""]
    if res["comparisons"]:
        L += ["## Final ensemble vs baselines (paired, same messages)", "",
              "| comparison | ΔF1 [95% CI] | Δrecall [95% CI] | Δfalse-alarm [95% CI] | McNemar p |", "|---|---|---|---|---|"]
        for k, c in res["comparisons"].items():
            cells = [f"{_f(c[m]['diff'])} [{_f(c[m]['ci95'][0])}, {_f(c[m]['ci95'][1])}]" if c[m]["ci95"] else _f(c[m]["diff"])
                     for m in ("f1", "recall", "false_alarm_rate")]
            L.append(f"| {k} | " + " | ".join(cells) + f" | {c['mcnemar']['p_value']:.3g} |")
        L.append("")
    return "\n".join(L)


def write_reports(res: dict, meta: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "real_world_eval_SYNTHETIC" if meta["synthetic"] else "real_world_eval"
    md, js = out_dir / f"{stem}.md", out_dir / f"{stem}.json"
    md.write_text(render_markdown(res, meta), encoding="utf-8")
    js.write_text(json.dumps({"meta": meta, **res}, ensure_ascii=False, indent=1), encoding="utf-8")
    return md, js


def main(argv=None, scorer=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", type=Path)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-train", action="store_true", help="fail instead of retraining if the prebuilt model is stale")
    args = ap.parse_args(argv)
    df = load_real_csv(args.csv)
    scorer = scorer or production_scorer(allow_train=not args.no_train)
    res = evaluate(df, scorer(df["text"].tolist()), args.threshold, args.n_boot, args.seed)
    h = hashlib.sha256()
    for p in args.csv:
        h.update(Path(p).read_bytes())
    meta = {"files": [Path(p).name for p in args.csv], "sha256": h.hexdigest(), "synthetic": is_synthetic(df, args.csv),
            "model": getattr(scorer, "description", "injected scorer"), "best_single": best_single_model(),
            "n_boot": args.n_boot, "seed": args.seed}
    md, js = write_reports(res, meta, args.out_dir)
    print(f"wrote {md} and {js}" + ("  [SYNTHETIC]" if meta["synthetic"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
