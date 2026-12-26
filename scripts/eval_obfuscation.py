"""
How much do scammers' disguises hurt the detector, and how much of that does
text_normalize.py win back?

    python scripts/eval_obfuscation.py                     # about 2 minutes
    python scripts/eval_obfuscation.py --out-dir some/folder

Writes {results.json, REPORT_RU.md, chart.png} to
reports/obfuscation_<today>/ (or --out-dir). reports/obfuscation/ is the
dated snapshot of 12.10.2026 (5-model system, trained on the written
messages + real SMS only): don't write over it.

What is trained: the shipped recipe, exactly as fraud_model.train_site_model
trains its evaluation copy - the written messages outside the jury's 282 test
messages (group-aware split) + fm.extra_training_examples() (real SMS, bank,
Kazakhstan schemes, family), stacker folds grouped by template. NOT
models/site_model.pkl.gz: that file is trained on the 282 messages too.
leakage_check() measures how close the extra files come to the test.

Each scam message of the test set is then disguised in several ways a real
scammer uses, and we count how many the detector still catches - once with
the normalization step switched OFF (in training and in checking) and once
with it ON. Nothing else differs; the Latin-letter converter (translit.py,
added after October) is on both times.

Disguises (deterministic, seeded per message):
  homoglyph   half of the letters that have a twin in the other alphabet are
              swapped (Cyrillic "о" -> Latin "o", ...)
  digits      о/o -> 0 and а/a -> @ in a third of the places
  invisible   a zero-width space inside every word of 4+ letters
  spaced      two longer words spelled out letter by letter: "к о д ы"
  fullwidth   the whole message in fullwidth characters ("ＳＭＳ")
  combo       homoglyph + digits + invisible together
  leet        3 for з/e, 4 for ч/a, 1 for i/l, 6 for б - NOT handled by the
              normalization on purpose (too easy to break real numbers), so
              this row shows an honest remaining gap

Also checked: on the ORIGINAL (undisguised) test messages accuracy and false
alarms must not get worse, and on the real SMS hold-out the false alarm rate
must not get worse.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fraud_eval as fe  # noqa: E402
import fraud_logic  # noqa: E402
import fraud_model as fm  # noqa: E402
from text_normalize import CYR_TO_LAT, LAT_TO_CYR  # noqa: E402

# replaced by --out-dir in main(); reports/obfuscation/ is the October snapshot
OUT = ROOT / "reports" / f"obfuscation_{dt.date.today():%Y-%m-%d}"
OCTOBER = ROOT / "reports" / "obfuscation" / "results.json"
SYSTEMS = {"final": "Весь ансамбль", "char": "Одна модель: символьные n-граммы"}
ATTACK_NAMES = {
    "original": "Без маскировки",
    "homoglyph": "Латинские буквы вместо русских (o, a, c, p…)",
    "digits": "Цифры и символы вместо букв (0, @)",
    "invisible": "Невидимые символы внутри слов",
    "spaced": "Слова по буквам (к о д ы)",
    "fullwidth": "Полноширинные символы (Unicode)",
    "combo": "Всё вместе",
    "leet": "3/4/1/6 вместо букв (не исправляется)",
}


# ---------- disguises ----------

def _rng(text: str, salt: str) -> random.Random:
    return random.Random(f"{salt}|{text}")


def homoglyph(text, p=0.5, salt="h"):
    r = _rng(text, salt)
    out = []
    for c in text:
        if c in CYR_TO_LAT and r.random() < p:
            out.append(CYR_TO_LAT[c])
        elif c in LAT_TO_CYR and r.random() < p:
            out.append(LAT_TO_CYR[c])
        else:
            out.append(c)
    return "".join(out)


def digits(text, p=0.34, salt="d"):
    r = _rng(text, salt)
    out = []
    for c in text:
        if c in "оoОO" and r.random() < p:
            out.append("0")
        elif c in "аa" and r.random() < p:
            out.append("@")
        else:
            out.append(c)
    return "".join(out)


def invisible(text, salt="i"):
    r = _rng(text, salt)
    words = text.split(" ")
    out = []
    for w in words:
        if sum(ch.isalpha() for ch in w) >= 4:
            k = r.randint(1, len(w) - 1)
            w = w[:k] + "​" + w[k:]
        out.append(w)
    return " ".join(out)


def spaced(text, n=2, salt="s"):
    r = _rng(text, salt)
    words = text.split(" ")
    idx = [i for i, w in enumerate(words) if w.isalpha() and len(w) >= 4]
    for i in r.sample(idx, min(n, len(idx))):
        words[i] = " ".join(words[i])
    return " ".join(words)


def fullwidth(text):
    return "".join(chr(ord(c) + 0xFEE0) if 0x21 <= ord(c) <= 0x7E else ("　" if c == " " else c) for c in text)


LEET = {"з": "3", "З": "3", "e": "3", "E": "3", "ч": "4", "a": "4", "A": "4", "i": "1", "l": "1", "б": "6"}


def leet(text, p=0.5, salt="l"):
    r = _rng(text, salt)
    return "".join(LEET[c] if c in LEET and r.random() < p else c for c in text)


ATTACKS = {
    "original": lambda t: t,
    "homoglyph": homoglyph,
    "digits": digits,
    "invisible": invisible,
    "spaced": spaced,
    "fullwidth": fullwidth,
    "combo": lambda t: invisible(digits(homoglyph(t, p=0.3))),
    "leet": leet,
}


# ---------- evaluation ----------

def share(hits) -> dict:
    """k of n, the share and its 95% Wilson interval."""
    k, n = int(np.sum(hits)), int(len(hits))
    ci = binomtest(k, n).proportion_ci(method="wilson")
    return {"k": k, "n": n, "share": k / n, "wilson95": [float(ci.low), float(ci.high)]}


def leakage_check(texts, tr, te, extra_texts) -> dict:
    """Does a test message, or its template, come back through the extra
    training files? Exact matches after clean-up, the highest similarity
    (the measure and the 0.6 limit of fm.template_groups), and the template
    groups of all messages taken together."""
    def key(t):
        return " ".join(fraud_logic.prepare_text(t).lower().split())
    test_keys = {key(texts[i]) for i in te}
    everything = list(texts) + list(extra_texts)
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1).fit_transform(everything)
    sim = (X[te] @ X[len(texts):].T).toarray()
    a, b = np.unravel_index(sim.argmax(), sim.shape)
    joint = fm.template_groups(everything)
    linked = np.asarray(tr)[np.isin(joint[tr], joint[te])]
    return {"extra_equal_to_a_test_message": sum(key(t) in test_keys for t in extra_texts),
            "written_train_equal_to_a_test_message": sum(key(texts[i]) in test_keys for i in tr),
            "limit": fm.TEMPLATE_SIMILARITY,
            "max_similarity_extra_to_test": float(sim.max()),
            "closest_pair": {"test": texts[te[a]], "extra": extra_texts[b]},
            "extra_in_a_test_template_group": int(np.isin(joint[len(texts):], joint[te]).sum()),
            # The jury split groups the written messages alone. With the extra
            # files in the same TF-IDF the word weights shift a little, and
            # some written pairs just under the limit pass it.
            "written_train_linked_to_test_if_grouped_with_extras": [int(i) for i in linked]}


def run(normalize: bool, texts, y, tr, te, extra, holdout) -> dict:
    fraud_logic.NORMALIZE_INPUT = normalize
    try:
        T = [texts[i] for i in tr] + [t for t, _ in extra]
        Y = np.concatenate([y[tr], [int(label) for _, label in extra]])
        ens = fm.FraudEnsemble().fit(T, Y, fm.featurise(T), fm.template_groups(T))

        te_texts = [texts[i] for i in te]
        yt = y[te]
        fraud_texts = [t for t, l in zip(te_texts, yt) if l == 1]
        res, flags, latin = {}, {}, {}
        for name, attack in ATTACKS.items():
            disguised = [attack(t) for t in fraud_texts]
            plain = [fraud_logic.normalize_text(t) if normalize else t for t in disguised]
            latin[name] = sum(fraud_logic.prepare_text(t) != p for t, p in zip(disguised, plain))
            s = ens.score(te_texts if name == "original" else disguised)
            res[name] = {k: {} for k in SYSTEMS}
            for k in SYSTEMS:
                hit = s[k] >= 0.5
                if name == "original":
                    fp, safe = int((hit & (yt == 0)).sum()), int((yt == 0).sum())
                    res[name][k] = {"accuracy": float((hit == yt).mean()), "accuracy_ci": share(hit == yt),
                                    "false_alarm_rate": fp / safe, "false_alarms": share(hit[yt == 0]),
                                    "confusion": {"TN": safe - fp, "FP": fp, "FN": int((~hit & (yt == 1)).sum()),
                                                  "TP": int((hit & (yt == 1)).sum())}}
                    hit = hit[yt == 1]
                sh = share(hit)
                res[name][k] |= {"recall": sh["share"], "caught": sh["k"], "recall_wilson95": sh["wilson95"]}
                flags.setdefault(k, {})[name] = [int(h) for h in hit]
        sh = ens.score(holdout["text"].tolist())
        ham = holdout["label"].to_numpy() == 0
        res["real_holdout_false_alarms"] = {k: float((sh[k][ham] >= 0.5).mean()) for k in SYSTEMS}
        res["real_holdout_false_alarms_ci"] = {k: share(sh[k][ham] >= 0.5) for k in SYSTEMS}
        res["n_fraud_test"] = len(fraud_texts)
        res["n_real_legit"] = int(ham.sum())
        res["n_train"] = len(T)
        res["scams_changed_by_latin_converter"] = latin
        res["caught_flags"] = flags
        return res
    finally:
        fraud_logic.NORMALIZE_INPUT = True


def paired(before, after, groups, name="combo", system="final") -> dict:
    """The same disguised scams without and with the clean-up: exact McNemar
    test, and a bootstrap interval that resamples whole template groups."""
    b, a = (np.array(r["caught_flags"][system][name]) for r in (before, after))
    ones = np.ones(len(a), dtype=int)
    m = fe.mcnemar_exact(ones, a, b)
    d, lo, hi = fe.bootstrap_diff_ci(ones, a, b, "recall", groups=groups)
    return {"disguise": name, "system": system, "caught_only_with": m["a_only_right"],
            "caught_only_without": m["b_only_right"], "mcnemar_exact_p": m["p_value"],
            "recall_gain": float(d), "recall_gain_ci95_by_template_group": [float(lo), float(hi)],
            "n_template_groups": int(len(set(np.asarray(groups).tolist())))}


def chart(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [a for a in ATTACKS]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    yy = np.arange(len(names))[::-1]
    for when, shift, colour, ink, label in [("before", 0.2, "#cbd5e1", "#475569", "Без нормализации"),
                                            ("after", -0.2, "#0f766e", "#0f766e", "С нормализацией")]:
        r = [out[when][a]["final"] for a in names]
        v = np.array([x["recall"] for x in r]) * 100
        lo, hi = np.array([x["recall_wilson95"] for x in r]).T * 100
        ax.barh(yy + shift, v, height=0.38, color=colour, label=label,
                xerr=[v - lo, hi - v], error_kw={"ecolor": "#1e293b", "elinewidth": 0.8, "capsize": 2})
        for y_, x, h in zip(yy + shift, v, hi):
            ax.text(h + 1, y_, f"{x:.1f}%", va="center", fontsize=9, color=ink)
    ax.set_yticks(yy)
    ax.set_yticklabels([ATTACK_NAMES[a] for a in names], fontsize=9)
    ax.set_xlim(0, 110)
    ax.set_xlabel(f"Поймано мошеннических сообщений, % ({out['after']['n_fraud_test']} сообщений теста жюри;\nотрезки — 95 % интервал Уилсона)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.17), ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Замаскированные мошеннические сообщения: без нормализации и с ней", fontsize=11, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "chart.png", dpi=150)
    plt.close(fig)


def pct(x):
    return f"{x * 100:.1f}%"


def cell(r):
    return f"{pct(r['recall'])} ({r['caught']}; {r['recall_wilson95'][0] * 100:.1f}–{r['recall_wilson95'][1] * 100:.1f})"


def counted(s):
    return f"{pct(s['share'])} ({s['k']} из {s['n']}; {s['wilson95'][0] * 100:.1f}–{s['wilson95'][1] * 100:.1f})"


def report(out):
    b, a, leak, test = out["before"], out["after"], out["leakage_check"], out["combo_paired_test"]
    o_b, o_a = b["original"]["final"], a["original"]["final"]
    n = a["n_fraud_test"]
    old = json.loads(OCTOBER.read_text(encoding="utf-8"))
    rows = "\n".join(f"| {ATTACK_NAMES[k]} | {cell(b[k]['final'])} | **{cell(a[k]['final'])}** "
                     f"| {pct(old['before'][k]['final']['recall'])} → {pct(old['after'][k]['final']['recall'])} |"
                     for k in ATTACKS)
    char = "\n".join(f"| {ATTACK_NAMES[k]} | {pct(b[k]['char']['recall'])} | {pct(a[k]['char']['recall'])} |" for k in ATTACKS)
    c, sens = o_a["confusion"], out.get("sensitivity_without_linked_messages")
    linked = len(leak["written_train_linked_to_test_if_grouped_with_extras"])
    sens_md = "" if not sens else f"""
- {linked} написанных вручную обучающих сообщений при общей группировке вместе с дополнительными файлами попадают в одну группу с тестовыми (веса слов немного сдвигаются). В разделении жюри они остаются в обучении, поэтому мы обучили обе системы ещё раз без них: «всё вместе» {pct(sens['before']['combo']['final']['recall'])} → {pct(sens['after']['combo']['final']['recall'])}, точность на исходных 282 сообщениях {pct(sens['after']['original']['final']['accuracy'])}."""
    md = f"""# Маскировка текста: измерение для модели, которая стоит на сайте

Повтор проверки от 12.10.2026 (`reports/obfuscation/`): тогда в системе было 5 моделей и меньше обучающих данных. Здесь — рецепт, который работает на сайте сейчас: 6 моделей + стекер и все дополнительные обучающие файлы.

**Как проверяли.** Те же 282 сообщения теста жюри, то же разделение по шаблонам, те же маскировки с теми же seed. Систему обучили дважды на одних и тех же {a['n_train']} сообщениях: без нормализации текста и с ней (в обучении и в проверке). Больше ничего не отличается. Файл `models/site_model.pkl.gz` не использовали: он обучен и на тестовых сообщениях.

## Сколько из {n} мошеннических сообщений поймано

В скобках: число сообщений; 95 % интервал Уилсона.

| Маскировка | Без нормализации | С нормализацией | Октябрь, 5 моделей |
|---|---|---|---|
{rows}

![](chart.png)

**«Всё вместе», парная проверка.** Только с нормализацией поймано {test['caught_only_with']}, только без неё — {test['caught_only_without']} (точный тест Мак-Немара, p = {test['mcnemar_exact_p']:.2g}). Разница {test['recall_gain'] * 100:+.1f} п. п., 95 % интервал по группам шаблонов {test['recall_gain_ci95_by_template_group'][0] * 100:.1f}…{test['recall_gain_ci95_by_template_group'][1] * 100:.1f}.

## Обычные сообщения

| | Без нормализации | С нормализацией |
|---|---|---|
| Точность на исходных 282 сообщениях | {counted(o_b['accuracy_ci'])} | {counted(o_a['accuracy_ci'])} |
| Ложные тревоги на обычных сообщениях теста | {counted(o_b['false_alarms'])} | {counted(o_a['false_alarms'])} |
| Ложные тревоги на реальных обычных SMS | {counted(b['real_holdout_false_alarms_ci']['final'])} | {counted(a['real_holdout_false_alarms_ci']['final'])} |

С нормализацией на исходных сообщениях: TN {c['TN']}, FP {c['FP']}, FN {c['FN']}, TP {c['TP']}.

## Нет ли утечки теста в обучение

- Дополнительных обучающих сообщений, совпадающих с тестовым: {leak['extra_equal_to_a_test_message']}. Самое близкое сходство {leak['max_similarity_extra_to_test']:.2f} при границе одного шаблона {leak['limit']}. В группах шаблонов теста дополнительных сообщений: {leak['extra_in_a_test_template_group']}.{sens_md}

## Одна модель (символьные n-граммы), без ансамбля

| Маскировка | Без нормализации | С нормализацией |
|---|---|---|
{char}

## Ограничения

- Маскировали **наши же** сообщения программой. Настоящие мошенники могут маскировать иначе.
- Цифры 3/4/1/6 вместо букв нормализация не исправляет специально: иначе она ломала бы настоящие суммы и коды.
- Интервалы Уилсона считают сообщения независимыми, а среди {n} есть похожие ({test['n_template_groups']} групп шаблонов), поэтому настоящая неопределённость немного больше.
- Перевод латиницы в кириллицу (`translit.py`, появился после октября) включён в обоих вариантах. Без нормализации он меняет {b['scams_changed_by_latin_converter']['combo']} из {n} сообщений с маскировкой «всё вместе» и {b['scams_changed_by_latin_converter']['homoglyph']} с латинскими буквами.

Перезапуск: `python scripts/eval_obfuscation.py --out-dir папка` (около {max(1, round(out['runtime_seconds'] / 60))} мин).
"""
    (OUT / "REPORT_RU.md").write_text(md, encoding="utf-8")


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT, help="default: reports/obfuscation_<today>/")
    OUT = ap.parse_args().out_dir
    if OUT.resolve() == OCTOBER.parent.resolve():
        ap.error("reports/obfuscation/ is the October snapshot; choose another folder")
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = fe.load_dataset()
    texts, y = df["text"].tolist(), df["label"].to_numpy()
    groups = fm.template_groups(texts)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=fm.EVAL_TEST_SIZE, random_state=fm.MODEL_RANDOM_STATE)
                  .split(np.zeros((len(texts), 1)), y, groups))
    extra, holdout = fm.extra_training_examples(), fm.load_real_holdout()
    fraud_groups = groups[te][y[te] == 1]

    def both(train_idx):
        return {when: run(on, texts, y, train_idx, te, extra, holdout)
                for when, on in (("before", False), ("after", True))}

    leak = leakage_check(texts, tr, te, [t for t, _ in extra])
    if leak["extra_equal_to_a_test_message"] or leak["extra_in_a_test_template_group"]:
        raise SystemExit(f"the extra training files contain test messages or their templates: {leak}")
    out = both(tr)
    out["combo_paired_test"] = paired(out["before"], out["after"], fraud_groups)
    out["leakage_check"] = leak
    linked = leak["written_train_linked_to_test_if_grouped_with_extras"]
    if linked:
        sens = both(np.setdiff1d(tr, linked))
        for r in sens.values():
            r.pop("caught_flags")
        out["sensitivity_without_linked_messages"] = sens
    out["recipe"] = {"date": f"{dt.date.today():%Y-%m-%d}", "models": list(fm.BASE_MODELS), "n_test": int(len(te)),
                     "n_written_train": int(len(tr)), "n_extra_train": len(extra), "threshold": 0.5,
                     "split_seed": fm.MODEL_RANDOM_STATE, "library_versions": fm.library_versions(),
                     "note": "fraud_model.train_site_model's evaluation recipe; models/site_model.pkl.gz is not used"}
    out["runtime_seconds"] = round(time.time() - t0, 1)
    (OUT / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    chart(out)
    report(out)
    for name in ATTACKS:
        print(f"{name:10s} final {cell(out['before'][name]['final'])} -> {cell(out['after'][name]['final'])}"
              f" | char {out['before'][name]['char']['recall']:.3f} -> {out['after'][name]['char']['recall']:.3f}")
    for when in ("before", "after"):
        r = out[when]
        print(when, r["original"]["final"]["confusion"], "acc", round(r["original"]["final"]["accuracy"], 4),
              "holdout FA", r["real_holdout_false_alarms_ci"]["final"], "latin", r["scams_changed_by_latin_converter"])
    print("combo", out["combo_paired_test"])
    print("leakage", leak)
    if linked:
        print("without linked:", {w: {k: sens[w][k]["final"]["recall"] for k in ATTACKS} | {"conf": sens[w]["original"]["final"]["confusion"]}
                                  for w in sens})
    print("seconds", out["runtime_seconds"])


if __name__ == "__main__":
    main()
