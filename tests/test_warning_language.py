"""
fraud_logic.has_warning_language() - the check behind the "this reads like
an anti-fraud warning" note (reports/warnings/REPORT_RU.md).

It makes no verdict: genuine police / bank / school warnings and scams that
open like them both match, the note tells the reader how to tell them apart
and the score stays as it is. So the tests check that it finds warnings,
that it stays quiet on ordinary messages, and that the browser extension's
port gives the same answers.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fraud_eval as fe  # noqa: E402
import fraud_model as fm  # noqa: E402
from fraud_logic import has_warning_language  # noqa: E402

WARNINGS = ROOT / "data" / "schemes" / "warnings_check.csv"

# Rows of warnings_check.csv the check does NOT match. The same list is in
# browser-extension/tests/detector.test.js, so the two ports cannot drift.
ROWS_WITHOUT_NOTE = [8, 9, 10, 11, 26, 40, 43, 50, 54, 60, 63, 74, 99]


def test_finds_warnings_in_three_languages():
    for text in [
        "МВД РК предупреждает: сотрудники банков и полиции никогда не просят назвать SMS-код "
        "или перевести деньги на «безопасный счёт». Будьте бдительны!",
        "Kaspi.kz предупреждает: мы не звоним с просьбой назвать код. Если вам звонят — это мошенники",
        "ҚР ІІМ ескертеді: банк қызметкерлері ешқашан SMS-кодты сұрамайды. Алаяқтардан сақ болыңыз!",
        "Уважаемые родители! Участились случаи мошенничества: просят проголосовать за ребёнка по ссылке. "
        "Не переходите по таким ссылкам. Классный руководитель",
        "Warning: scammers are calling on behalf of Kaspi. Never share your SMS code with anyone.",
    ]:
        assert has_warning_language(text), text


def test_needs_both_fraud_named_and_advice():
    assert not has_warning_language("Никому не сообщайте пароль")              # no fraud named
    assert not has_warning_language("Мошенники украли у соседа 200 тысяч")     # no advice
    assert not has_warning_language("Привет, как дела? Встретимся завтра")
    assert not has_warning_language("")
    assert not has_warning_language(None)


def test_sees_through_disguised_letters():
    # "мошенники" with a Latin "o" - normalised like the models' input
    assert has_warning_language("Осторожно, мoшенники! Никому не сообщайте код")


def test_check_file_is_balanced_and_unseen_by_training():
    w = pd.read_csv(WARNINGS, dtype={"text": str})
    assert (w["label"] == 0).sum() == 58 and (w["label"] == 1).sum() == 58
    assert w["text"].is_unique
    assert set(w["language"]) == {"ru", "kz", "en"}
    training = set(fe.load_dataset()["text"]) | {t for t, _ in fm.extra_training_examples()}
    assert not training & set(w["text"]), "a check message is in the training data"


def test_rows_without_note_are_pinned():
    w = pd.read_csv(WARNINGS, dtype={"text": str})
    missing = [i for i, t in enumerate(w["text"]) if not has_warning_language(t)]
    assert missing == ROWS_WITHOUT_NOTE
    genuine = w[w["label"] == 0]
    assert sum(map(has_warning_language, genuine["text"])) >= 54


def test_note_is_rare_on_ordinary_messages():
    df = fe.load_dataset()
    hold = fm.load_real_holdout()
    sets = {
        "app_written": df["text"].tolist(),
        "extras": [t for t, _ in fm.extra_training_examples()],
        "bank_test": fm.load_bank_notifications_test()["text"].tolist(),
        "kz_schemes_test": fm.load_kz_schemes_test()["text"].tolist(),
        "uci_holdout": hold["text"].tolist(),
    }
    for name, texts in sets.items():
        hits = [t for t in texts if has_warning_language(t)]
        assert len(hits) <= 0.01 * len(texts), (name, hits[:5])
