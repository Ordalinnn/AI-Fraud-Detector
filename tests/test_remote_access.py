"""The remote-access and card-rental data (data/schemes/remote_access_*,
scripts/make_remote_access_messages.py). The training file is NOT used by
the live model (reports/remote_access/REPORT_RU.md); these tests keep it
and its test set clean for the next attempt."""
import csv
import importlib.util
from pathlib import Path

import pandas as pd

import fraud_logic
import fraud_model as fm

ROOT = Path(__file__).resolve().parent.parent


def _generator():
    spec = importlib.util.spec_from_file_location("mk_remote", ROOT / "scripts" / "make_remote_access_messages.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    return mk


def _vectorizer(texts):
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(texts)


def _max_similarity(a, b):
    from sklearn.metrics.pairwise import cosine_similarity
    vec = _vectorizer(list(a) + list(b))
    return cosine_similarity(vec.transform(a), vec.transform(b)).max()


def test_training_file_is_reproducible_and_loaded():
    rows = _generator().build()
    with open(fm.REMOTE_ACCESS_TRAIN_PATH, encoding="utf-8") as f:
        saved = list(csv.DictReader(f))
    assert [r["text"] for r in rows] == [r["text"] for r in saved], "re-run scripts/make_remote_access_messages.py"
    loaded = fm.load_remote_access()
    assert len(loaded) == len(rows) and {l for _, l in loaded} == {0, 1}
    assert {r["language"] for r in rows} == {"ru", "kz"}


def test_remote_access_messages_are_not_in_training_yet():
    # with them the model caught fewer scam messages quoted in Kazakhstan
    # news; adding them needs a new comparison (scripts/eval_remote_access.py)
    extra = {t for t, _ in fm.extra_training_examples()}
    assert not {t for t, _ in fm.load_remote_access()} & extra


def test_test_set_is_separate_from_training():
    train = {t for t, _ in fm.load_remote_access()}
    test = fm.load_remote_access_test()
    assert not train & set(test["text"])
    assert not {t for t, _ in fm.extra_training_examples()} & set(test["text"])
    assert set(test["label"]) == {0, 1} and set(test["language"]) == {"ru", "kz"}
    # the one real text: an ad quoted by the Astana police (NUR.KZ, 27.07.2025)
    assert test.loc[test["note"] == "news_quote", "text"].tolist() == ["Возьму в аренду карту за 50 000 тенге"]


def test_no_test_message_is_a_near_copy_of_a_template():
    train = [t for t, _ in fm.load_remote_access()]
    test = fm.load_remote_access_test()["text"].tolist()
    assert _max_similarity(test, train) < fm.TEMPLATE_SIMILARITY


def test_no_template_is_a_near_copy_of_another_test_message():
    # the other evaluation files must stay unseen too
    train = [t for t, _ in fm.load_remote_access()]
    others = (fm.load_kz_schemes_test()["text"].tolist()
              + pd.read_csv(ROOT / "data" / "schemes" / "news_kz_test.csv", dtype={"text": str})["text"].tolist()
              + fm.load_bank_notifications_test()["text"].tolist()
              + fm.load_family_test()["text"].tolist()
              + pd.read_csv(ROOT / "data" / "schemes" / "warnings_check.csv", dtype={"text": str})["text"].tolist())
    assert _max_similarity(others, train) < fm.TEMPLATE_SIMILARITY


def test_no_template_is_a_near_copy_of_a_written_example():
    # the jury's test is drawn from app.py's `data`
    import fraud_eval as fe
    written = fe.load_dataset()["text"].tolist()
    train = [t for t, _ in fm.load_remote_access()]
    assert _max_similarity(train, written) < fm.TEMPLATE_SIMILARITY


def test_code_guard_never_lets_a_remote_access_scam_through():
    # the one-time-code cap must not apply to any scam in the new files
    for frame in (pd.DataFrame(fm.load_remote_access(), columns=["text", "label"]), fm.load_remote_access_test()):
        for text in frame.loc[frame["label"] == 1, "text"]:
            assert not fraud_logic.is_code_notification(text), text


def test_genuine_look_alikes_carry_no_warning_note():
    # "покажи экран с отчётом" from a colleague must not be told it reads
    # like a police warning; the test's own warnings are the exception
    train = pd.DataFrame(fm.load_remote_access(), columns=["text", "label"])
    test = fm.load_remote_access_test()
    test = test[test["note"] != "warning"]
    for frame in (train, test):
        for text in frame.loc[frame["label"] == 0, "text"]:
            assert not fraud_logic.has_warning_language(text), text
