"""The family-messages data (data/family/, scripts/make_family_messages.py)."""
import csv
import importlib.util
from pathlib import Path

import pandas as pd

import fraud_logic
import fraud_model as fm

ROOT = Path(__file__).resolve().parent.parent


def _generator():
    spec = importlib.util.spec_from_file_location("mk_family", ROOT / "scripts" / "make_family_messages.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    return mk


def test_training_file_is_reproducible_and_loaded():
    rows = _generator().build()
    with open(fm.FAMILY_TRAIN_PATH, encoding="utf-8") as f:
        saved = list(csv.DictReader(f))
    assert [r["text"] for r in rows] == [r["text"] for r in saved], "re-run scripts/make_family_messages.py"
    loaded = fm.load_family_messages()
    assert len(loaded) == len(rows) and {l for _, l in loaded} == {0, 1}
    assert {r["language"] for r in rows} == {"ru", "kz"}


def test_family_messages_are_part_of_training():
    extra = {t for t, _ in fm.extra_training_examples()}
    assert {t for t, _ in fm.load_family_messages()} <= extra


def test_test_set_is_separate_from_training():
    train = {t for t, _ in fm.load_family_messages()}
    test = fm.load_family_test()
    assert not train & set(test["text"])
    assert set(test["label"]) == {0, 1} and set(test["language"]) == {"ru", "kz"}
    # the message that started this: a child's ordinary text to their mother
    assert "Мама, привет! Я сегодня задержусь на тренировке, приду к восьми. Купи, пожалуйста, хлеб." in set(
        test.loc[test["label"] == 0, "text"])


def test_no_test_message_is_a_near_copy_of_a_template():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    train = [t for t, _ in fm.load_family_messages()]
    test = fm.load_family_test()["text"].tolist()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(train + test)
    sim = cosine_similarity(vec.transform(test), vec.transform(train)).max(axis=1)
    assert sim.max() < fm.TEMPLATE_SIMILARITY


def test_no_template_is_a_near_copy_of_another_test_message():
    # the other evaluation files must stay unseen too
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    train = [t for t, _ in fm.load_family_messages()]
    others = (fm.load_kz_schemes_test()["text"].tolist()
              + pd.read_csv(ROOT / "data" / "schemes" / "news_kz_test.csv", dtype={"text": str})["text"].tolist()
              + fm.load_bank_notifications_test()["text"].tolist()
              + pd.read_csv(ROOT / "data" / "schemes" / "warnings_check.csv", dtype={"text": str})["text"].tolist())
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(train + others)
    assert cosine_similarity(vec.transform(others), vec.transform(train)).max() < fm.TEMPLATE_SIMILARITY


def test_code_guard_never_lets_a_family_scam_through():
    # the one-time-code cap must not apply to any scam in the new files
    for frame in (pd.DataFrame(fm.load_family_messages(), columns=["text", "label"]), fm.load_family_test()):
        for text in frame.loc[frame["label"] == 1, "text"]:
            assert not fraud_logic.is_code_notification(text), text


def test_genuine_family_messages_carry_no_warning_note():
    # an ordinary "купи хлеба" must not be told it reads like a police warning
    for frame in (pd.DataFrame(fm.load_family_messages(), columns=["text", "label"]), fm.load_family_test()):
        for text in frame.loc[frame["label"] == 0, "text"]:
            assert not fraud_logic.has_warning_language(text), text


def test_no_template_is_a_near_copy_of_a_written_example():
    # the jury's test is drawn from app.py's `data`; a training-only file must
    # not smuggle in a near-copy of any of those messages
    import fraud_eval as fe
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    written = fe.load_dataset()["text"].tolist()
    train = [t for t, _ in fm.load_family_messages()]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(written + train)
    assert cosine_similarity(vec.transform(train), vec.transform(written)).max() < fm.TEMPLATE_SIMILARITY
