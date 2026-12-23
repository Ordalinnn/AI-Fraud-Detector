"""The Kazakhstan-schemes data (data/schemes/, scripts/make_kz_schemes.py)."""
import csv
import importlib.util
from pathlib import Path

import pandas as pd

import fraud_logic
import fraud_model as fm

ROOT = Path(__file__).resolve().parent.parent


def _generator():
    spec = importlib.util.spec_from_file_location("mk_schemes", ROOT / "scripts" / "make_kz_schemes.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    return mk


def test_training_file_is_reproducible_and_loaded():
    rows = _generator().build()
    with open(fm.SCHEMES_TRAIN_PATH, encoding="utf-8") as f:
        saved = list(csv.DictReader(f))
    assert [r["text"] for r in rows] == [r["text"] for r in saved], "re-run scripts/make_kz_schemes.py"
    loaded = fm.load_kz_schemes()
    assert len(loaded) == len(rows) and {l for _, l in loaded} == {0, 1}
    assert {r["language"] for r in rows} == {"ru", "kz"}


def test_schemes_are_part_of_training():
    extra = {t for t, _ in fm.extra_training_examples()}
    assert {t for t, _ in fm.load_kz_schemes()} <= extra


def test_test_set_is_separate_from_training():
    train = {t for t, _ in fm.load_kz_schemes()}
    test = fm.load_kz_schemes_test()
    assert not train & set(test["text"])
    assert set(test["label"]) == {0, 1} and set(test["language"]) == {"ru", "kz"}


def test_no_test_message_is_a_near_copy_of_a_template():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    train = [t for t, _ in fm.load_kz_schemes()]
    test = fm.load_kz_schemes_test()["text"].tolist()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(train + test)
    sim = cosine_similarity(vec.transform(test), vec.transform(train)).max(axis=1)
    assert sim.max() < fm.TEMPLATE_SIMILARITY


def test_code_guard_never_lets_a_scheme_scam_through():
    # the one-time-code cap must not apply to any scam in the new files
    for frame in (pd.DataFrame(fm.load_kz_schemes(), columns=["text", "label"]), fm.load_kz_schemes_test()):
        for text in frame.loc[frame["label"] == 1, "text"]:
            assert not fraud_logic.is_code_notification(text), text


def test_no_template_is_a_near_copy_of_a_written_example():
    # the jury's test is drawn from app.py's `data`; a training-only file must
    # not smuggle in a near-copy of any of those messages
    import fraud_eval as fe
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    written = fe.load_dataset()["text"].tolist()
    train = [t for t, _ in fm.load_kz_schemes()]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(written + train)
    assert cosine_similarity(vec.transform(train), vec.transform(written)).max() < fm.TEMPLATE_SIMILARITY
