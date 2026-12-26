"""The site loads its model from models/site_model.pkl.gz instead of
training it at every start (~30 s of four CPUs; Streamlit Cloud throttled
the app for it on 20.12.2026). scripts/export_extension_model.py builds the
file in the same run as the extension's model.

  1. the file fits today's training set, rule features, code and library
     versions - otherwise the site quietly trains instead and is slow again;
  2. it is the extension's model: it gives the golden numbers, which
     tests/test_extension_ensemble.py ties to a model trained right now;
  3. a file that doesn't fit - other training data, versions or code, a
     damaged file, a class outside the allowed list - is refused, and a
     refused class never runs.

The site itself, with and without the file, is checked by
tests/test_extension_ensemble.py::test_the_site_gives_the_extension_numbers.
"""
import collections
import gzip
import importlib.util
import io
import json
import pickle
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fraud_logic
import fraud_model as fm

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = json.loads((ROOT / "browser-extension" / "tests" / "ensemble_golden.json").read_text(encoding="utf-8"))
FP = GOLDEN["training_fingerprint"]
RERUN = "re-run: python scripts/export_extension_model.py"


def _training_set():
    spec = importlib.util.spec_from_file_location("export_extension_model", ROOT / "scripts" / "export_extension_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.training_set()


@pytest.fixture(scope="module")
def saved():
    return fm.read_site_model()


def test_the_file_fits_todays_training_set_code_and_libraries():
    texts, y = _training_set()
    fp = fm.training_fingerprint(texts, y)
    problem = fm.site_model_problem(fp)
    assert problem is None, f"{problem} - {RERUN}"
    assert fm.load_site_model(fp) is not None


def test_the_file_is_the_extensions_model(saved):
    header, body = saved
    assert header["training_fingerprint"] == FP, RERUN
    texts = GOLDEN["texts"]
    s = body["model"].score(texts, fm.featurise(texts))
    for k, want in GOLDEN["scores"].items():
        diff = float(np.max(np.abs(np.asarray(s[k]) - np.asarray(want))))
        assert diff < 1e-9, f"{k}: {diff} - {RERUN}"


def test_the_sidebar_numbers_belong_to_this_model(saved):
    _, body = saved
    texts, _ = _training_set()
    report, metrics = body["eval_report"], body["metrics"]
    assert report["n_examples"] == len(texts)
    assert report["n_test"] == 282  # the jury test (scripts/run_jury_evaluation.py)
    assert metrics[fm.MODEL_DISPLAY_NAMES["final"]] == report["ensemble"]["accuracy"]
    assert report["stacker_weights"] == {k: round(v, 3) for k, v in body["model"].weights.items()}
    assert len(body["probe"]["texts"]) >= 100


def test_wrong_training_set_features_or_versions_are_refused(monkeypatch):
    assert fm.load_site_model("0" * 16) is None
    assert "training set" in fm.site_model_problem("0" * 16)
    assert fm.load_site_model(FP, schema=("digit_count",)) is None
    monkeypatch.setattr(fm, "library_versions", lambda: {"scikit-learn": "0.0", "numpy": "0.0"})
    assert fm.load_site_model(FP) is None
    assert "built with" in fm.site_model_problem(FP)


def test_missing_or_damaged_files_are_refused(tmp_path):
    assert fm.load_site_model(FP, path=tmp_path / "missing.pkl.gz") is None
    (tmp_path / "junk.pkl.gz").write_bytes(b"not a gzip file")
    assert fm.load_site_model(FP, path=tmp_path / "junk.pkl.gz") is None
    raw = fm.SITE_MODEL_PATH.read_bytes()
    (tmp_path / "cut.pkl.gz").write_bytes(raw[: len(raw) // 2])
    assert fm.load_site_model(FP, path=tmp_path / "cut.pkl.gz") is None


@pytest.mark.parametrize("change", ["rule features", "text clean-up", "rule boost"])
def test_a_model_trained_before_a_code_change_is_refused(monkeypatch, change):
    """The header can't see a changed keyword list or text clean-up; the
    probe's scores can."""
    if change == "rule features":
        real = fm.featurise
        monkeypatch.setattr(fm, "featurise", lambda texts: real(texts) * 0)
    elif change == "text clean-up":
        monkeypatch.setattr(fm, "prepare_texts", lambda texts: [str(t)[::-1] for t in texts])
    else:
        monkeypatch.setattr(fm, "rule_boost", lambda feats: 0.0)
    assert fm.load_site_model(FP) is None
    assert "today's code" in fm.site_model_problem(FP)


def _calling_pickle(module: str, name: str, *args) -> bytes:
    """A pickle that calls module.name(*args) when loaded; args are strings
    or {} (protocol 2: GLOBAL, BINUNICODE / EMPTY_DICT, TUPLEn, REDUCE)."""
    pushed = b""
    for a in args:
        if isinstance(a, dict):
            pushed += b"}"
        else:
            enc = a.encode("utf-8")
            pushed += b"X" + struct.pack("<I", len(enc)) + enc
    tuple_op = {1: b"\x85", 2: b"\x86", 3: b"\x87"}[len(args)]
    return b"\x80\x02c" + module.encode() + b"\n" + name.encode() + b"\n" + pushed + tuple_op + b"R."


def _evil(module: str, name: str, marker: Path) -> bytes:
    python = f"open({str(marker)!r}, 'w').close()"
    if name == "exec":
        return _calling_pickle(module, name, python)
    if name == "runstring":
        return _calling_pickle(module, name, python, {})
    return _calling_pickle(module, name, f"touch {marker}")


EVIL = [
    ("os", "system"), ("posix", "system"), ("subprocess", "getoutput"), ("builtins", "exec"),
    # an allowed package is not enough: numpy.testing.runstring runs exec()
    ("numpy.testing", "runstring"),
]


def test_those_pickles_would_run_if_loaded_carelessly(tmp_path):
    """The test below is not vacuous: plain pickle.loads runs them."""
    for i, (module, name) in enumerate(EVIL[3:]):  # Python only, no shell needed
        marker = tmp_path / f"ran{i}"
        pickle.loads(_evil(module, name, marker))
        assert marker.exists(), (module, name)


@pytest.mark.parametrize("module,name", EVIL)
def test_a_class_outside_the_list_is_refused_without_running(tmp_path, saved, module, name):
    marker = tmp_path / "ran"
    evil = _evil(module, name, marker)
    header = pickle.dumps(saved[0], protocol=5)
    for i, raw in enumerate([evil, header + evil]):  # as the header, and after a valid header
        path = tmp_path / f"evil{i}.pkl.gz"
        path.write_bytes(gzip.compress(raw))
        with pytest.raises(pickle.UnpicklingError, match="not allowed"):
            fm.read_site_model(path)
        assert fm.load_site_model(FP, path=path) is None
        assert not marker.exists()


def test_saving_is_reproducible_and_checked(tmp_path, saved):
    _, body = saved
    args = (body["model"], body["metrics"], body["eval_report"], FP, body["probe"]["texts"][:40])
    a = fm.save_site_model(*args, path=tmp_path / "a.pkl.gz")
    b = fm.save_site_model(*args, path=tmp_path / "b.pkl.gz")
    assert a.read_bytes() == b.read_bytes()  # git sees no change when nothing changed
    assert fm.load_site_model(FP, path=a) is not None

    # a model holding a class the loader refuses is caught when saving,
    # not on the server
    _, other = fm.read_site_model()
    other["model"].extra = collections.OrderedDict()
    with pytest.raises(RuntimeError, match="does not load back"):
        fm.save_site_model(other["model"], other["metrics"], other["eval_report"], FP, ["x"],
                           path=tmp_path / "c.pkl.gz")


def test_the_list_holds_only_what_the_model_needs():
    """No spare entries in the allowed list for something to hide behind."""
    used = set()

    class Recorder(fm._SiteModelUnpickler):
        def find_class(self, module, name):
            used.add((module, name))
            return super().find_class(module, name)

    stream = io.BytesIO(gzip.decompress(fm.SITE_MODEL_PATH.read_bytes()))
    Recorder(stream).load()
    Recorder(stream).load()
    assert used == set(fm._SITE_MODEL_CLASSES)


def test_lr_contributions_add_up_to_the_models_own_score():
    """The specialists' table once multiplied raw values by weights meant for
    standardised ones (402.64 for the length of an ordinary message)."""
    model = fm.read_site_model()[1]["model"]
    text = "Здравствуйте, это служба безопасности банка. Срочно назовите код из SMS."
    features = fraud_logic.extract_features(text)[0]
    rows = fm.lr_contributions(model, features)
    assert [r[0] for r in rows] == list(model.base.columns_) and len(rows) == len(features)
    log_odds = sum(r[4] for r in rows) + model.base.models["lr"].named_steps["clf"].intercept_[0]
    prob = float(model.score([text], pd.DataFrame([features]))["lr"][0])
    assert 1 / (1 + np.exp(-log_odds)) == pytest.approx(prob, abs=1e-12)
    assert max(abs(r[4]) for r in rows) < 20
