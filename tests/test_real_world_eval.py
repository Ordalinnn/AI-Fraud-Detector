"""Tests for eval/real_world/ (anonymiser + evaluation harness) and the
offline self-check's network guard.

Every message used here is SYNTHETIC (tests/fixtures/real_world_SYNTHETIC.csv
and the strings below were invented for these tests) - none is a real
collected message, and no number produced here is a real-world result."""
import csv
import importlib.util
import json
import os
import re
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "real_world_SYNTHETIC.csv"
sys.path.insert(0, str(ROOT / "eval" / "real_world"))

import anonymize  # noqa: E402
import evaluate_real as ev  # noqa: E402


# ---------------------------------------------------------------- anonymiser
@pytest.mark.parametrize("phone", ["+7 701 123 45 67", "8 (701) 123-45-67", "87011234567", "+77011234567",
                                   "8-777-000-11-22", "+7(727)2501234", "+44 20 7946 0958"])
def test_phone_numbers_are_masked(phone):
    out = anonymize.anonymize_text(f"Позвоните {phone} срочно")
    assert out == "Позвоните [PHONE] срочно"


def test_cards_iin_iban_email_masked():
    out = anonymize.anonymize_text(
        "Карта 4400 4301 2345 6789, ИИН 990101300123, счёт KZ86 125K ZT50 0410 0100, почта ivan.p@example.com")
    assert out == "Карта [CARD], ИИН [IIN], счёт [ACCOUNT], почта [EMAIL]"


def test_masked_card_and_short_codes():
    assert anonymize.anonymize_text("карта 4400 43** **** 1234") == "карта [CARD]"
    # short codes and amounts stay: the model needs them
    assert anonymize.anonymize_text("Код 4821. Перевод 15 000 ₸, звоните 1414") == "Код 4821. Перевод 15 000 ₸, звоните 1414"


def test_url_domain_kept_path_dropped():
    out = anonymize.anonymize_text("Получите бонус: https://kaspi-bonus.xyz/claim?id=77011234567&u=ivan и www.halyk-help.top/login")
    assert "https://kaspi-bonus.xyz/[PATH]" in out
    assert "www.halyk-help.top/[PATH]" in out
    assert "7701" not in out and "ivan" not in out


def test_names_after_greetings_and_transfer_style():
    assert anonymize.anonymize_text("Здравствуйте, Айгуль! Ваш заказ готов") == "Здравствуйте, [NAME]! Ваш заказ готов"
    assert anonymize.anonymize_text("Сәлем Арман, қалайсың?") == "Сәлем [NAME], қалайсың?"
    assert anonymize.anonymize_text("Dear John Smith, your account") == "Dear [NAME], your account"
    assert anonymize.anonymize_text("Перевод от Айгуль С. 5000 ₸") == "Перевод от [NAME] 5000 ₸"
    assert anonymize.anonymize_text("Здравствуйте, Клиент Kaspi") == "Здравствуйте, Клиент Kaspi"
    assert anonymize.anonymize_text("звонил Бекзат вчера", ["Бекзат"]) == "звонил [NAME] вчера"


def test_anonymize_file_roundtrip(tmp_path):
    src = tmp_path / "raw.csv"
    src.write_text("text,label\n\"Звоните +7 701 123 45 67\",scam\n", encoding="utf-8")
    counts = anonymize.anonymize_file(src, tmp_path / "out.csv")
    assert counts["PHONE"] == 1
    assert "[PHONE]" in (tmp_path / "out.csv").read_text(encoding="utf-8")


# ---------------------------------------------------------------- tables saved by Excel
EXCEL_ROWS = [
    ["text", "label", "language", "scam_category", "channel", "date_month", "source", "consent"],
    ["SYNTHETIC Сәлем, қызым; ақша жібер, өтінемін", "scam", "kk", "bank_card", "whatsapp", "2026-12", "SYNTHETIC", "own"],
    ["SYNTHETIC Ваш код 4821; никому, даже банку, не говорите", "legit", "ru", "", "sms", "2026-12", "SYNTHETIC", "own"],
]


def _save(path, delimiter, encoding, errors="strict"):
    with open(path, "w", newline="", encoding=encoding, errors=errors) as f:
        csv.writer(f, delimiter=delimiter).writerows(EXCEL_ROWS)
    return path


@pytest.mark.parametrize("delimiter", [";", "\t"])
def test_excel_delimiters_give_the_same_rows_as_comma(tmp_path, delimiter):
    comma = ev.load_real_csv(_save(tmp_path / "comma.csv", ",", "utf-8"))
    excel = ev.load_real_csv(_save(tmp_path / "excel.csv", delimiter, "utf-8-sig"))
    pd.testing.assert_frame_equal(comma.drop(columns="_file"), excel.drop(columns="_file"))
    # texts with both , and ; survive
    assert excel["text"].tolist() == [r[0] for r in EXCEL_ROWS[1:]]


@pytest.mark.parametrize("delimiter", [",", ";"])
def test_anonymize_keeps_the_delimiter_and_writes_utf8_bom(tmp_path, delimiter):
    out = tmp_path / "out.csv"
    anonymize.anonymize_file(_save(tmp_path / "excel.csv", delimiter, "utf-8-sig"), out)
    assert out.read_bytes().startswith(b"\xef\xbb\xbf")  # Excel needs it for Kazakh letters
    with open(out, newline="", encoding="utf-8-sig") as f:
        assert list(csv.reader(f, delimiter=delimiter)) == EXCEL_ROWS
    assert ev.load_real_csv(out)["text"].tolist() == [r[0] for r in EXCEL_ROWS[1:]]


def test_template_opens_in_columns_in_a_russian_or_kazakh_excel():
    raw = (Path(ev.__file__).parent / "template.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    assert raw.decode("utf-8-sig").strip().split(";") == EXCEL_ROWS[0]


def test_cp1251_file_stops_with_a_clear_message(tmp_path):
    src, out = _save(tmp_path / "ansi.csv", ";", "cp1251", errors="replace"), tmp_path / "out.csv"
    for run in (lambda: anonymize.main([str(src), str(out)]), lambda: ev.main([str(src), "--out-dir", str(tmp_path)])):
        with pytest.raises(SystemExit) as e:
            run()
        # a text code is printed to stderr and exits with status 1
        assert "CSV UTF-8 (разделитель — запятая)" in e.value.code and "not UTF-8" in e.value.code
    assert not out.exists()


# ---------------------------------------------------------------- harness
def _fake_scorer(texts):
    """Deterministic stand-in for the model: scores by a marker word, so the
    test checks the bookkeeping, not model quality."""
    final = np.array([0.9 if any(w in t for w in ("code", "код", "кодты", "fee", "30%")) else 0.2 for t in texts])
    return {"final": final, "single_char": final * 0.9, "keyword_baseline": (final > 0.95).astype(float)}


def test_load_validates_schema(tmp_path):
    df = ev.load_real_csv(FIXTURE)
    assert len(df) == 10 and set(df["label"]) == {0, 1}
    assert set(df["language"]) == {"en", "ru", "kk", "mixed"}
    bad = tmp_path / "bad_SYNTHETIC.csv"
    bad.write_text("text,label,scam_category,consent\nSYNTHETIC x,maybe,bank_card,own\n"
                   "SYNTHETIC y,scam,not_a_category,own\nSYNTHETIC z,scam,romance,no\n", encoding="utf-8")
    with pytest.raises(ValueError) as e:
        ev.load_real_csv(bad)
    msg = str(e.value)
    assert "label 'maybe'" in msg and "not_a_category" in msg and "consent 'no'" in msg


def test_older_data_real_layout_is_accepted(tmp_path):
    p = tmp_path / "old_SYNTHETIC.csv"
    p.write_text("text,label,language,scam_type,source,date_collected\n"
                 "SYNTHETIC код из СМС,1,ru,bank_card,SYNTHETIC,2026-12-01\nSYNTHETIC привет,0,ru,,SYNTHETIC,2026-12-02\n",
                 encoding="utf-8")
    df = ev.load_real_csv(p)
    assert df["scam_category"].tolist() == ["bank_card", ""] and df["date_month"].tolist() == ["2026-12", "2026-12"]


def test_older_layout_takes_free_text_type_and_russian_date(tmp_path):
    p = tmp_path / "old.csv"
    p.write_text("text,label,language,scam_type,source,date_collected\n"
                 "SYNTHETIC один,1,ru,взлом друга,test,24.12.2026\n"
                 "SYNTHETIC два,1,ru,romance,test,2026-12-24\n"
                 "SYNTHETIC три,0,ru,,test,\n", encoding="utf-8")
    df = ev.load_real_csv(p)
    assert df["scam_category"].tolist() == ["other", "romance", ""]
    assert df["date_month"].tolist() == ["2026-12", "2026-12", ""]


def test_evaluate_numbers_are_consistent():
    df = ev.load_real_csv(FIXTURE)
    res = ev.evaluate(df, _fake_scorer(df["text"].tolist()), n_boot=300)
    o = res["systems"]["final"]["overall"]
    c = o["confusion"]
    assert c["TP"] + c["FP"] + c["FN"] + c["TN"] == 10
    assert (c["TP"], c["FN"], c["FP"]) == (5, 1, 0)  # only the romance row has no marker word
    assert o["recall"] == pytest.approx(5 / 6) and o["precision"] == 1.0
    lo, hi = o["ci95"]["recall"]
    assert lo <= o["recall"] <= hi
    assert set(res["systems"]["final"]["per_language"]) == {"en", "ru", "kk", "mixed"}
    cat = res["systems"]["final"]["per_category"]["bank_card"]
    assert cat["n_scam"] == 3 and cat["n_legit"] == 4  # category's scams + ALL legit
    assert cat["small_sample"]
    comp = res["comparisons"]["final_vs_keyword_baseline"]
    assert comp["recall"]["diff"] == pytest.approx(5 / 6)
    assert comp["mcnemar"]["a_right_b_wrong"] == 5


def test_synthetic_input_never_writes_the_real_report(tmp_path):
    ev.main([str(FIXTURE), "--out-dir", str(tmp_path), "--n-boot", "200"], scorer=_fake_scorer)
    assert not (tmp_path / "real_world_eval.md").exists()
    md = (tmp_path / "real_world_eval_SYNTHETIC.md").read_text(encoding="utf-8")
    assert md.startswith("# ⚠ SYNTHETIC TEST FIXTURE")
    js = json.loads((tmp_path / "real_world_eval_SYNTHETIC.json").read_text(encoding="utf-8"))
    assert js["meta"]["synthetic"] is True and js["n"] == 10


def test_a_file_without_the_synthetic_mark_gives_both_reports(tmp_path):
    # Invented messages, but named like the team's own file.
    src = tmp_path / "mine.csv"
    src.write_text("text,label,language,scam_category,channel,date_month,source,consent\n"
                   "назовите код,scam,ru,bank_card,sms,2026-12,own SMS,own\n"
                   "привет,legit,ru,,sms,2026-12,own SMS,own\n", encoding="utf-8")
    assert ev.main([str(src), "--out-dir", str(tmp_path), "--n-boot", "20"], scorer=_fake_scorer) == 0
    assert (tmp_path / "real_world_eval.md").exists()
    js = json.loads((tmp_path / "real_world_eval.json").read_text(encoding="utf-8"))
    assert js["meta"]["synthetic"] is False and js["n"] == 2


def test_best_single_model_is_fixed_from_project_results():
    assert ev.best_single_model() in ev.SINGLE_MODELS


def test_production_model_scores_fixture():
    try:
        scorer = ev.production_scorer(allow_train=False)
    except RuntimeError as e:  # stale prebuilt model: don't retrain inside the test suite
        pytest.skip(str(e))
    df = ev.load_real_csv(FIXTURE)
    s = scorer(df["text"].tolist())
    assert set(s) == {"final", f"single_{ev.best_single_model()}", "keyword_baseline"}
    assert all(((v >= 0) & (v <= 1)).all() and len(v) == 10 for v in s.values())


# ---------------------------------------------------------- offline guard
def _load_selfcheck():
    spec = importlib.util.spec_from_file_location("offline_selfcheck", ROOT / "scripts" / "offline_selfcheck.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_offline_guard_blocks_internet_allows_loopback(monkeypatch):
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(k, os.environ.get(k, "0"))  # restored after the test
    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, getattr(socket.socket, name))
    monkeypatch.setattr(socket, "getaddrinfo", socket.getaddrinfo)
    mod = _load_selfcheck()

    attempts = mod.install_socket_guard()
    with pytest.raises(OSError):
        socket.getaddrinfo("example.com", 443)
    with pytest.raises(OSError):
        socket.create_connection(("93.184.215.14", 443), timeout=1)
    assert ("getaddrinfo", "example.com") in attempts

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    try:
        client = socket.create_connection(server.getsockname(), timeout=2)
        client.close()
    finally:
        server.close()


def test_offline_selfcheck_never_prints_0_or_100_percent(monkeypatch, capsys):
    # Same rule as everywhere a risk is shown: fraud_logic.risk_percent, 1 to 99.
    mod = _load_selfcheck()
    model = SimpleNamespace(score=lambda texts: {"final": [float(scam) for _, scam, _ in mod.DEMO_MESSAGES]})
    monkeypatch.setattr(mod, "install_socket_guard", lambda: [])
    monkeypatch.setattr(mod, "load_text_model", lambda: (model, "test model"))
    monkeypatch.setattr(mod, "check_voice", lambda results: None)
    monkeypatch.setattr(sys, "argv", ["offline_selfcheck.py"])
    assert mod.main() == 0
    out = capsys.readouterr().out
    assert set(re.findall(r"risk (\d+)%", out)) == {"1", "99"}, out
