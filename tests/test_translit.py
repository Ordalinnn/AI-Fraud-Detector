"""The Latin-script step (translit.py, reports/latin_script/REPORT_RU.md)."""
import importlib.util
import json
from pathlib import Path

import fraud_eval as fe
import fraud_logic as fl
import fraud_model as fm
import translit as tl
from text_normalize import normalize_text

ROOT = Path(__file__).resolve().parent.parent


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_no_training_message_is_converted():
    # so the trained models are the same with or without the step
    texts = fe.load_dataset()["text"].tolist() + [t for t, _ in fm.extra_training_examples()]
    converted = [t for t in texts if tl.is_translit(normalize_text(t))]
    assert converted == []


def test_russian_and_kazakh_in_latin_letters():
    assert tl.detransliterate("Vasha karta zablokirovana, srochno soobshchite kod") == \
        "Ваша карта заблокирована, срочно сообщите код"
    assert tl.detransliterate("Vasha karta zablokirovana! Srochno soobschite kod") == \
        "Ваша карта заблокирована! Срочно сообщите код"
    assert tl.detransliterate("Sizdiñ kartañız buğattaldı. Kodtı eşkimge aytpañız!") == \
        "Сіздің картаңыз бұғатталды. Кодты ешкімге айтпаңыз!"
    assert tl.detransliterate("Sizdin kartanyz bugattaldy") == "Сіздің картаңыз бұғатталды"
    assert tl.detransliterate("VASHA KARTA ZABLOKIROVANA") == "ВАША КАРТА ЗАБЛОКИРОВАНА"
    # mixed: the Latin words of a mostly Cyrillic message
    assert tl.detransliterate("Ваша karta zablokirovana, срочно soobshchite kod") == \
        "Ваша карта заблокирована, срочно сообщите код"


def test_links_names_and_brands_are_kept():
    out = tl.detransliterate("Vasha karta zablokirovana, srochno pishite @kaspi_help ili kaspi-help.xyz/login")
    assert out.endswith("@kaspi_help или kaspi-help.xyz/login")
    assert "Kaspi Bank" in tl.detransliterate("Pozvonite v Kaspi Bank srochno, vasha karta zablokirovana")


def test_english_is_left_alone():
    for t in ["Sorry, I'll call later", "URGENT! Your Kaspi card is blocked, send the code now",
              "Ok lar... Joking wif u oni...", "Bill, as in: are there any letters for me",
              "Free entry in 2 a wkly comp to win FA Cup final tkts"]:
        assert tl.detransliterate(t) == t, t


def test_rule_features_read_latin_like_cyrillic():
    cyr = fl.extract_features("Срочно! Ваша карта заблокирована, назовите код")[0]
    lat = fl.extract_features("Srochno! Vasha karta zablokirovana, nazovite kod")[0]
    for k in ("urgent_count", "secret_count", "money_count", "threat_count"):
        assert lat[k] == cyr[k], k


def test_code_sms_and_warning_checks_read_latin_like_cyrillic():
    # banks send one-time codes in Latin letters (160 signs per SMS instead of 70)
    assert fl.is_code_notification("Kod podtverzhdeniya: 482910. Nikomu ne soobshchayte etot kod.")
    assert fl.is_code_notification("Rastau kody: 482910. Bul kodty eshkimge aitpanyz.")
    assert not fl.is_code_notification("Kod: 4821. Nazovite ego operatoru banka dlya otmeny operatsii.")
    assert fl.has_warning_language("Ostorozhno, moshenniki! Nikomu ne soobshchayte kod iz SMS.")


def test_the_step_can_be_switched_off():
    t = "Srochno! Vasha karta zablokirovana, nazovite kod"
    try:
        fl.TRANSLIT_INPUT = False
        assert fl.prepare_text(t) == t
        assert fm.prepare_texts([t]) == [t]
    finally:
        fl.TRANSLIT_INPUT = True
    assert fm.prepare_texts([t]) == ["Срочно! Ваша карта заблокирована, назовите код"]


def test_extension_copy_is_up_to_date():
    # the tables in browser-extension/normalize.js and the golden file the
    # JS test reads are written from translit.py
    w = _script("write_translit_js")
    js = (ROOT / "browser-extension" / "normalize.js").read_text(encoding="utf-8")
    assert w.generated_block() in js, "run python scripts/write_translit_js.py"
    golden = json.loads((ROOT / "browser-extension" / "tests" / "translit_golden.json").read_text(encoding="utf-8"))
    assert golden["texts"] == w.golden_texts(), "run python scripts/write_translit_js.py"
    assert golden["normalized"] == [normalize_text(t) for t in golden["texts"]]
    assert golden["expected"] == [tl.detransliterate(t) for t in golden["normalized"]]
