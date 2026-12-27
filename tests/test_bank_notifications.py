"""The bank-notification data and the ForteBank brand check."""
import csv
from pathlib import Path

import fraud_logic
import fraud_model as fm

ROOT = Path(__file__).resolve().parent.parent


def test_training_file_is_reproducible_and_loaded():
    import importlib.util
    spec = importlib.util.spec_from_file_location("mk", ROOT / "scripts" / "make_bank_notifications.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    rows = mk.build()
    with open(fm.BANK_TRAIN_PATH, encoding="utf-8") as f:
        saved = list(csv.DictReader(f))
    assert [r["text"] for r in rows] == [r["text"] for r in saved], "re-run scripts/make_bank_notifications.py"
    loaded = fm.load_bank_notifications()
    assert len(loaded) == len(rows) and {l for _, l in loaded} == {0, 1}


def test_bank_data_is_part_of_training():
    extra = fm.extra_training_examples()
    assert len(extra) == (len(fm.load_real_training_sample()) + len(fm.load_bank_notifications())
                          + len(fm.load_kz_schemes()) + len(fm.load_family_messages()))


def test_test_set_is_not_in_training():
    train = {t for t, _ in fm.load_bank_notifications()}
    test = fm.load_bank_notifications_test()
    assert not train & set(test["text"])
    assert set(test["label"]) == {0, 1}


def test_fortebank_lookalike_domains_flagged_real_ones_not():
    for d in ["forte-secure.top", "f0rte-otmena.site", "fortebank-kz.info"]:
        assert fraud_logic.brand_impersonation(d) == "forte.kz"
    for d in ["forte.kz", "support.forte.kz", "comfort-hotel.kz"]:
        assert fraud_logic.brand_impersonation(d) is None


def test_code_sms_may_point_at_a_banks_old_and_new_address():
    # Jusan -> Alatau City Bank, Freedom Bank -> bankffin.kz, Home Credit -> home.kz;
    # the same lists as in browser-extension/tests/detector.test.js
    sms = "Ваш код 4821. Никому не сообщайте. {}"
    for d in ["jusan.kz", "alataucitybank.kz", "freedombank.kz", "bankffin.kz", "homecredit.kz", "home.kz",
              "my.home.kz", "https://home.kz/cards", "qazpost.kz", "vtb-bank.kz", "kaspibank.kz"]:
        assert fraud_logic.is_code_notification(sms.format(d)), d
    # a short name must match only itself and its subdomains
    for d in ["smart-home.kz", "myhome.kz", "home.kzz", "home.kz.evil.com", "home.kz-login.top",
              "evil.com/home.kz", "https://home.kz@evil.com", "home.com", "bankffin.kz.top", "my-bankffin.kz"]:
        assert not fraud_logic.is_code_notification(sms.format(d)), d


# The same two lists as in browser-extension/tests/detector.test.js and
# android/app/src/test/java/kz/aifrauddetector/RulesTest.kt.
OFFICIAL_ADDRESSES = [
    "kaspi.kz",
    "KASPI.KZ",
    "https://Kaspi.kz/pay?id=1",
    "(https://kaspi.kz)",
    "www.kaspi.kz",
    "https://kaspi.kz:443/x.",
    "my.home.kz",
    "HTTPS://HOME.KZ/cards",
    "home.kz",
    "alataucitybank.kz",
    "bankffin.kz",
    "qazpost.kz",
    "vtb-bank.kz",
    "kaspibank.kz",
    "sberbank.ru",
    "https://alataucitybank.kz",
    "https://bankffin.kz/x",
    "https://qazpost.kz/track",
    "https://vtb-bank.kz",
    "https://kaspibank.kz",
    "kaspi.kz.Спасибо",
]
LOOKALIKE_ADDRESSES = [
    "https://hоme.kz/verify",  # Cyrillic о
    "hоme.kz",  # Cyrillic о
    "HОME.KZ",  # Cyrillic О
    "h0me.kz",
    "https://h0me.kz",
    "kаspi.kz",  # Cyrillic а
    "https://KАSPI.KZ/x",  # Cyrillic А
    "kaspi.кz",  # Cyrillic к
    "kaspіbank.kz",  # Kazakh і
    "https://qazp0st.kz/pay",
    "qazp0st.kz",
    "kaspi.kz.вход.рф",
    "https://kaspi.kz.вход.рф/x",
    "KASPI.KZ.ВХОД.РФ",
    "kaspi.kz.вход.shop",
    "kaspi.kz-вход.xyz",
    "evil.com-вход",
    "вход.evil.com",
    "kaspi.рф",
    "https://каспи.рф",
    "xn--hme-5cd.kz",
    "https://XN--HME-5CD.KZ/x",
    "kaspi.xn--p1ai",
    "kaspi.kz.xn--b1aew.xn--p1ai",
    "https://kaspi.kz:even@evil.com",
    "https://вход.com?.kaspi.kz",
    "http://185.22.1.4/kaspi.kz",
    "вход.evil.biz",
    "вход.evil.dev",
    "вход.evil.academy/login",
    "evil.academy-",
    "вход.evil.academy- вход",
    "вход.kaspi.biz",
    "вход.kаspi.biz",  # Cyrillic а
    "вход.biz",
    "Срок 5 мин.evil.academy",
    "код...evil.academy",
    "kaspi.kz.evil.biz",
    "kaspi.kz@evil.biz",
    "kaspi.католик",
    "1.2.3.4",
    "1.2.3.4/a",
    "185.22.1.4:8080/kaspi.kz",
    "Срок 5 мин.1.2.3.4",
    "kaspi。kz",  # a browser reads 。 as a dot
    "evil。biz",
    "evil．biz",
    "evil｡biz",
]


def test_code_sms_with_a_lookalike_address_is_not_genuine():
    # Cleaning turns "hоme.kz" and "h0me.kz" into "home.kz", so the check must
    # also read the addresses as they were written.
    for sms in ["Ваш код 4821. Никому не сообщайте. {}", "Срочно! Карта заблокирована. Код для входа 4821, никому не сообщайте. {}"]:
        for d in OFFICIAL_ADDRESSES:
            assert fraud_logic.is_code_notification(sms.format(d)), d
        for d in LOOKALIKE_ADDRESSES:
            assert not fraud_logic.is_code_notification(sms.format(d)), d
    # ("whatsapp" is refused in a code SMS whatever the address: a scam's channel)
    for d in set(fraud_logic.OFFICIAL_SMS_DOMAINS) - {"whatsapp.com"}:
        for written in [d, d.upper(), f"my.{d}", f"https://{d}/x"]:
            assert fraud_logic.is_code_notification(f"{written}: код 4821. Никому не сообщайте."), written


def test_code_sms_without_a_space_after_the_full_stop_stays_genuine():
    for text in ["Код 4821.Никому не сообщайте.Kaspi.kz", "Код для входа в kaspi.kz.Никому не сообщайте: 4821",
                 "Код 4821.Никому не сообщайте.Halyk", "Kod 4821.Nikomu ne soobshchayte."]:
        assert fraud_logic.is_code_notification(text), text


def test_code_sms_with_an_amount_a_date_or_a_glued_sentence_stays_genuine():
    # nothing here is an outside address; the same list as in the other two files
    for d in [
        "www.kaspi.kz", "kaspi.kz-", "halykbank.kz", "egov.kz", "1414.kz", "Срок 5 мин.Kaspi Bank", "Срок 5 мин.Kaspi.kz",
        "Срок 5 мин.www.kaspi.kz/a", "Сумма 1.500 тг", "Сумма 12.500,00 KZT", "Сумма 1.500.000.000 тг",
        "27.12.2026 18:02", "v1.2", "v1.2.3.4", "Т.е. никому", "г.Алматы", "ТОО Ромашка.Код действует 5 мин",
    ]:
        assert fraud_logic.is_code_notification(f"Код: 4821. Никому не сообщайте код. {d}"), d
        assert fraud_logic.is_code_notification(f"Kod: 4821. Nikomu ne soobshchayte kod. {d}"), d


def test_no_official_sms_domain_is_reported_as_a_fake():
    for d in fraud_logic.OFFICIAL_SMS_DOMAINS:
        assert fraud_logic.brand_impersonation(d) is None, d
