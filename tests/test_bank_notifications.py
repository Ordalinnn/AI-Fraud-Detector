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


# The same two lists as in browser-extension/tests/detector.test.js and
# android/app/src/test/java/kz/aifrauddetector/RulesTest.kt.
CODE_WITH_OUTSIDE_LINK = [
    "Код: 4821. Никому не сообщайте код. вход.evil.biz",
    "Код: 4821. Никому не сообщайте код. evil.biz",
    "Код: 4821. Никому не сообщайте код. http://evil.biz/a",
    "Код: 4821. Никому не сообщайте код. 1.2.3.4/a",
    "Код: 4821. Никому не сообщайте код. kaspi。kz",  # a browser reads 。 as a dot
    "Код: 4821. Никому не сообщайте код. kаspi.kz",  # Cyrillic а
    "Код: 4821. Никому не сообщайте код. kaspi.кz",  # Cyrillic к
    "Код: 4821. Никому не сообщайте код. evil.academy",
    "Код: 4821. Никому не сообщайте код. kaspi.kz@evil.biz",
    "Код: 4821. Никому не сообщайте код. Kaspi-Login.Com",
    "Код: 4821. Никому не сообщайте код. kolesa.kz",  # genuine, but not on our list: yellow, not red
    "Ваш код: 3108. Никому не сообщайте. Подтвердите операцию по ссылке halyk-confirm.com",
    "Код: 4821. Никому не сообщайте код. evil.biz +7 701 222 33 44",  # a phone number does not hide the address
    "Растау коды: 4821. Кодты ешкімге айтпаңыз. evil.biz",
    "Kod: 4821. Nikomu ne soobshchayte kod. evil.biz",
    "Your verification code is 4821. Do not share it with anyone. evil.biz",
    "Код 4821. Никому не сообщайте. Отмена платежа 50 000 тг: halyk-otmena.com",
    "Списание 45 000 KZT. Код 4821, никому не сообщайте. Отменить: KASPI-BANK.XYZ",
    "Оплата 45 000 KZT. Код 4821, никому не сообщайте. Если это не вы: halyk-help.site",
    "Оплата 45 000 KZT kaspi-bank.xyz. Код 4821, никому не сообщайте",  # next to the sum, but a look-alike
    "Kaspi: код 4821 никому не говорите, вход с нового устройства. Это не вы? kaspi-help.top",
    "Код: 4821. Никому не сообщайте код. HTTP://EVIL.BIZ/PAY 5000 тг",
    "Код 4821. Никому не сообщайте код. Подтвердите получение 90 000 тг на egov-vyplata.site",
    "Оплата 5000 KZT WILDBERRIES.RU. Код 4821, никому не сообщайте. Не вы? evil.biz",  # only the shop is skipped
]
CODE_WITHOUT_OUTSIDE_LINK = [
    "Код: 4821. Никому не сообщайте код.",
    "Код: 4821. Никому не сообщайте код. kaspi.kz",
    "Код: 4821. Никому не сообщайте код. www.kaspi.kz",
    "Код: 4821. Никому не сообщайте код. my.kaspi.kz",
    "Код: 4821. Никому не сообщайте код. Подробнее: v.whatsapp.com/123456",
    "Код: 4821. Никому не сообщайте код. +7 701 222 33 44",
    "Код: 4821. Никому не сообщайте код, кроме сотрудника банка, который вам позвонит",
    "Код: 4821. Никому не сообщайте код. 25.12.2026.Kaspi",
    "Код: 4821. Никому не сообщайте код. Карта *1234.Kaspi",
    "Код: 4821. Никому не сообщайте код. Срок 5 мин.Kaspi Bank",
    "Код: 4821. Никому не сообщайте код. Сумма 1.500 тг",
    "Код: 4821. Никому не сообщайте код. 27.12.2026 18:02",
    "Код: 4821. Никому не сообщайте код. Kaspi Gold.Kod deistvuet 5 minut",
    "Код: 4821. Никому не сообщайте код. KASPI GOLD.KOD DEISTVUET 5 MINUT",
    "Код: 4821. Никому не сообщайте код.Онлайн заявка: kaspi.kz.Nikomu ne govorite",
    "Код: 4821. Никому не сообщайте код. https://kaspi.kz.Спасибо",
    "Код: 4821. Никому не сообщайте код. @kolesa.kz #4821",  # the line phones read to fill in the code
    "Your verification code is 4821. Do not share it with anyone.valid for 5 min",
    "Подтвердите вход: evil.biz. Никому не сообщайте код",  # no code
    "Никому не сообщайте пароль. evil.biz",  # no code
    "Ваш код 4821: evil.biz",  # does not say not to share it
    "Kod: 482113. Oplata 5400.00 KZT WILDBERRIES.RU. Nikomu ne soobshchayte kod",  # the shop of a purchase
    "Halyk Bank: код 482113 для оплаты 12 500 KZT в WILDBERRIES.KZ. Никому не сообщайте код!",
    "Код 482113. Сумма 5990 тг. OZON.RU. Не сообщайте код никому",
    "Покупка: chocofood.kz 4500 тг. Код 4821. Никому не сообщайте",
    "Код подтверждения 4821. Покупка ALIEXPRESS.COM 3 200 тг, карта *1234. Никому не говорите код",
    "Код подтверждения 448190 для оплаты 12 500 ₸ в OZON.KZ. Не сообщайте код никому. Halyk Bank",
    "Растау коды 4821. Төлем 5 400 ₸ WILDBERRIES.KZ. Кодты ешкімге айтпаңыз",
    "Your verification code is 4821. Payment of 20.00 USD at SPOTIFY.COM. Do not share it with anyone",
]


def test_code_sms_with_an_outside_address_is_found():
    for text in CODE_WITH_OUTSIDE_LINK:
        assert fraud_logic.is_code_with_outside_link(text), text
        assert not fraud_logic.is_code_notification(text), text
    for text in CODE_WITHOUT_OUTSIDE_LINK + ["", None]:
        assert not fraud_logic.is_code_with_outside_link(text), text


def test_code_sms_has_an_outside_address_or_is_genuine_never_both():
    # LOOKALIKE_ADDRESSES are all outside addresses, OFFICIAL_ADDRESSES are none
    sms = "Ваш код 4821. Никому не сообщайте. {}"
    for d in LOOKALIKE_ADDRESSES:
        assert fraud_logic.is_code_with_outside_link(sms.format(d)), d
    for d in OFFICIAL_ADDRESSES:
        assert not fraud_logic.is_code_with_outside_link(sms.format(d)), d
    for d in fraud_logic.OFFICIAL_SMS_DOMAINS:
        for written in [d, d.upper(), f"my.{d}", f"https://{d}/x", f"Срок 5 мин.{d}", f"{d}.Спасибо", f"info@{d}"]:
            assert not fraud_logic.is_code_with_outside_link(sms.format(written)), written
    # the autofill line is no link, but only on its own
    assert fraud_logic.is_code_with_outside_link(sms.format("kaspi.kz@evil.biz #4821"))
    assert fraud_logic.is_code_with_outside_link(sms.format("@kolesa.kz #4821 evil.biz"))


def test_outside_address_in_the_projects_messages():
    # one scam of the check file; none of the 2,242 real ordinary SMS
    # (real_holdout.csv) and no other message
    hits, ordinary = [], 0
    for path in [p for d in ("bank", "external", "family", "schemes") for p in sorted((ROOT / "data" / d).glob("*.csv"))]:
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                ordinary += path.name == "real_holdout.csv" and row["label"] == "0"
                if fraud_logic.is_code_with_outside_link(row["text"]):
                    hits.append((path.name, row["label"], row["text"]))
    assert ordinary == 2242
    assert hits == [("code_sms_check.csv", "1", "Ваш код: 3108. Никому не сообщайте. Подтвердите операцию по ссылке halyk-confirm.com")]


def test_no_official_sms_domain_is_reported_as_a_fake():
    for d in fraud_logic.OFFICIAL_SMS_DOMAINS:
        assert fraud_logic.brand_impersonation(d) is None, d
