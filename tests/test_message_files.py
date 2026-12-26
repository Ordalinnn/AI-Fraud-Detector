"""Uploaded files are read whole or not at all: a lost letter or a lost half
of a message turns a scam into a calm verdict."""
import codecs
import time
from pathlib import Path

import pandas as pd
import pytest

from message_files import decode_text, read_messages

DATA = Path(__file__).resolve().parent.parent / "data"

RU = "Срочно! Ваша карта заблокирована. Назовите код из SMS и переведите деньги на безопасный счёт."
KK = "Сіздің картаңыз бұғатталды, әкеңізге қоңырау шалыңыз, төлем үшін жаһандық кодты айтыңыз."
KK_LETTERS = "әғқңөұүһі ӘҒҚҢӨҰҮҺІ"


def rows(text, encoding="utf-8", column=None):
    df = read_messages(text.encode(encoding), column)
    assert isinstance(df, pd.DataFrame)
    assert list(df.index) == list(range(len(df)))  # no column became the index
    assert all(isinstance(cell, str) for row in df.values.tolist() for cell in row)
    return df


# ---------- decode_text ----------

@pytest.mark.parametrize("text", [RU, KK, KK_LETTERS, "Kaspi: your code is 1234", "😀 " + RU])
@pytest.mark.parametrize("bom, encoding", [
    (b"", "utf-8"), (codecs.BOM_UTF8, "utf-8"),
    (codecs.BOM_UTF16_LE, "utf-16-le"), (codecs.BOM_UTF16_BE, "utf-16-be"),
    (b"", "utf-16-le"), (b"", "utf-16-be"),
])
def test_unicode_files(text, bom, encoding):
    assert decode_text(bom + text.encode(encoding)) == text


@pytest.mark.parametrize("text", [RU, KK, KK_LETTERS, RU.upper(), KK.upper(), "Код 5", "Сіз", "ТӨЛЕМ",
                                  "«Kaspi» — счёт № 5…", "Kaspi – “code”"])
def test_windows_file_in_russian_and_kazakh(text):
    assert decode_text(text.encode("kz1048")) == text


def test_russian_is_the_same_in_both_windows_encodings():
    text = RU + " ЁёІі №«»“”„–—…"
    assert text.encode("cp1251") == text.encode("kz1048")
    assert decode_text(text.encode("cp1251")) == text


def test_line_ends_and_empty_input():
    assert decode_text(b"") == ""
    assert decode_text(codecs.BOM_UTF8) == decode_text(codecs.BOM_UTF16_LE) == ""
    for encoding in ("utf-8", "utf-16", "kz1048"):
        assert decode_text("Код\r\nиз\rSMS\n".encode(encoding)) == "Код\nиз\nSMS\n"
    # many short lines: "\r" must not count as a control character
    assert decode_text(b"a\r\n" * 100) == "a\n" * 100


@pytest.mark.parametrize("data", [
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x01\x00",
    b"PK\x03\x04\x14\x00\x06\x00\x08\x00\x00\x00!\x00",
    bytes(range(256)),
    bytes(range(1, 32)) * 4,
    b"\x00" * 50,
    codecs.BOM_UTF16_LE + RU.encode("utf-16-le")[:-1],     # cut in the middle of a letter
    codecs.BOM_UTF8 + RU.encode("cp1251"),                 # the mark is wrong
    RU.encode("utf-8")[:-2],                               # damaged UTF-8 must not become "РЎСЂРѕС‡РЅРѕ"
    RU.encode("utf-8").replace("к".encode(), b"\xd0", 1),
    RU.encode("cp866"), KK.replace("і", "и").encode("cp866", errors="replace"),  # a DOS file
    RU.encode("cp1251") + b"\x98",                         # no such character
    ("\ufffd" * 6 + " \ufffd\ufffd SMS").encode("utf-8"),  # the letters were lost before us
])
def test_not_plausible_text_gives_none(data):
    assert decode_text(data) is None
    assert read_messages(data) is None


def test_one_stray_control_character_is_kept_not_dropped():
    assert decode_text((RU + "\x1a").encode("cp1251")) == RU + "\x1a"


@pytest.mark.parametrize("encoding", ["koi8-r", "iso8859-5", "cp866"])
@pytest.mark.parametrize("text", [RU, RU.lower(), RU.upper(), "Срочно назовите код из SMS", "Мама, переведи деньги",
                                  "Kaspi: " + RU])
def test_other_russian_encodings_are_not_read_as_wrong_letters(encoding, text):
    assert decode_text(text.encode(encoding)) is None
    assert read_messages(("id;text\n1;" + text).encode(encoding)) is None


@pytest.mark.parametrize("text", [
    "СРОЧНО НАЗОВИТЕ КОД", "ТӨЛЕМ ҚАБЫЛДАНДЫ", "да", "ок", "Я", "ЭЦП", "МФЦ", "хлеб", "ЛЮБЛЮ", "Уф!", "Әл",
    "KaspiБанк и ХалыкБанк, еГов, ВКонтакте, iPhone у МамыДомаЕсть", "сРоЧнО нАзОвИтЕ кОд",
    "Vasha karta zablokirovana, srochno nazovite kod", "Forte: you received 36 780 KZT from Алексей П.",
    "Щука, фарш, цех, эхо", "№ 5 «Kaspi» – “ok”…",
])
def test_unusual_real_messages_are_not_rejected(text):
    assert decode_text(text.encode("kz1048")) == text


def test_the_projects_own_messages_are_not_rejected():
    checked = 0
    for name in ("family/family_train.csv", "schemes/kz_schemes_train.csv"):
        for text in pd.read_csv(DATA / name, dtype=str)["text"]:
            text = text.encode("kz1048", errors="ignore").decode("kz1048").replace("\r\n", "\n")
            for variant in (text, text.upper(), text.lower()):
                assert decode_text(variant.encode("kz1048")) == variant
                checked += 1
    assert checked > 2000


# ---------- read_messages: one column ----------

ONE_COLUMN = ["Срочно назовите код из SMS и переведите деньги, спасибо",
              "Картаңыз бұғатталды; кодты айтыңыз, рахмет",
              "Привет"]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "kz1048"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_one_column_line_is_a_whole_message(encoding, newline):
    df = rows(newline.join(["text", *ONE_COLUMN]) + newline, encoding)
    assert list(df.columns) == ["text"]
    assert df["text"].tolist() == ONE_COLUMN


def test_one_column_quoted_cells_are_csv():
    df = rows('"text"\n"Срочно, назовите код"\n"Он сказал ""переведите""; да"\n"Первая строка\n\nвторая, строка"\n""\nКонец\n')
    assert df["text"].tolist() == ["Срочно, назовите код", 'Он сказал "переведите"; да',
                                   "Первая строка\n\nвторая, строка", "", "Конец"]


def test_one_column_quotes_of_the_message_itself_stay():
    lines = ['"Kaspi" банк сообщает, назовите код', '"Kaspi", "Halyk"', 'Он сказал "да", срочно',
             '"Срочно назовите код', 'Привет', 'ещё "слово"']
    assert rows("text\n" + "\n".join(lines))["text"].tolist() == lines


def test_only_real_line_ends_split_messages():
    line = "Срочно\u2028назовите\u0085код\x0cиз SMS " + RU * 3
    assert rows("text\n" + line + "\nПривет")["text"].tolist() == [line, "Привет"]


def test_numbers_empty_file_and_header_only():
    assert rows("text\n0012\n1e5\n7.50\nNaN\nNone\n")["text"].tolist() == ["0012", "1e5", "7.50", "NaN", "None"]
    for data in (b"", b"\r\n \r\n", codecs.BOM_UTF8):
        assert read_messages(data) is None
    for data in (b"text", b"text\n", codecs.BOM_UTF8 + b"text\r\n"):
        df = read_messages(data)
        assert list(df.columns) == ["text"] and len(df) == 0


# ---------- read_messages: several columns ----------

@pytest.mark.parametrize("sep", [",", ";", "\t"])
@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "kz1048"])
def test_several_columns_with_any_separator(sep, encoding):
    lines = [["id", "text", "label"], ["001", "Срочно! Назовите код", "1"], ["2", "Қоңырау шалыңыз", ""], ["3", "", ""],
             ["4", f'"Бір{sep} ""екі""\r\nүш"', "0"]]
    df = rows("\r\n".join(sep.join(line) for line in lines), encoding)
    assert list(df.columns) == ["id", "text", "label"]
    assert df.values.tolist() == [["001", "Срочно! Назовите код", "1"], ["2", "Қоңырау шалыңыз", ""], ["3", "", ""],
                                  ["4", f'Бір{sep} "екі"\nүш', "0"]]


def test_semicolon_file_keeps_commas():
    df = rows("id;text\n1;Срочно, назовите код, спасибо\n2;Привет\n", "cp1251")
    assert df["text"].tolist() == ["Срочно, назовите код, спасибо", "Привет"]


def test_column_names_are_clean_and_unique():
    df = rows('\n  \n\ufeff id ; "текст; сообщения" ;text;text;\n1;a;b;c;\n')
    assert list(df.columns) == ["id", "текст; сообщения", "text", "text.1", "Unnamed: 4"]


@pytest.mark.parametrize("header, line, expected", [
    # the message is last, first, in the middle
    ("id,text", "1,Срочно, назовите код,спасибо", ["1", "Срочно, назовите код,спасибо"]),
    ("text,label,language", "Срочно,назовите код,1,ru", ["Срочно,назовите код", "1", "ru"]),
    ("id,text,label", "1,Срочно, назовите код,", ["1", "Срочно, назовите код", ""]),
    ("id;хабарлама;күні", "1;Кодты айтыңыз; рахмет;2026", ["1", "Кодты айтыңыз; рахмет", "2026"]),
    # in doubt the neighbour goes into the message, not the other way round
    ("text,author", "Назовите код,Иванов, Пётр", ["Назовите код,Иванов, Пётр", ""]),
    # quotes inside a cell do not hide the separators, and nothing is lost
    ("id,text", '1,Он сказал "да, назовите код", спасибо', ["1", 'Он сказал "да, назовите код", спасибо']),
    ("id,text", '1,"Kaspi", назовите код', ["1", '"Kaspi", назовите код']),
    # empty extra cells are padding
    ("id,text", "1,Привет,,", ["1", "Привет"]),
    ("id,text", '1,"Привет, мир",,', ["1", "Привет, мир"]),
])
def test_extra_cells_are_put_back_into_the_message(header, line, expected):
    assert rows(f"{header}\n{line}\n").values.tolist() == [expected]


def test_message_column_without_a_known_name_is_the_longest_one():
    df = rows("город,жалоба,балл\nАлматы,Звонили из банка и просили код,5\nАстана,Срочно,переведите деньги,4\n")
    assert df.values.tolist()[1] == ["Астана", "Срочно,переведите деньги", "4"]


def test_unclear_message_column_gives_the_whole_line_to_every_cell():
    df = rows("a,b\nСрочно,назовите код,1\n")
    assert df.values.tolist() == [["Срочно,назовите код,1"] * 2]


def test_piece_of_the_message_in_the_place_of_a_missing_cell():
    assert rows("text,label\nСрочно назовите код, переведите деньги\n").values.tolist() == [
        ["Срочно назовите код, переведите деньги", ""]]
    assert rows("text,label\nСрочно, назовите код, спасибо\n").values.tolist() == [
        ["Срочно, назовите код, спасибо", ""]]
    # a number is a value, and a header with spaces means the file is written so
    assert rows("text,label\nПривет, 0\n").values.tolist() == [["Привет", " 0"]]
    assert rows("text, label\nПривет, ham\n").values.tolist() == [["Привет", " ham"]]


@pytest.mark.parametrize("text, column, expected", [
    ("text,comment\nПривет, Срочно назовите код из SMS\nок,Переведите деньги", "comment",
     [" Срочно назовите код из SMS", "Переведите деньги"]),
    ("message,reply\nПривет,Срочно, назовите код\nПривет,ок", "reply", ["Срочно, назовите код", "ок"]),
    ("text;comment\nПривет; Срочно назовите код", " comment ", [" Срочно назовите код"]),
    ("text,comment,date\nПривет,Срочно, назовите код,спасибо,2026", "comment", ["Срочно, назовите код,спасибо"]),
    # without a column, or with one the header does not have, the reader guesses
    ("text,comment\nСрочно, назовите код,ок", None, ["Срочно, назовите код"]),
    ("text,comment\nСрочно, назовите код,ок", "sms", ["Срочно, назовите код"]),
])
def test_the_column_that_will_be_checked_is_the_message_column(text, column, expected):
    df = rows(text, column=column)
    name = (column or "").strip()
    assert df[name if name in df.columns else "text"].tolist() == expected


def test_line_without_a_message_cell_and_without_a_message_above():
    assert rows("id,text\nСрочно назовите код из SMS\n1,Привет\n").values.tolist() == [
        ["", "Срочно назовите код из SMS"], ["1", "Привет"]]
    # several of them are several messages, also below an empty cell
    assert rows("id,text\n1,\nСрочно\nПривет\n")["text"].tolist() == ["", "Срочно", "Привет"]
    assert rows("id,date,text\nСрочно, назовите код\n")["text"].tolist() == ["Срочно, назовите код"]
    # a quoted cell is complete, so it does not continue the message above
    assert rows('id,text\n1,Привет\n"Срочно, назовите код"\n').values.tolist() == [
        ["1", "Привет"], ["", "Срочно, назовите код"]]
    assert rows('id,text\n"Срочно; назовите, код"\n')["text"].tolist() == ["Срочно; назовите, код"]


def test_short_rows():
    assert rows("id,text,label\n1,Привет\n").values.tolist() == [["1", "Привет", ""]]
    # a line break without quotes: the next line is the rest of the message
    assert rows("id,text\n1,Срочно назовите код\nи переведите деньги\n\n2,Привет\n").values.tolist() == [
        ["1", "Срочно назовите код\nи переведите деньги"], ["2", "Привет"]]


def wrapped(line):
    """The line as Excel with Russian settings saves it again."""
    return '"' + line.replace('"', '""') + '"'


def test_rows_wrapped_in_quotes_by_excel():
    first, middle = '1,"Срочно, назовите код"', '3,"Он сказал ""да"",\nқоңырау шалыңыз"'
    broken = "5,Срочно; код, спасибо"  # wrapped because of ";", the message itself is not quoted
    df = rows("\r\n".join(["id,text", wrapped(first), "2,Привет", wrapped(middle), '4,"Обычная, строка"',
                           wrapped(broken), "6,Конец"]), "kz1048")
    assert df.values.tolist() == [["1", "Срочно, назовите код"], ["2", "Привет"],
                                  ["3", 'Он сказал "да",\nқоңырау шалыңыз'], ["4", "Обычная, строка"],
                                  ["5", "Срочно; код, спасибо"], ["6", "Конец"]]


def test_wrapped_row_with_the_message_first():
    df = rows("text,label\n" + wrapped('"Срочно,назовите код",1') + "\nПривет,0\n")
    assert df.values.tolist() == [["Срочно,назовите код", "1"], ["Привет", "0"]]


def test_quoted_message_is_not_taken_for_a_wrapped_row():
    # the label is missing: unwrapping would leave only "Срочно" to check
    assert rows('text,label\n"Срочно,назовите код"\n').values.tolist() == [["Срочно,назовите код", ""]]
    # one column: the comma and the quotes belong to the message
    assert rows("text\n" + wrapped('1,"Срочно, код"') + "\n")["text"].tolist() == ['1,"Срочно, код"']


def test_unclosed_quote_does_not_swallow_the_next_messages():
    df = rows('id,text\n1,"Срочно назовите код\n2,Привет\n3,"Kaspi" сообщает\n')
    assert df["text"].tolist() == ['"Срочно назовите код', "Привет", '"Kaspi" сообщает']


def test_repeated_column_names_and_too_many_columns():
    names = list(rows(",".join(["a"] * 200) + "\n1").columns)
    assert names[:3] == ["a", "a.1", "a.2"] and len(set(names)) == 200
    assert list(rows("a,a.1,a,a\n1,2,3,4").columns) == ["a", "a.1", "a.2", "a.3"]
    assert read_messages(",".join(["a"] * 201).encode()) is None


def test_too_many_lines_give_none():
    assert len(rows("text\n" + "a\n" * 300_000)) == 300_000
    assert read_messages(b"text\n" + b"a\n" * 300_001) is None


def test_message_with_thousands_of_separators():
    message = "Срочно, назовите код" + "," * 5000
    assert rows(f"id,text,label\n1,{message},0\n2,Привет,1\n")["text"].tolist() == [f"1,{message},0", "Привет"]


def _fill(head, unit, size=1_000_000):
    return (head + unit * ((size - len(head)) // len(unit))).encode()


@pytest.mark.parametrize("head, unit", [
    ("", "a,"), (",".join(["a"] * 200) + "\n", "a\n"), ("id,text\n", ","), ("a,b\n", ","), ("", '"'), ('text\n"', '"'),
    ("id,text\n", '"a,'), ("id,text\n", '""x,'), ("id,text\n", '"""x,'), ('id,text\n"', 'a""'), ('"', 'a""\n'),
    ("id,text\n", '"a\n'), ("id,text\n", " "), ("id,text\n", '    ",'), ("", " \n"), ("text\n", "ab "),
    ("text\n", "a\n"), ("id,text\n1,a\n", "a\n"), ("id,text\n", '"1,""a"""\n'), ("text\n", "\x01"),
])
def test_hostile_file_does_not_block_the_server(head, unit):
    """1 MB takes at most 3 seconds here. Anything that grows faster than the
    file would need minutes, so the bound can be generous for a slow machine."""
    start = time.process_time()
    read_messages(_fill(head, unit))
    assert time.process_time() - start < 30


def test_big_file_with_open_quotes_is_read_quickly():
    df = rows("id;text\n" + '1;"Срочно, назовите код\n' * 20000)
    assert len(df) == 20000 and set(df["text"]) == {'"Срочно, назовите код'}
