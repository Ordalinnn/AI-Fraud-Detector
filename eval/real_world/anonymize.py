"""
Masks personal data in collected messages BEFORE they are shared or
committed. Run it on every file; then still read every row yourself - no
regex catches every name.

    python eval/real_world/anonymize.py raw/my_messages.csv data/my_messages.csv
    python eval/real_world/anonymize.py in.csv out.csv --names my_names.txt  # extra names to mask

What is masked (the model does not need any of it):
  e-mails                 -> [EMAIL]
  card numbers (13-19 digits, also with spaces/dashes or ** masking) -> [CARD]
  KZ IBAN / account (KZ + 18 chars)                              -> [ACCOUNT]
  IIN / BIN (exactly 12 digits)                                  -> [IIN]
  phone numbers: +7 / 8 / 7 formats, brackets, spaces, dashes,
  other international +<country> numbers                        -> [PHONE]
  names after greetings ("Здравствуйте, Айгуль", "Сәлем Арман",
  "Dear John"), "Айгуль С." transfer style, and any --names      -> [NAME]
  URL paths and query strings (tracking ids, tokens)             -> domain kept, path -> /[PATH]

What is KEPT on purpose: the URL domain (e.g. kaspi-bonus.xyz) - it is one of
the strongest scam signals; amounts; short codes like "1414".

The script never prints message texts, only how many items it masked.
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from csv_input import read_table  # noqa: E402

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# scheme or www URL, or a bare domain followed by a path
_URL = re.compile(
    r"(?i)\b((?:https?://|www\.)[^\s/?#<>\"']+|[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,24}(?=[/?#]))"
    r"([/?#][^\s<>\"']*)?"
)
_IBAN = re.compile(r"(?i)\bKZ\d{2}(?:\s?[A-Z0-9]{4}){4}[A-Z0-9]{0,2}\b")
# 13-19 digits in groups (spaces/dashes), allowing '*' / 'x' / '•' masking inside
_CARD = re.compile(r"(?<![\d*])(?:[\d*xX•]{4}[ -]?){3}[\d*xX•]{1,7}(?![\d*])")
_IIN = re.compile(r"(?<!\d)\d{12}(?!\d)")
_PHONE = re.compile(
    r"(?<![\w+])(?:"
    r"(?:\+7|8|7)[\s-]?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}"   # KZ/RU: +7 701 123 45 67, 8(701)123-45-67
    r"|\+\d{1,3}[\s-]?(?:\(?\d{1,4}\)?[\s-]?){2,5}\d{2,4}"            # other international
    r")(?!\d)"
)
_NAME_WORD = r"[A-ZА-ЯЁӘҒҚҢӨҰҮҺІ][a-zа-яёәғқңөұүһі]+"
_GREETING = re.compile(
    r"(?i:\b(здравствуйте|привет|добрый день|добрый вечер|доброе утро|уважаемая|уважаемый|"
    r"дорогая|дорогой|сәлем|сәлеметсіз бе|құрметті|қымбатты|dear|hi|hello|hey))"
    r"(,?\s+)(" + _NAME_WORD + r"(?:\s+" + _NAME_WORD + r")?)"
)
_NAME_INITIAL = re.compile(r"\b(" + _NAME_WORD + r")\s+([A-ZА-ЯЁӘҒҚҢӨҰҮҺІ])\.")  # "Айгуль С."
# capitalised words after greetings that are not names
_NOT_NAMES = {"Клиент", "Клиенты", "Customer", "Customers", "Client", "Пользователь", "User", "Мама", "Папа",
              "Kaspi", "Halyk", "Банк", "Bank", "Все", "All", "There", "Team", "Друзья", "Friends", "Ата-ана"}


def _mask_names(text: str, extra_names: list[str], counts: Counter) -> str:
    def greet(m):
        words = m.group(3).split()
        if words[0] in _NOT_NAMES:
            return m.group(0)
        counts["NAME"] += 1
        return f"{m.group(1)}{m.group(2)}[NAME]"

    text = _GREETING.sub(greet, text)

    def initial(m):
        if m.group(1) in _NOT_NAMES:
            return m.group(0)
        counts["NAME"] += 1
        return "[NAME]"

    text = _NAME_INITIAL.sub(initial, text)
    for name in extra_names:
        pat = re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)", re.IGNORECASE)
        text, n = pat.subn("[NAME]", text)
        counts["NAME"] += n
    return text


def anonymize_text(text: str, extra_names: list[str] | None = None, counts: Counter | None = None) -> str:
    """Returns `text` with personal data replaced by [EMAIL]/[CARD]/[ACCOUNT]/
    [IIN]/[PHONE]/[NAME] and URL paths cut to the domain."""
    counts = Counter() if counts is None else counts
    if not isinstance(text, str) or not text:
        return text
    # 1) e-mails first (their domain must not be taken for a URL)
    text, n = _EMAIL.subn("[EMAIL]", text)
    counts["EMAIL"] += n

    # 2) URLs: keep the domain, drop path/query; protect them from the digit rules below
    urls: list[str] = []

    def url(m):
        host, path = m.group(1), m.group(2)
        if path and path not in ("/",):
            counts["URL_PATH"] += 1
            kept = host + "/[PATH]"
        else:
            kept = host + (path or "")
        urls.append(kept)
        return f"\x00{len(urls) - 1}\x00"

    text = _URL.sub(url, text)

    # 3) numbers, longest/most specific first
    for label, pat in (("ACCOUNT", _IBAN), ("CARD", _CARD), ("IIN", _IIN), ("PHONE", _PHONE)):
        def sub(m, label=label):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if label == "CARD" and digits < 4:  # e.g. "xxxx xxxx" without digits is not a card
                return m.group(0)
            counts[label] += 1
            return f"[{label}]"
        text = pat.sub(sub, text)

    # 4) names
    text = _mask_names(text, extra_names or [], counts)

    # restore URLs
    return re.sub(r"\x00(\d+)\x00", lambda m: urls[int(m.group(1))], text)


def anonymize_file(src: Path, dst: Path, column: str = "text", extra_names: list[str] | None = None) -> Counter:
    counts: Counter = Counter()
    table, delimiter = read_table(src)
    reader = csv.DictReader(io.StringIO(table, newline=""), delimiter=delimiter)
    if column not in (reader.fieldnames or []):
        raise SystemExit(f"{src}: no column '{column}' (columns: {reader.fieldnames})")
    rows = list(reader)
    fields = reader.fieldnames
    for row in rows:
        row[column] = anonymize_text(row[column], extra_names, counts)
        counts["rows"] += 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    # the input's own delimiter, so the reviewer's Excel opens it in columns;
    # always UTF-8, with a BOM so Excel shows Kazakh letters correctly
    with open(dst, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter=delimiter)
        w.writeheader()
        w.writerows(rows)
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--column", default="text")
    ap.add_argument("--names", type=Path, help="text file, one extra name per line, to mask everywhere")
    args = ap.parse_args(argv)
    if args.src.resolve() == args.dst.resolve():
        raise SystemExit("write to a new file; keep the raw file out of git (raw/ is gitignored)")
    names = []
    if args.names:
        names = [n.strip() for n in args.names.read_text(encoding="utf-8").splitlines() if n.strip()]
    counts = anonymize_file(args.src, args.dst, args.column, names)
    print(f"{counts.pop('rows', 0)} rows -> {args.dst}; masked: " +
          (", ".join(f"{k}={v}" for k, v in sorted(counts.items()) if v) or "nothing"))
    print("Now READ every row: names, addresses, school/company names are not all caught automatically.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
