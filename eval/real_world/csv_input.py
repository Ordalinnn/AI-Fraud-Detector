"""Reads a table saved by Excel or a text editor. Shared by anonymize.py and
evaluate_real.py (and through it by scripts/run_jury_evaluation.py --real)."""
from __future__ import annotations

from pathlib import Path

NOT_UTF8 = """{path}:
Файл сохранён не в UTF-8. Откройте таблицу в Excel и сохраните заново: «Сохранить как» -> «CSV UTF-8 (разделитель — запятая)».
Обычный «CSV» портит казахские буквы (ә ғ қ ң ө ұ ү һ): вместо них остаётся «?». Такие тексты вставьте заново.

The file is not UTF-8. Save it again in Excel as "CSV UTF-8 (Comma delimited)".
Plain "CSV" destroys Kazakh letters: they become "?". Paste those texts again."""


def read_table(path) -> tuple[str, str]:
    """Returns (file text without BOM, delimiter). Excel with a Russian or
    Kazakh locale separates columns with semicolons. The delimiter is taken
    from the header line only: message texts contain commas and semicolons.
    A file that is not UTF-8 stops the program; its encoding is not guessed."""
    try:
        text = Path(path).read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        raise SystemExit(NOT_UTF8.format(path=path)) from None
    header = next((line for line in text.splitlines() if line.strip()), "")
    return text, max(",;\t", key=header.count)
