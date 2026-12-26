"""
Reading the files people upload: a TXT with one message, a CSV with many.

Only the reading is here, no verdict. The rule behind every choice: a letter
or half of a message lost on the way in turns a scam into a calm verdict, so
the text comes in whole, or not at all (None, and the app shows an error).

- decode_text: UTF-8, UTF-16 and the Windows encoding of Russian and Kazakh.
- read_messages: a table as people really save it. Excel with Russian or
  Kazakh settings separates cells with ";", and hand-made files leave commas
  inside a message without quotes. pandas.read_csv makes an index out of the
  first column or fails on such files, so the rows are split here.
"""
from __future__ import annotations

import codecs
import re
from collections import Counter
from itertools import islice
from math import log

import pandas as pd

# Windows-1251 and KZ-1048 differ in 16 bytes: there KZ-1048 has Ә Ғ Қ Ң Ө Ұ
# Ү Һ and cp1251 has Ukrainian, Belarusian, Serbian and Macedonian letters.
# Russian (with ё), і, №, quotes and dashes are the same bytes in both, so
# KZ-1048 is right for Russian and Kazakh alike and nothing has to be guessed.
_WINDOWS = "kz1048"
# How often a letter comes, per thousand, in the project's own Russian and
# Kazakh messages (the larger of the two numbers).
_FREQUENCY = {pair[0]: int(pair[1:]) for pair in (
    "а124 о101 е95 н71 ы70 т67 і65 и64 р55 с47 м43 в42 к40 л39 п39 д38 у32 қ28 б25 ң24 з23 ш21 ь17 я17 ж16 й16 "
    "ч15 г13 ө11 ғ11 ү9 ұ8 ә8 х4 ю5 ц5 ё4 э3 ф3 щ3 ъ1 һ1").split()}
_OTHER_ENCODINGS = ("koi8-r", "iso8859-5", "cp866")
_TYPOGRAPHY = set("«»“”„‘’‚‹›–—…•·№€°±§©®™\u00a0")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd]")

# Column names that say "the message is here", the app's default first.
_MESSAGE_COLUMNS = ("text", "message", "messages", "msg", "sms", "текст", "сообщение", "сообщения", "смс",
                    "текст сообщения", "мәтін", "хабарлама", "хабарламалар", "хабарлама мәтіні", "body", "content")

# A shared server reads these files (up to 5 MB, the app's upload limit), and a
# table beyond this is not a list of messages.
_MAX_COLUMNS = 200
_MAX_ROWS = 300_000
_MAX_ROW_CELLS = 1000
_MAX_TABLE_CELLS = 3_000_000
_QUOTED = r'[ ]*"((?:[^"]++|"")*+)"[ ]*'


def _is_text(text: str) -> bool:
    """No NUL, and at most one odd control character or 2% of them (tabs and
    line ends are not odd; U+FFFD, the mark of a letter already lost, is)."""
    return "\x00" not in text and len(text) - len(_CONTROL.sub("", text)) <= max(1, len(text) // 50)


def _strict(data: bytes, encoding: str) -> str | None:
    try:
        text = data.decode(encoding)
    except UnicodeDecodeError:
        return None
    return text if _is_text(text) else None


def _utf16_without_bom(data: bytes) -> str | None:
    """In UTF-16 every second byte of Latin (00) or Cyrillic (04) text is the
    same, and other encodings hardly have these bytes at all."""
    pairs = len(data) // 2
    little, big = (sum(data[start::2].count(b) for b in (0, 4)) for start in (1, 0))
    if max(little, big) * 2 < pairs or little == big:
        return None
    return _strict(data, "utf-16-le" if little > big else "utf-16-be")


def _reads_better(data: bytes, text: str, encoding: str) -> bool:
    """The letters are clearly more usual ones in this encoding.

    KOI8-R turns "Срочно" into "уТПЮОП" under KZ-1048: all of them letters,
    but rare ones. The sum is a natural logarithm: more than 8 (3000 times
    more likely) is not reached by any single Russian or Kazakh word of the
    project's messages, in small letters or in capitals, and a real message
    is far below zero. A capital after a small letter is a sign too, so then
    4 is enough; alone it proves nothing ("еГов", "сРОЧНО")."""
    better = 0.0
    for byte, times in Counter(data).items():
        ours = bytes([byte]).decode(_WINDOWS, errors="replace").lower()
        if byte > 0x7F and ours in _FREQUENCY:
            theirs = bytes([byte]).decode(encoding, errors="replace").lower()
            better += times * log(_FREQUENCY.get(theirs, 0.1) / _FREQUENCY[ours])
    return better > (4 if re.search("[а-яё][А-ЯЁ]", text) else 8)


def _windows(data: bytes) -> str | None:
    """Every byte but one is some KZ-1048 character, so a successful decoding
    proves nothing: damaged UTF-8 and files from DOS, Unix (KOI8-R) and
    ISO-8859-5 have to be told apart."""
    as_utf8 = Counter(data.decode("utf-8", errors="replace"))
    broken = as_utf8["\ufffd"] - data.count(b"\xef\xbf\xbd")  # that one is a real U+FFFD
    if sum(times for ch, times in as_utf8.items() if ch > "\x7f") - broken > broken:
        return None  # UTF-8 with a damaged place, it would read as "РЎСЂРѕС‡РЅРѕ"
    text = _strict(data, _WINDOWS)
    if text is None:
        return None
    special = {ch: times for ch, times in Counter(text).items() if ch > "\x7f" and ch not in _TYPOGRAPHY}
    foreign = sum(times for ch, times in special.items() if ch.lower() not in _FREQUENCY)
    if foreign > max(1, sum(special.values()) // 10):
        return None
    return None if any(_reads_better(data, text, encoding) for encoding in _OTHER_ENCODINGS) else text


def decode_text(data: bytes) -> str | None:
    """The whole text of a file, or None if it does not look like text.

    Tried in this order: a byte order mark (UTF-8, UTF-16), strict UTF-8,
    UTF-16 without a mark, KZ-1048 (see _WINDOWS). Nothing is ever dropped or
    replaced: a file that cannot be read completely gives None. Line ends
    become "\\n".

    Not told apart from KZ-1048: other languages in a Windows encoding, Mac
    Cyrillic (its small letters are the same, the capitals come out wrong),
    and KOI8-R or ISO-8859-5 with only a word or two of Cyrillic."""
    for bom, encoding in ((codecs.BOM_UTF8, "utf-8"), (codecs.BOM_UTF16_LE, "utf-16-le"),
                          (codecs.BOM_UTF16_BE, "utf-16-be")):
        if data.startswith(bom):
            text = _strict(data[len(bom):], encoding)
            break
    else:
        # UTF-16 Cyrillic without a mark is also valid UTF-8, full of control
        # characters: _strict turns it down and the next reader gets it.
        text = _strict(data, "utf-8")
        if text is None:
            text = _utf16_without_bom(data)
        if text is None:
            text = _windows(data)
    return None if text is None else text.replace("\r\n", "\n").replace("\r", "\n")


def _separator(text: str) -> str | None:
    """The most frequent of tab ; , in the header, None for a single column."""
    header = re.match(r'(?:[^"\n]++|"(?:[^"]++|"")*+")*+', text).group()
    header = re.sub(r'"(?:[^"]++|"")*+"', "", header)
    best = max("\t;,", key=header.count)
    return best if best in header else None


def _records(text: str, sep: str | None):
    """Rows as (whole line, cells), a cell as (start, end, value, quoted).

    A cell is CSV-quoted only if the closing quote is followed by a separator
    or the end of the line. Otherwise ('"Kaspi" сообщает, что…', or a quote
    nobody closed) the quotes belong to the message, and the cell ends where
    an ordinary one does, so it never swallows the next messages.

    One row at a time, and a row is not split beyond _MAX_ROW_CELLS (the last
    cell is then the rest of the line): a file of nothing but separators must
    not fill the memory."""
    stop = re.escape(sep or "")
    quoted = re.compile(_QUOTED + rf"(?=[{stop}\n]|\Z)")
    plain = re.compile(rf"[^{stop}\n]*")
    rest = re.compile(r"[^\n]*")
    blank = re.compile(r"\n*")
    pos = blank.match(text).end()
    while pos < len(text):
        start, cells = pos, []
        while True:
            full = len(cells) == _MAX_ROW_CELLS
            found = None if full else quoted.match(text, pos)
            if found:
                cells.append((pos, found.end(), found.group(1).replace('""', '"'), True))
            else:
                found = (rest if full else plain).match(text, pos)
                cells.append((pos, found.end(), found.group(), False))
            pos = found.end() + 1
            if text[found.end():pos] != sep:
                break
        line = text[start:found.end()]
        if line.strip():
            yield line, cells
        pos = blank.match(text, pos).end()


def _column_names(cells: list) -> list:
    """Clean and unique, as pandas does it: "text", "text.1", "Unnamed: 2"."""
    names, used, repeats = [], set(), Counter()
    for i, (_, _, value, _) in enumerate(cells):
        base = name = value.replace("\ufeff", "").strip() or f"Unnamed: {i}"
        while name in used:
            repeats[base] += 1
            name = f"{base}.{repeats[base]}"
        used.add(name)
        names.append(name)
    return names


def _message_column(names: list, rows) -> int | None:
    """By name; otherwise the column with clearly (twice) the longest cells
    in the rows that fit the header. None if it is not clear."""
    lowered = [name.casefold() for name in names]
    for known in _MESSAGE_COLUMNS:
        if known in lowered:
            return lowered.index(known)
    sizes = [0] * len(names)
    for _, cells in rows:
        if len(cells) == len(names):
            sizes = [size + len(cell[2].strip()) for size, cell in zip(sizes, cells)]
    order = sorted(range(len(names)), key=sizes.__getitem__, reverse=True)
    return order[0] if sizes[order[0]] > 2 * sizes[order[1]] else None


def _unwrap(cells: list, sep: str | None, width: int, column: int | None) -> tuple | None:
    """(line, cells) of a row that Excel wrapped in quotes as a whole.

    Excel with Russian settings sees one cell in a line of a comma file and
    saves it so, with the quotes inside doubled. But a single quoted cell may
    also be just the message ("Срочно, назовите код" without its id), and
    splitting it would lose a part. A cell quoted inside it proves a row.
    Without one, the message column must not be the first, Excel must have had
    a reason for the quotes (a character other than the separator that needs
    them), and no cell may start with a space, as text after a comma does."""
    if width < 2 or len(cells) != 1 or not cells[0][3]:
        return None
    value = cells[0][2]
    records = _records(value, sep)
    inner = next(records, None)
    if inner is None or next(records, None) or not width <= len(inner[1]) <= _MAX_ROW_CELLS:
        return None
    if any(cell[3] for cell in inner[1]):
        return inner
    reason = any(ch in value for ch in '";,\t\n' if ch != sep)
    return inner if column and reason and not any(c[2].startswith(" ") for c in inner[1][:column + 1]) else None


def _fit(text: str, line: str, cells: list, width: int, column: int | None, spaced: bool) -> list:
    """The cells of one row under the header (the rules of read_messages)."""
    if column is not None and len(cells) > _MAX_ROW_CELLS:
        return [line if i == column else "" for i in range(width)]
    values = [cell[2] for cell in cells]
    extra = max(0, len(cells) - width)
    if column is None:
        return [line] * width if extra else values + [""] * (width - len(values))
    if extra and column == width - 1 and not any(v.strip() for v in values[width:]):
        return values[:width]
    end = column + 1 + extra
    while not spaced and end < len(cells) and not cells[end][3] and re.match(r" .*[^\W\d_]", values[end]):
        end += 1
    if end > column + 1:
        values[column:end] = [text[cells[column][0]:cells[end - 1][1]]]
    return values + [""] * (width - len(values))


def read_messages(data: bytes, column: str | None = None) -> pd.DataFrame | None:
    """A CSV file as a table of strings, or None if it has no readable text
    or is too large to be a list of messages (over 200 columns or 300,000
    lines).

    The first line is the header, and the separator (tab, ";" or ",") is taken
    from it. Empty cells are "", numbers stay as written, blank lines are
    skipped.

    One column: every line is one whole message with its commas and
    semicolons. Properly quoted cells are read as CSV.

    Several columns: a message with an unquoted separator gives a row too many
    cells, and the pieces are put back into the message column. That is
    `column`, the name of the column that will be checked, if the header has
    it; otherwise a column with a known name, or the one with clearly the
    longest cells. Only this column is safe from losses. The pieces go back
    exactly as written:
    - cells before that column stay, the last cells go to the columns after
      it, and everything between is the message. In doubt a neighbour's cell
      ends up in the message, never a piece of the message in a neighbour;
    - if the message column is not clear, every cell of the row gets the whole
      line;
    - empty extra cells after a last message column are only padding;
    - a cell after the message that starts with a space and has letters is
      also a piece of it ("код, спасибо"), even when the row has no extra
      cells, unless the header itself has spaces after its separators;
    - a row that is one quoted cell with a whole row inside (a comma file saved
      again by Excel with Russian settings) is read as the row inside;
    - a line that ends before the message column continues the message of the
      row above (a line break without quotes). Without such a row, or if the
      line is one quoted cell, it is a message of its own."""
    text = decode_text(data)
    if text is None or not text.strip():
        return None
    blank = re.match(r"(?:[^\S\n]*+\n)*+", text)  # lines above the header
    text = text[blank.end():]
    sep = _separator(text)
    header, head = next(_records(text, sep))
    if len(head) > _MAX_COLUMNS:
        return None
    names = _column_names(head)
    width = len(names)
    if column is not None and column.strip() in names:
        message = names.index(column.strip())
    else:
        message = _message_column(names, islice(_records(text, sep), 1, _MAX_ROWS)) if width > 1 else 0
    spaced = sep is not None and f"{sep} " in header

    table = [[] for _ in names]  # by columns
    continued = {}  # row number: the lines to add to its message
    open_row = False  # the row above has a message that a line may continue
    for number, (line, cells) in enumerate(islice(_records(text, sep), 1, None), start=1):
        if number > _MAX_ROWS or number * width > _MAX_TABLE_CELLS:
            return None
        source = text
        inner = _unwrap(cells, sep, width, message)
        if inner:
            source, (line, cells) = cells[0][2], inner
        if message is None or len(cells) > message:
            row = _fit(source, line, cells, width, message, spaced)
            open_row = message is not None and bool(row[message].strip())
        else:
            alone = len(cells) == 1 and cells[0][3]
            if open_row and not alone:
                continued.setdefault(len(table[0]) - 1, []).append(line)
                continue
            row = [""] * width
            row[message] = cells[0][2] if alone else line
            open_row = False
        for cells_of_column, cell in zip(table, row):
            cells_of_column.append(cell)
    for number, lines in continued.items():
        table[message][number] = "\n".join([table[message][number], *lines])
    return pd.DataFrame(dict(zip(names, table)), columns=names, dtype=str)
