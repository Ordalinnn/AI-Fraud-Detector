"""
Mechanical Latin-script copies of Russian and Kazakh messages, for
scripts/eval_latin_script.py (reports/latin_script/REPORT_RU.md).

People write Russian and Kazakh in Latin letters: an SMS in Latin letters
holds 160 characters instead of 70, Kazakh is moving to a Latin alphabet
(2021 version), and some phones have no Cyrillic keyboard. These functions
turn a Cyrillic message into such a copy, deterministically, with one of
six conventions fixed BEFORE the de-transliteration step (translit.py) was
written (pre-registered in reports/latin_script/REPORT_RU.md):

  ru_bgn       Russian, BGN/PCGN-like:   ж zh, х kh, ц ts, щ shch, й y, ы y, ь ', ю yu, я ya
  ru_chat      Russian, informal chat:   х h, ц c, щ sch, й j, ь/ъ dropped, ю ju, я ja, ё jo
  ru_icao      Russian, ICAO 9303 (passports since 2013): й i, ъ ie, ю iu, я ia, ё e
  kz_2021      Kazakh, 2021 Latin alphabet with diacritics: ә ä, ғ ğ, қ q, ң ñ, ө ö,
               ұ ū, ү ü, ы ı, ш ş, ч ç, ж j, й y
  kz_chat      Kazakh, informal Latin without diacritics: ә a, ғ g, қ k, ң n, ө o,
               ұ/ү u, ы y, ш sh, ж zh
  mix          every Cyrillic word kept or turned into Latin with probability 1/2
               (ru_bgn for Russian, kz_chat for Kazakh), seeded per message

Only Cyrillic letters change; digits, punctuation, Latin words and links
stay as they are. ru_icao and kz_2021 were NOT used while translit.py was
developed (on training messages only), so they show how it copes with a
convention it was not tuned on.
"""
from __future__ import annotations

import random

_COMMON = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "з": "z", "и": "i", "к": "k",
    "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "ч": "ch", "ш": "sh", "э": "e",
    # Kazakh letters, written as their nearest Latin letter in the Russian conventions
    "ә": "a", "ғ": "g", "қ": "k", "ң": "n", "ө": "o", "ұ": "u", "ү": "u", "һ": "h", "і": "i",
}

TABLES = {
    "ru_bgn": {**_COMMON, "ё": "yo", "ж": "zh", "й": "y", "х": "kh", "ц": "ts", "щ": "shch",
               "ъ": "", "ы": "y", "ь": "'", "ю": "yu", "я": "ya"},
    "ru_chat": {**_COMMON, "ё": "jo", "ж": "zh", "й": "j", "х": "h", "ц": "c", "щ": "sch",
                "ъ": "", "ы": "y", "ь": "", "ю": "ju", "я": "ja"},
    "ru_icao": {**_COMMON, "ё": "e", "ж": "zh", "й": "i", "х": "kh", "ц": "ts", "щ": "shch",
                "ъ": "ie", "ы": "y", "ь": "", "ю": "iu", "я": "ia"},
    "kz_2021": {**_COMMON, "ә": "ä", "ғ": "ğ", "қ": "q", "ң": "ñ", "ө": "ö", "ұ": "ū", "ү": "ü",
                "һ": "h", "і": "i", "ё": "io", "ж": "j", "й": "y", "х": "h", "ц": "ts", "ч": "ç",
                "ш": "ş", "щ": "şş", "ъ": "", "ы": "ı", "ь": "", "ю": "iu", "я": "ia"},
    "kz_chat": {**_COMMON, "ё": "yo", "ж": "zh", "й": "i", "х": "h", "ц": "ts", "щ": "sh",
                "ъ": "", "ы": "y", "ь": "", "ю": "yu", "я": "ya"},
}
CONVENTIONS = ["ru_bgn", "ru_chat", "ru_icao", "kz_2021", "kz_chat", "mix"]
RU_CONVENTIONS = ["ru_bgn", "ru_chat", "ru_icao", "mix"]
KZ_CONVENTIONS = ["kz_2021", "kz_chat", "mix"]
# conventions translit.py was developed on (training messages only)
DEV_CONVENTIONS = ["ru_bgn", "ru_chat", "kz_chat", "mix"]
HELD_OUT_CONVENTIONS = ["ru_icao", "kz_2021"]


def _is_cyr(ch: str) -> bool:
    return 0x0400 <= ord(ch) <= 0x052F


def _letter(ch: str, prev: str, nxt: str, table: dict) -> str:
    low = ch.lower()
    if low not in table:
        return ch
    out = table[low]
    if ch == low or not out:
        return out
    # upper case: "Ш" -> "Sh", but "ШАШ" -> "SHASH"
    if (nxt and nxt.isupper()) or (prev and prev.isupper() and not (nxt and nxt.isalpha())):
        return out.upper()
    return out[0].upper() + out[1:]


def _convert(s: str, table: dict) -> str:
    return "".join(_letter(c, s[i - 1] if i else "", s[i + 1] if i + 1 < len(s) else "", table)
                   for i, c in enumerate(s))


def transliterate(text: str, convention: str, is_kazakh: bool = False, seed: int = 0) -> str:
    """The message in Latin letters (see the module docstring)."""
    text = "" if text is None else str(text)
    if convention != "mix":
        return _convert(text, TABLES[convention])
    table = TABLES["kz_chat" if is_kazakh else "ru_bgn"]
    rng = random.Random(seed)
    out, word = [], []

    def flush():
        if word:
            w = "".join(word)
            if rng.random() < 0.5:
                w = _convert(w, table)
            out.append(w)
            word.clear()

    for c in text:
        if _is_cyr(c):
            word.append(c)
        else:
            flush()
            out.append(c)
    flush()
    return "".join(out)


def conventions_for(language: str) -> list[str]:
    """Russian messages get the Russian conventions, Kazakh ones the Kazakh."""
    return KZ_CONVENTIONS if str(language).lower() in ("kz", "kk") else RU_CONVENTIONS
