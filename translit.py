"""
Russian or Kazakh written in Latin letters -> Cyrillic, so that the models
(trained on Cyrillic and English text) can read it.

    "Vasha karta zablokirovana, srochno soobshchite kod"
 -> "Ваша карта заблокирована, срочно сообщите код"
    "Sizdiñ kartañız buğattaldı"          (Kazakh Latin alphabet, 2021)
 -> "Сіздің картаңыз бұғатталды"

Applied after text_normalize.normalize_text, before the rule features and
the text models, on the site (fraud_logic / fraud_model) and, line by line
the same, in the browser extension and the offline phone page
(browser-extension/translit.js; tests check both give the same text).
The Android app does not use it yet (its own TextNormalizer.kt and only
the char model).

When a message is converted
---------------------------
Only when its Latin words read as Russian or Kazakh: among the Latin words
of 3+ letters (links, e-mails, @names and brand names like Kaspi or
WhatsApp left out), at least MIN_HITS are common Russian/Kazakh words
(RU_WORDS / KZ_WORDS, compared through a spelling-blind key, so "vasha",
"vaša" and "vascha" all find "ваша"), they are at least MIN_SHARE of
those words, and more than the common English words (EN_WORDS) among
them. An English message is never converted: a word that is also an
English word counts as English. Nothing in the training data is Russian
or Kazakh in Latin letters, and no training text is converted (a test
checks it), so the trained models are the same with or without this step.

How a word is converted
-----------------------
A word whose key is in the word lists becomes that word, spelled right.
Any other Latin word is converted letter by letter: the usual Russian
transliterations (zh, kh, ts, ch, sh, shch/sch, ya/ja, yu/ju, y/j, ')
or, when the message is Kazakh, the 2021 Kazakh Latin letters
(ä ğ ı ñ ö ş ū ü, q, j) and the informal ones (sh, ch, zh, gh, y).
Links, e-mails, @names and brand names stay as they are.

Written so that it ports as-is to JavaScript: no regular expressions over
non-ASCII text, every character class spelled out below.
"""
from __future__ import annotations

from translit_words import TRAIN_EN, TRAIN_KZ, TRAIN_RU

# =========================
# CHARACTER CLASSES (same in translit.js)
# =========================
# Python's str.isspace() for str, spelled out
_WS = set("\t\n\x0b\x0c\r\x1c\x1d\x1e\x1f \x85\xa0\u1680\u2028\u2029\u202f\u205f\u3000") | {
    chr(c) for c in range(0x2000, 0x200B)}
APOSTROPHES = set("'\u2019\u02bc`")
_VOWELS_CYR = set("аеёиоуыэюяәіөұү")
_KZ_CYR = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
_KZ_LATIN_MARKS = set("äğıñöşūüÄĞIÑÖŞŪÜ") - {"I"}  # "I" is plain Latin
_TLDS = ("ru", "kz", "com", "net", "org", "info", "xyz", "top", "site", "online", "live", "icu",
         "click", "by", "ua", "io", "me", "co", "uz", "kg", "su", "ly", "gl", "cc", "pro", "biz")


def _is_latin(ch: str) -> bool:
    # same as text_normalize._is_latin
    o = ord(ch)
    return (0x41 <= o <= 0x5A) or (0x61 <= o <= 0x7A) or (0xC0 <= o <= 0x24F and o not in (0xD7, 0xF7))


def _is_cyrillic(ch: str) -> bool:
    return 0x0400 <= ord(ch) <= 0x052F


def _is_ascii_alnum(ch: str) -> bool:
    o = ord(ch)
    return (0x30 <= o <= 0x39) or (0x61 <= o <= 0x7A) or (0x41 <= o <= 0x5A)


# =========================
# WORD LISTS
# =========================
# Common Russian and Kazakh words (function words, family and everyday
# words, and the words of fraud_logic's keyword lists), written from
# general knowledge of the languages - not from any test message - plus
# the words of 3+ letters seen 3+ times in the training messages (jury test
# excluded; translit_words.py, scripts/make_translit_words.py). Used to
# tell a Russian/Kazakh message in Latin letters from an English one, and
# to spell those words right. EN_WORDS: common English words, plus those
# seen twice in the English training messages.
RU_WORDS = """
ваш ваша ваше вашу вашей вашего вашем ваши вашим ваших вам вас вами это этот эта эту этого этом этой
эти этих что чтобы как если уже только или для при без через после перед сейчас сегодня завтра вчера
здесь тут там все всё всех всем мне меня мной тебе тебя тобой нам нас наш наша нашей наши она они оно
его ему ней них был была было были будет будут будем есть нет можно нужно надо пожалуйста спасибо
привет здравствуйте уважаемый уважаемая клиент клиенту клиента срочно быстро немедленно код кода коды
кодом пароль пароля карта карту карты карте картой картам счет счёт счета счете счету перевод перевода
переведите переведи переводите деньги денег деньгами тенге рублей сумма сумму суммы звоните позвоните
перезвоните перезвони позвони звонок сообщите сообщи назовите скажите скажи отправьте отправь пришлите
пришли перейдите перейди ссылке ссылку ссылка ссылки выиграли выигрыш приз подарок бонус заблокирована
заблокирован заблокированы блокировка мама мамочка папа сынок доченька дочь сын друг брат сестра бабушка
дедушка помоги помогите займи одолжи верну долг банка банке банк служба безопасности сотрудник
сотрудники полиция полиции подтвердите подтверждения подтверждение данные данных номер номера телефон
телефона телефону сообщение сообщения смс получили получить получите оплатить оплата оплатите оплату
штраф штрафа доставка доставки посылка посылку заказ заказа работа работу доход кредит кредита оформлен
оформить мошенники мошенников приложение установите скачайте проверка срок дней день часа часов минут
очень хорошо ладно давай когда где куда почему потому тоже еще ещё просто вечером утром дома домой
приду буду могу можешь хочу знаю сделать сказать купить купи хлеб школа школу урок аккаунт доступ
личный кабинет вход войдите введите данные паспорт удостоверение личности иин компенсация выплата
выплаты ваучер акция кешбэк вклад инвестиции прибыль заработок участие голосование проголосуйте конкурс
""".split()

KZ_WORDS = """
сіз сіздің сізге сізді сізден біз біздің бізге бізді сен сенің саған сені маған менің мені оның бұл осы
сол және үшін емес жоқ қазір керек болады болды болса бар бір екі үш картаңыз картаңызды картаңызға
картаңыздан картаға картасы нөміріңіз нөмір нөмірін нөміріңізді кодты кодын кодыңызды код ақша ақшаны
ақшаңыз аударыңыз аударып аудар жіберіңіз жібер жіберші жіберіп айтыңыз айтшы айт айтпаңыз сілтеме
сілтемеге сілтемені өтіңіз басыңыз құрметті клиент клиенті мама апа аға әке ана әже ата балам қызым ұлым
бауырым рахмет сәлем сәлеметсіз тез шұғыл бұғатталды бұғатталған жабылады ұтыс сыйлық сыйлығы ұтып
алдыңыз алу төлеу төлеңіз төлем төлемі банк банктің банкінің қауіпсіздік қауіпсіздігі қызметі
қызметкері хабарласыңыз хабарлама хабарламаны телефон телефонға уақыт бүгін ертең кешке үйге келемін
барамын жақсы иә қалай неге кім қайда ешкімге бермеңіз өтінемін көмектесіңіз көмек қарызға қарыз берші
біреу деректер деректеріңізді растау растаңыз жеке куәлік ұялы байланыс қосымша қосымшаны орнатыңыз
жүктеп ұпай бонус акция айыппұл айыппұлды мерзімі тексеру тексеріңіз жеңімпаз ұтыңыз шот шотыңыз
""".split()

# Common English words, so that an English message is never converted.
EN_WORDS = set("""
the you your yours and are for not but this that with have has had will would can could should get got
just what when where who why how all any some from they them their there here then than been being was
were did does done dont don't cant can't wont won't im i'm its it's youre you're our ours out about call
now free text txt reply send sent please pls plz thanks thank thx okay yes yeah yea know like love time
good day today tomorrow tonight night home see want need come going gonna wanna back still well only
also very much more one two new sorry hope think tell make take give said say way work him her his she
hey hello dear lol haha after before again really sure right too over into doing nice great happy money
account bank card code link click win won prize cash claim mobile phone number message msg week month
year help check let may might must hai lor lar wat wif dun cos coz den nite gud ard oso nah yup ltd
customer service urgent verify verification password pin details transfer payment pay paid deliver
delivery parcel package order sms otp security secure update login online offer gift bonus reward
award winner selected congratulations contact today stop end box apply rate rates per min mins
""".split()) | set(TRAIN_EN)

# Latin words that appear inside Russian/Kazakh training messages (brands,
# abbreviations): the models know them in Latin letters, so they are kept.
KEEP_WORDS = set("""
bank halyk kaspi sms qr jusan egov forte tinkoff sberbank rbk freedom altyn bcc bereke fortebank mobile
telegram whatsapp home credit netflix windows apk cvv post boxberry google binance amazon linkedin fedex
airdrop microsoft apple icloud golos video seed ip metamask nft wifi spotify youtube premium prime pay
disney plus instagram facebook tiktok gmail ebay dhl steam magnum cloudflare pos gold red temu iphone
kcell tele technodom starbucks glovo kzt twitter chrome nfc huawei samsung galaxy wolt sulpak meloman
otp pin cvc iban id sim kz usd eur gov wildberries ozon olx krisha kolesa beeline activ altel visa
mastercard homebank kazpost store play market app android viber imo zoom skype anydesk rustdesk
teamviewer
""".split())

# Short words: never counted for the decision (too easy to meet by chance in
# English), only spelled right once a message is converted.
RU_SHORT = "я ты мы вы он на не по за от до из в с к у о и а но да же ли бы ну вот так их им мой моя твой свой то".split()
KZ_SHORT = "мен сен ол біз да де та те ма ме ба бе па пе не иә".split()

MIN_HITS = 2
MIN_SHARE = 0.3

# =========================
# SPELLING-BLIND KEY
# =========================
_CYR_KEY = {
    "а": "a", "ә": "a", "б": "b", "в": "v", "г": "g", "ғ": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "Z", "з": "z", "и": "i", "і": "i", "й": "i", "к": "k", "қ": "k", "л": "l", "м": "m",
    "н": "n", "ң": "n", "о": "o", "ө": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ұ": "u", "ү": "u", "ф": "f", "х": "h", "һ": "h", "ц": "c", "ч": "C", "ш": "S", "щ": "S",
    "ъ": "", "ы": "i", "ь": "", "э": "e", "ю": "iu", "я": "ia",
}
# accented Latin letters -> plain or key letter (lower case)
_LAT_FOLD = {
    "ä": "a", "ğ": "g", "ı": "i", "ñ": "n", "ö": "o", "ş": "S", "ū": "u", "ü": "u", "ç": "C",
    "ž": "Z", "š": "S", "č": "C", "é": "e", "è": "e", "ë": "e", "ê": "e", "á": "a", "à": "a",
    "â": "a", "í": "i", "ì": "i", "î": "i", "ï": "i", "ó": "o", "ò": "o", "ô": "o", "ú": "u",
    "ù": "u", "û": "u", "ý": "i",
}
# longest first; the ones that differ by language are added in _KEY_STEPS
_KEY_COMMON = [("shch", "S"), ("sch", "S"), ("sh", "S"), ("ch", "C"), ("zh", "Z"), ("kh", "h"),
               ("ts", "c"), ("tc", "c"), ("gh", "g"), ("ya", "ia"), ("yu", "iu"), ("yo", "e")]
_KEY_STEPS = {
    "ru": _KEY_COMMON + [("ja", "ia"), ("ju", "iu"), ("jo", "e"), ("je", "e"), ("j", "i"),
                         ("y", "i"), ("x", "ks"), ("q", "k")],
    "kz": _KEY_COMMON + [("j", "Z"), ("y", "i"), ("x", "ks"), ("q", "k")],
}


def _post_key(k: str) -> str:
    k = k.replace("sC", "S").replace("ts", "c")
    out = []
    for c in k:
        if not out or out[-1] != c:
            out.append(c)
    return "".join(out)


def cyr_key(word: str) -> str:
    return _post_key("".join(_CYR_KEY.get(c, c) for c in word.lower()))


def _replace_greedy(s: str, steps) -> str:
    out = []
    i = 0
    while i < len(s):
        for src, dst in steps:
            if s.startswith(src, i):
                out.append(dst)
                i += len(src)
                break
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


_KZ_APOS_KEY = [("s'", "S"), ("c'", "C")]  # 2017-18 Kazakh Latin: s' = ш, c' = ч


def latin_key(word: str, lang: str) -> str:
    w = word.lower()
    if lang == "kz":
        w = _replace_greedy(w, _KZ_APOS_KEY)
    w = "".join("" if c in APOSTROPHES else _LAT_FOLD.get(c, c) for c in w)
    return _post_key(_replace_greedy(w, _KEY_STEPS[lang]))


def _lexicon(words) -> dict:
    lex = {}
    for w in words:  # the first word of a key wins
        lex.setdefault(cyr_key(w), w)
    return lex


RU_LEXICON = _lexicon(RU_WORDS + RU_SHORT + TRAIN_RU)
KZ_LEXICON = _lexicon(KZ_WORDS + KZ_SHORT + TRAIN_KZ)

# =========================
# LETTER-BY-LETTER CONVERSION
# =========================
_RU_STEPS = [("shch", "щ"), ("sch", "щ"), ("sh", "ш"), ("ch", "ч"), ("zh", "ж"), ("kh", "х"), ("ts", "ц"),
             ("ya", "я"), ("ja", "я"), ("yu", "ю"), ("ju", "ю"), ("yo", "е"), ("jo", "е"), ("je", "е")]
_KZ_STEPS = [("s'", "ш"), ("c'", "ч"), ("a'", "ә"), ("o'", "ө"), ("u'", "ү"), ("g'", "ғ"), ("n'", "ң"),
             ("i'", "і"), ("sh", "ш"), ("ch", "ч"), ("zh", "ж"), ("kh", "х"), ("ts", "ц"), ("gh", "ғ"),
             ("ya", "я"), ("yu", "ю"), ("yo", "е")]
_SINGLE = {
    "a": "а", "b": "б", "c": "ц", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "х", "i": "и", "k": "к",
    "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "q": "к", "r": "р", "s": "с", "t": "т", "u": "у",
    "v": "в", "w": "в", "x": "кс", "z": "з", "j": "й", "y": "ы",
    "ä": "а", "ğ": "г", "ı": "ы", "ñ": "н", "ö": "о", "ş": "ш", "ū": "у", "ü": "у", "ç": "ч", "ž": "ж",
    "š": "ш", "č": "ч", "é": "е", "è": "е", "ë": "е", "ê": "е", "á": "а", "à": "а", "â": "а", "í": "и",
    "ì": "и", "î": "и", "ï": "и", "ó": "о", "ò": "о", "ô": "о", "ú": "у", "ù": "у", "û": "у", "ý": "ы",
}
_KZ_SINGLE = {**_SINGLE, "ä": "ә", "ğ": "ғ", "ñ": "ң", "ö": "ө", "ū": "ұ", "ü": "ү", "i": "і", "j": "ж",
              "q": "қ", "í": "і", "ì": "і", "î": "і", "ï": "і"}


def _convert_letters(w: str, lang: str, kz2021: bool) -> str:
    """w: lower-case Latin word (may hold apostrophes)."""
    steps = _KZ_STEPS if lang == "kz" else _RU_STEPS
    single = _KZ_SINGLE if lang == "kz" else _SINGLE
    out = []
    i = 0
    n = len(w)
    while i < n:
        for src, dst in steps:
            if w.startswith(src, i):
                out.append(dst)
                i += len(src)
                break
        else:
            c = w[i]
            if c in APOSTROPHES:
                out.append("" if lang == "kz" else "ь")
            elif c == "y":
                if lang == "kz":
                    out.append("й" if kz2021 else "ы")
                else:
                    out.append("й" if out and out[-1] in _VOWELS_CYR else "ы")
            elif c == "e" and lang == "ru" and i == 0 and i + 1 < n and w[i + 1] in "tkl":
                out.append("э")  # это, экран, электронный
            else:
                out.append(single.get(c, c))
            i += 1
    return "".join(out)


def _recase(src: str, out: str) -> str:
    letters = [c for c in src if c not in APOSTROPHES]
    if len(letters) > 1 and all(c.isupper() for c in letters):
        return out.upper()
    if letters and letters[0].isupper() and out:
        return out[0].upper() + out[1:]
    return out


def _convert_word(w: str, lang: str, kz2021: bool) -> str:
    low = w.lower()
    first, second = (KZ_LEXICON, RU_LEXICON) if lang == "kz" else (RU_LEXICON, KZ_LEXICON)
    for lex, key_lang in ((first, lang), (second, "ru" if lang == "kz" else "kz")):
        hit = lex.get(latin_key(low, key_lang))
        if hit is not None:
            return _recase(w, hit)
    return _recase(w, _convert_letters(low, lang, kz2021))


# =========================
# TOKENS
# =========================
def _protected_chunk(chunk: str) -> bool:
    """A link, address, e-mail or @name: never converted."""
    low = chunk.lower()
    if "://" in low or low.startswith("www.") or "@" in low or ("." in low and "/" in low):
        return True
    for k in range(1, len(low) - 1):
        if low[k] == "." and _is_ascii_alnum(low[k - 1]):
            for tld in _TLDS:
                end = k + 1 + len(tld)
                if low.startswith(tld, k + 1) and (end >= len(low) or not _is_ascii_alnum(low[end])):
                    return True
    return False


def _words(text: str):
    """[(start, end)] of the Latin words outside protected chunks. A word is
    a run of Latin letters; an apostrophe right after a letter belongs to
    it ("den'gi", "pozvonit'")."""
    out = []
    i, n = 0, len(text)
    while i < n:
        if text[i] in _WS:
            i += 1
            continue
        j = i
        while j < n and text[j] not in _WS:
            j += 1
        if not _protected_chunk(text[i:j]):
            k = i
            while k < j:
                if _is_latin(text[k]):
                    s = k
                    while k < j and (_is_latin(text[k]) or (text[k] in APOSTROPHES and k > s)):
                        k += 1
                    out.append((s, k))
                else:
                    k += 1
        i = j
    return out


def _bare(word: str) -> str:
    return "".join(c for c in word.lower() if c not in APOSTROPHES)


def analyse(text: str) -> dict:
    """Why a message is (not) converted: the counts behind the decision."""
    text = "" if text is None else str(text)
    spans = _words(text)
    counted = hits = ru = kz = en = 0
    for s, e in spans:
        w = text[s:e]
        bare = _bare(w)
        if len(bare) < 3 or bare in KEEP_WORDS:
            continue
        counted += 1
        low = w.lower().replace("\u2019", "'").replace("\u02bc", "'").replace("`", "'")
        if low in EN_WORDS or bare in EN_WORDS:
            en += 1
            continue
        r = latin_key(w, "ru") in RU_LEXICON
        k = latin_key(w, "kz") in KZ_LEXICON
        if r or k:
            hits += 1
            ru += int(r)
            kz += int(k)
    kz_marks = any(c in _KZ_LATIN_MARKS or c in _KZ_CYR for c in text)
    lang = "kz" if (kz > ru or (kz_marks and kz >= ru)) else "ru"
    convert = hits >= MIN_HITS and hits >= MIN_SHARE * counted and hits > en
    return {"convert": convert, "lang": lang, "words": counted, "hits": hits, "ru": ru, "kz": kz, "en": en,
            "kz2021": lang == "kz" and any(c in _KZ_LATIN_MARKS for c in text)}


def detransliterate(text) -> str:
    """The message with its Latin words in Cyrillic if it is Russian or
    Kazakh written in Latin letters; otherwise the message unchanged."""
    if text is None:
        return ""
    text = str(text)
    a = analyse(text)
    if not a["convert"]:
        return text
    out = []
    last = 0
    for s, e in _words(text):
        w = text[s:e]
        out.append(text[last:s])
        out.append(w if _bare(w) in KEEP_WORDS else _convert_word(w, a["lang"], a["kz2021"]))
        last = e
    out.append(text[last:])
    return "".join(out)


def is_translit(text) -> bool:
    return analyse(text)["convert"]
