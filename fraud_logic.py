"""
Pure, Streamlit-independent fraud-detection logic.

This module deliberately has zero dependency on Streamlit (or on anything
that needs a running app/session) so it can be imported directly in unit
tests. app.py imports everything it needs from here; the UI, translations,
and model training stay in app.py.
"""
import html
import re

from text_normalize import normalize_text
from translit import detransliterate

# Undo disguises ("к0д", "зaблoкирoвана" with Latin letters, "к о д ы") before
# counting keywords. Switched off only by scripts/eval_obfuscation.py to
# measure what the step is worth.
NORMALIZE_INPUT = True
# Russian or Kazakh written in Latin letters ("Vasha karta zablokirovana",
# "Sizdiñ kartañız buğattaldı") is turned back into Cyrillic after that
# (translit.py). No training message is converted, so the trained models are
# the same either way; switched off only by scripts/eval_latin_script.py.
TRANSLIT_INPUT = True


def prepare_text(text):
    """What the rule features and the text models read: the message with
    disguises undone and Latin-letter Russian/Kazakh back in Cyrillic."""
    t = normalize_text(text) if NORMALIZE_INPUT else ("" if text is None else str(text))
    return detransliterate(t) if TRANSLIT_INPUT else t

# =========================
# WORD / DOMAIN LISTS
# =========================
urgent_words = [
    "срочно", "шұғыл", "быстро", "немедленно", "қазір", "тез",
    "urgent", "now", "immediately", "asap", "прямо сейчас",
    "сейчас же", "без промедления"
]
secret_words = [
    "код", "пароль", "cvv", "sms", "құпия", "password",
    "пин", "pin", "код подтверждения", "verification code",
    "one time code", "otp"
]
money_words = [
    "карта", "счет", "банк", "ақша", "төле", "оплат", "перевод",
    "баланс", "средства", "деньги", "transfer", "payment", "pay",
    "wallet", "iban"
]
# "оплат" (not "оплата") is deliberate: as a substring-match stem it also
# catches "оплатить"/"оплатите"/"оплачивает"/etc. — Russian verb conjugation
# isn't handled by exact-word matching, so a shorter stem covers the family
# of forms for free. Same reasoning for "pay" covering "pay"/"paying"/"repay".

# Personal "lend/borrow me money" phrasing — distinct from money_words above,
# which is generic banking vocabulary that a hacked-account loan request
# often *doesn't* use at all (no "card"/"account"/"bank", just "can you lend
# me some money, I'll pay you back"). This is the dominant pattern behind
# the "hacked WhatsApp/Telegram, message a relative/friend asking to
# urgently borrow money" scam widely reported in Kazakhstan and the wider
# CIS region: the message comes from what looks like a real contact's own
# account rather than a stranger, so the text itself (not the sender) is
# often the only signal available to catch it. "займ"/"занять" deliberately
# NOT shortened to "заня" — that shorter stem would also match unrelated
# words like "занятость" (employment) and "занятия" (classes/lessons).
loan_words = [
    "займ", "занять", "одолж", "в долг", "взаймы", "до зарплаты",
    "выручи", "перекинь", "закинь", "borrow", "lend me", "spot me",
]

# Emotionally-manipulative "click this link to vote/support someone you
# know" pretext - a real, actively-reported Kazakhstan/Russia WhatsApp/
# Telegram account-hijack vector (see finratings.kz) distinct from
# loan_words above: loan_words covers the *already-hijacked* account being
# used to ask a contact for money; this covers how the account gets
# hijacked in the first place. The message looks like it's from a contact
# and asks you to click a link and "vote" for a relative in a contest - the
# linked page then asks for your phone number and the SMS code that
# arrives next, which is actually your own account's login code. Contains
# none of the money/urgent/secret wording the other lists look for, which
# is exactly why this pattern went undetected before this list was added.
vote_link_words = [
    "проголосу", "голосование", "дауыс бер", "конкурс",
    "vote for", "please vote", "support my", "cast your vote",
]

# Message-text language for fake "verification service" scams — e.g. a fake
# marketplace buyer asking a seller to pay a bogus registry/certificate site
# before a deal (see the check-tech-base.ru style scam). Distinct from
# suspicious_domain_words below, which matches against a DOMAIN, not the
# message body.
verification_service_words = [
    "провер", "справк", "сертификат", "реестр", "registry",
    "verif", "certificate",
]
# Short stems again: "провер" covers проверка/проверить/проверьте/проверку,
# and "verif" covers verify/verifying/verification — real phrasing varies
# too much ("verify the item", "verification website", "please verify")
# for exact multi-word phrase matching to hold up.
threat_words = [
    "заблокирована", "удален", "штраф", "угрозой", "бұғатталды", "жабылады",
    "blocked", "suspended", "terminated", "penalty", "freeze",
    "ограничен", "будет закрыт"
]
suspicious_domain_words = [
    "login", "verify", "secure", "bonus", "gift",
    "account", "support", "confirm", "prize", "payment", "wallet",
    "security", "update", "auth", "free", "check", "registry",
]
suspicious_zones = [".xyz", ".top", ".click", ".site", ".online", ".live", ".info", ".icu"]

# Known KZ/RU financial & delivery brands, plus globally impersonated
# platforms (the training data covers PayPal/Amazon/Apple/Google/Temu/Shein
# phishing text, but until now brand_impersonation() only ever checked
# against local bank names, so a phishing domain for these global brands
# went undetected by domain analysis even though the wording was flagged).
# Kept separate from suspicious_domain_words above so a *legitimate*
# bank.kz / kaspi.kz domain isn't itself flagged as suspicious just for
# containing the brand name.
#
# Every address here is trusted as genuine, so a domain the company has given
# up must come off the list: sberbank.kz did (Sberbank Kazakhstan became
# Bereke Bank in 2022 and the domain no longer exists), or whoever registers
# it next would be trusted.

# Other genuine addresses of brands on the list whose name contains or
# resembles the brand's own, so they used to be reported as fakes of it:
# address -> the brand people know, which is the one a warning names.
BRAND_ALIASES = {
    "qazpost.kz": "kazpost.kz",   # kazpost.kz redirects here
    "vtb-bank.kz": "vtb.ru",      # VTB Bank Kazakhstan
    "kaspibank.kz": "kaspi.kz",   # redirects to kaspi.kz
}
# The aliases are part of the list (the Android app reads only this list, from
# rules.json) and come last, so a look-alike is matched to the main brand
# first.
KNOWN_BRANDS = [
    "kaspi.kz", "halykbank.kz", "forte.kz", "sberbank.ru",
    "tinkoff.ru", "vtb.ru", "egov.kz", "kazpost.kz", "dhl.com",
    "paypal.com", "amazon.com", "apple.com", "google.com", "microsoft.com",
    "instagram.com", "whatsapp.com", "facebook.com", "netflix.com",
    "temu.com", "shein.com", "aliexpress.com",
] + list(BRAND_ALIASES)

# Cyrillic characters that render visually identical (or near-identical) to
# a Latin letter in most fonts — the basis of IDN homograph phishing, e.g.
# "kаspi.kz" with a Cyrillic а (U+0430) looks exactly like kaspi.kz to a
# human but is a completely different domain that substring matching alone
# would miss. Mapped to their Latin look-alike so brand comparisons see
# through the disguise.
CONFUSABLES = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "і": "i", "ѕ": "s", "һ": "h", "ј": "j",
}

def _deconfuse(domain):
    """Maps look-alike Cyrillic characters in a domain to their Latin
    equivalent so brand comparisons aren't fooled by a homograph domain."""
    return "".join(CONFUSABLES.get(ch, ch) for ch in domain)

def _levenshtein(a, b):
    """Standard edit distance via iterative DP. Domains are short (well
    under 100 chars) so this is cheap; used only for near-miss typosquat
    detection (e.g. "kasp1-login.xyz" or "paypa1.com")."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev_row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur_row = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur_row[j] = min(prev_row[j] + 1, cur_row[j - 1] + 1, prev_row[j - 1] + cost)
        prev_row = cur_row
    return prev_row[-1]

identity_words = [
    "паспорт", "иин", "удостоверение", "личность", "identity",
    "document", "id card", "жсн", "құжат"
]
reward_words = [
    "выиграли", "приз", "бонус", "подарок", "акция", "компенсация",
    "won", "prize", "gift", "bonus", "reward", "ұтыс", "сыйлық"
]
pressure_phrases = [
    "не говорите никому", "никому не сообщайте", "это секретно",
    "только сейчас", "последний шанс", "иначе", "do not tell anyone",
    "last chance", "only now", "қазір ғана"
]

# =========================
# URL / DOMAIN HELPERS
# =========================
def extract_urls(text):
    """Returns every http(s):// or www. link found in the text, in the order they appear."""
    return re.findall(r"https?://[^\s]+|www\.[^\s]+", text.lower())

# Real scams increasingly write a domain as plain text (e.g. "check-tech-
# base.ru") instead of a clickable http(s):// or www. link, specifically to
# dodge filters that only look for literal links. This regex catches those
# bare mentions so they still register as a domain, not just as invisible text.
BARE_DOMAIN_PATTERN = re.compile(
    r"\b[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9-]+)*\."
    r"(?:ru|kz|com|net|org|info|xyz|top|site|online|live|icu|click|by|ua|io|me|co)\b",
    re.IGNORECASE,
)

def extract_bare_domains(text_lower, urls):
    """Finds domain-like mentions with no http(s):// or www. prefix. Full
    URLs are masked out first so their domain isn't double-counted."""
    masked = text_lower
    for u in urls:
        masked = masked.replace(u, " ")
    return BARE_DOMAIN_PATTERN.findall(masked)

def get_domain(url):
    """Strips the protocol/www prefix, any port and any path, plus trailing
    punctuation, leaving just the bare domain (e.g. "kaspi-login.xyz").

    Anchored (^) so a "www." that isn't actually the leading subdomain — e.g.
    the "www." inside "kaspi-www.secure-login.xyz" — isn't silently deleted,
    which would turn it into a different domain than what was actually
    reported. Mirrors detector.js's getDomain(), which uses the same anchors.

    The port and trailing-punctuation strip matters for detection, not just
    display: extract_urls() matches everything up to whitespace, so the very
    common "...visit secure-login.xyz." (link ending a sentence) or a link
    with an explicit port used to keep the "." / ":8443" in the domain, and
    the suspicious-TLD check (.xyz/.top/.icu, an endswith test) silently
    stopped firing on it."""
    url = re.sub(r"^https?://", "", url)
    url = re.sub(r"^www\.", "", url)
    domain = url.split("/")[0]
    domain = domain.split(":")[0]
    return domain.rstrip(".,;:!?)\"'\u00bb\u201d")

def count_matches(text, words):
    """Counts how many entries from `words` appear in `text` (case-insensitive,
    left-word-boundary match): a match must start at the beginning of a word.

    This is NOT plain substring matching (what this function used to do) -
    that let short whole words like "now" (in urgent_words) or "pin" (in
    secret_words) spuriously match *inside* unrelated words: "now" inside
    "know"/"known"/"snow", "pin" inside "shopping"/"opinion"/"spin". A real
    example this silently broke: "Let me know if 7pm still works for you"
    scored as containing an urgent call-to-action purely because "know"
    contains "now".

    Deliberately NOT right-boundary-anchored, i.e. this is prefix matching
    from a word start, not whole-word matching - several entries are
    intentional word *stems* covering Russian/Kazakh conjugation/suffix
    forms without listing every inflection (see the comments above
    money_words/loan_words/verification_service_words/threat_words): "оплат"
    must still match "оплатите"/"оплата", "займ" must still match "займы".
    Left-anchoring alone fixes the bug above, since both accidental matches
    happened mid-word (preceded by another letter), never at a word start.
    """
    text = text.lower()
    return sum(1 for w in words if re.search(r"\b" + re.escape(w.lower()), text))

def brand_impersonation(domain):
    """Returns the brand being impersonated if the domain contains a known
    brand's name but isn't that brand's real domain (classic phishing pattern
    like "kaspi-login.xyz"), otherwise None.

    Also catches two patterns plain substring matching misses: homograph
    domains that swap in look-alike Cyrillic characters (deconfused before
    comparison), and single-character typosquats like "kasp1.kz" or
    "paypa1.com" (caught via edit distance against each domain token)."""
    # Checked up front against the RAW (not deconfused) domain, against ALL
    # brands at once: some genuine addresses contain another one's core
    # (kaspibank.kz and kaspi.kz), so a per-brand-loop skip would still flag
    # one as impersonating the other. A homoglyph domain that only equals a brand
    # after deconfusion isn't the real domain — it must NOT be caught here.
    if any(domain == b or domain.endswith("." + b) for b in KNOWN_BRANDS):
        return None
    normalized = _deconfuse(domain)
    for brand in KNOWN_BRANDS:
        brand_core = brand.split(".")[0]
        if brand_core in normalized:
            return BRAND_ALIASES.get(brand, brand)
        # Short cores (e.g. "vtb", "dhl") are skipped here — a 1-edit match
        # against a 3-letter word is too likely to be a false positive.
        if len(brand_core) >= 5:
            for token in re.split(r"[^a-z0-9]+", normalized):
                if len(token) >= 4 and _levenshtein(token, brand_core) == 1:
                    return BRAND_ALIASES.get(brand, brand)
    return None

def domain_flags(d):
    """Shared list of (label_key, severity, brand) flags for a single domain,
    used both for feature extraction and for the Domain analysis display.
    label_key is looked up in the UI's translation dict by the caller (with
    `brand` filled into a "{brand}" placeholder for "impersonates") — this
    module has no notion of language, mirroring detector.js's
    domainFlags()/labelKey pattern so the website and browser extension
    show identical wording for the same domain."""
    flags = []
    impersonated = brand_impersonation(d)
    if impersonated:
        flags.append(("impersonates", "critical", impersonated))
    elif not d.isascii():
        # No known brand matched, but non-Latin characters in a domain are
        # themselves a classic IDN homograph phishing signal even when the
        # impersonated brand isn't in KNOWN_BRANDS.
        flags.append(("non_latin_domain", "critical", None))
    if any(w in d for w in suspicious_domain_words):
        flags.append(("suspicious_keyword", "warn", None))
    if len(d) > 20:
        flags.append(("long_domain", "warn", None))
    if any(d.endswith(z) for z in suspicious_zones):
        flags.append(("suspicious_tld", "critical", None))
    if any(ch.isdigit() for ch in d):
        flags.append(("contains_digits", "warn", None))
    return flags

# =========================
# FEATURE EXTRACTION
# =========================
def extract_features(text):
    """Turns raw message text into the numeric feature vector the LR/RF/GB
    models are trained on: counts of urgency/secrecy/money/loan-request/
    threat/identity/reward/pressure/verification-service words, link and
    domain-reputation flags (suspicious keywords, TLD, length, digits,
    brand impersonation), plus basic text statistics (length, word count,
    punctuation/case usage). Returns (features_dict, list_of_domains_found)."""
    if text is None:
        text = ""
    elif not isinstance(text, str):
        text = str(text)
    text_lower = text.lower()
    # Everything is counted in the de-disguised text EXCEPT links and
    # domains, which are read from the ORIGINAL text, so a look-alike domain
    # ("kаspi.kz" with a Cyrillic "а") still raises the homoglyph flag.
    norm = prepare_text(text)
    norm_lower = norm.lower()
    urls = extract_urls(text_lower)
    bare_domains = extract_bare_domains(text_lower, urls)
    domains = [get_domain(u) for u in urls] + bare_domains
    link_count = len(urls) + len(bare_domains)

    suspicious_domain = 0
    long_domain = 0
    suspicious_zone = 0
    digit_domain = 0
    brand_flag = 0
    homoglyph_domain = 0

    for d in domains:
        if any(w in d for w in suspicious_domain_words):
            suspicious_domain = 1
        if len(d) > 20:
            long_domain = 1
        if any(d.endswith(z) for z in suspicious_zones):
            suspicious_zone = 1
        if any(ch.isdigit() for ch in d):
            digit_domain = 1
        if brand_impersonation(d):
            brand_flag = 1
        if not d.isascii():
            homoglyph_domain = 1

    words = norm_lower.split()
    avg_word_len = sum(len(w) for w in words) / len(words) if words else 0
    # Counted once and reused for has_multiple_warnings below, so the urgency
    # and threat lists are each scanned once per message instead of twice.
    urgent_count = count_matches(norm_lower, urgent_words)
    threat_count = count_matches(norm_lower, threat_words)

    return {
        "has_link": int(link_count > 0),
        "urgent_count": urgent_count,
        "secret_count": count_matches(norm_lower, secret_words),
        "money_count": count_matches(norm_lower, money_words),
        "loan_count": count_matches(norm_lower, loan_words),
        "vote_link_count": count_matches(norm_lower, vote_link_words),
        "threat_count": threat_count,
        "identity_count": count_matches(norm_lower, identity_words),
        "reward_count": count_matches(norm_lower, reward_words),
        "pressure_count": count_matches(norm_lower, pressure_phrases),
        "verification_count": count_matches(norm_lower, verification_service_words),
        "suspicious_domain": suspicious_domain,
        "long_domain": long_domain,
        "suspicious_zone": suspicious_zone,
        "digit_domain": digit_domain,
        "brand_flag": brand_flag,
        "homoglyph_domain": homoglyph_domain,
        "digit_count": sum(ch.isdigit() for ch in norm_lower),
        "exclamation_count": norm_lower.count("!"),
        "uppercase_count": sum(1 for ch in norm if ch.isupper()),
        "text_length": len(norm),
        "word_count": len(words),
        "avg_word_length": round(avg_word_len, 2),
        "url_count": link_count,
        "has_multiple_warnings": int(urgent_count > 0 and threat_count > 0),
    }, domains

# =========================
# RULE-BASED SCORE BOOST
# =========================
RULE_BOOST_CAP = 0.30

def rule_boost(features):
    """
    Rule-based boost for realistic scam patterns.
    Capped at RULE_BOOST_CAP to prevent runaway scores on safe messages.
    """
    boost = 0.0
    if features["has_link"] and features["secret_count"]:
        boost += 0.15
    if features["urgent_count"] and features["money_count"]:
        boost += 0.12
    if features["loan_count"] and features["urgent_count"]:
        boost += 0.12
    if features["vote_link_count"] and features["has_link"]:
        boost += 0.10
    if features["secret_count"] and features["money_count"]:
        boost += 0.15
    if features["threat_count"] and features["has_link"]:
        boost += 0.10
    if features["reward_count"] and features["money_count"]:
        boost += 0.12
    if features["verification_count"] and (features["money_count"] or features["has_link"]):
        boost += 0.15
    if features["pressure_count"]:
        boost += 0.10
    if features["suspicious_zone"] or features["suspicious_domain"]:
        boost += 0.10
    if features["brand_flag"]:
        boost += 0.15
    if features["homoglyph_domain"]:
        boost += 0.15
    if features["has_multiple_warnings"]:
        boost += 0.08
    if features["url_count"] > 1:
        boost += 0.05
    return min(boost, RULE_BOOST_CAP)

# =========================
# RISK LEVEL
# =========================
def risk_level(prob, threshold=0.5):
    """Returns (level_key, css_class, emoji). level_key is looked up in the
    UI's translation dict by the caller — this module has no notion of
    language.

    The "mid"/"high" boundary is pinned to `threshold` (not a fixed 0.6) so
    the colored risk badge can never contradict the binary FRAUD/SAFE
    verdict, which is itself `prob >= threshold`: everything below
    threshold reads as green/yellow (low/mid), everything at or above it
    reads as orange/red (high/critical). At the default threshold of 0.5
    this reduces to low<0.3, mid<0.5, high<0.8, critical>=0.8."""
    low_cut = threshold * 0.6
    high_cut = threshold + (1 - threshold) * 0.6
    if prob < low_cut:
        return "low", "risk-low", "🟢"
    if prob < threshold:
        return "mid", "risk-mid", "🟡"
    if prob < high_cut:
        return "high", "risk-high", "🟠"
    return "critical", "risk-critical", "🔴"

def advice_key(prob, threshold=0.5):
    """Translation key of the advice shown under the verdict.

    It follows risk_level(), so the advice always matches the coloured level:
    "bad_advice" at or above the threshold, "mid_advice" for the yellow
    "suspicious" band just below it, "good_advice" for a low score. None of
    them says the message is safe: a low score only means no clear signs were
    found. The extension and the phone page pick theirs the same way
    (detector.js adviceKeyFor)."""
    level = risk_level(prob, threshold)[0]
    return {"low": "good_advice", "mid": "mid_advice"}.get(level, "bad_advice")

def risk_percent(prob):
    """The risk percentage as shown to people, e.g. "87": a whole number from
    1 to 99, because no model is certain: "100%" and "0%" would both read as a
    guarantee. The one rule for every place that shows a risk; the extension
    and the phone page (detector.js riskPercent) and the Android app
    (RiskPercent.kt) follow it, so all show one number."""
    return str(int(max(1, min(99, round(prob * 100)))))

# =========================
# REASONS SHOWN TO PEOPLE
# =========================
# Near-always non-zero for any message, so never a reason.
NOT_A_REASON = {"text_length", "word_count", "avg_word_length"}
# digit_count, exclamation_count and url_count are raw counts, not word-list
# matches: "> 0" is too low a bar for labels that say "many" or "multiple".
REASON_THRESHOLDS = {"digit_count": 8, "exclamation_count": 2, "url_count": 2}
CAPITALS_MIN_WORD = 5      # shorter words may be plain abbreviations: SMS, OLX, ПИН, ИИН
CAPITALS_MIN_COUNT = 5
CAPITALS_MIN_SHARE = 0.3   # ordinary text with capitalised names stays well below


def many_capitals(text):
    """True if the message really is written in capitals ("СРОЧНО ОПЛАТИТЕ"),
    not if it only has sentence starts, names and abbreviations. Decides when
    the reason is SHOWN; the models keep reading uppercase_count as before."""
    words, word = [], []
    for ch in prepare_text(text) + " ":
        if ch.isalpha():
            word.append(ch)
        elif word:
            words.append(word)
            word = []
    letters = [ch for w in words if len(w) >= CAPITALS_MIN_WORD for ch in w]
    capitals = sum(ch.isupper() for ch in letters)
    return capitals >= CAPITALS_MIN_COUNT and capitals >= CAPITALS_MIN_SHARE * len(letters)


def reason_keys(features, text):
    """The features worth telling a person about, in extract_features order:
    one rule for the site and (ported in detector.js
    explain()) the extension and the phone page."""
    return [k for k, v in features.items()
            if v > 0 and k not in NOT_A_REASON
            and (many_capitals(text) if k == "uppercase_count" else v >= REASON_THRESHOLDS.get(k, 1))]

# =========================
# TEXT HIGHLIGHTING
# =========================
def _compile_word_pattern(words):
    """One alternation regex per category, longest phrases first so they win over substrings.
    Starts at a word start, like count_matches(), and runs to the end of the
    word: the lists hold stems, and "банка" is marked whole, not "банк|а"."""
    escaped = sorted((re.escape(w) for w in words if w), key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\w*", flags=re.IGNORECASE) if escaped else None

HIGHLIGHT_PATTERNS = [
    (_compile_word_pattern(pressure_phrases), "hl-pressure"),
    (_compile_word_pattern(threat_words), "hl-threat"),
    (_compile_word_pattern(secret_words), "hl-secret"),
    (_compile_word_pattern(reward_words), "hl-reward"),
    (_compile_word_pattern(identity_words), "hl-identity"),
    (_compile_word_pattern(urgent_words), "hl-urgent"),
    (_compile_word_pattern(money_words), "hl-money"),
]
LINK_PATTERN = re.compile(r"https?://[^\s]+|www\.[^\s]+", flags=re.IGNORECASE)

def highlight_text(text):
    """Wrap detected trigger words/links in colored <span> tags for display."""
    # Markdown ends a line at a bare "\r" too, so two in a row would be a blank
    # line that closes the surrounding HTML block, and a link after it would
    # become clickable. Done before matching, so the positions fit this text.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    matches = []
    for pattern, css_class in HIGHLIGHT_PATTERNS:
        if pattern is None:
            continue
        for m in pattern.finditer(text):
            matches.append((m.start(), m.end(), css_class))
    for m in LINK_PATTERN.finditer(text):
        matches.append((m.start(), m.end(), "hl-link"))

    if not matches:
        return html.escape(text).replace("\n", "<br>")

    matches.sort(key=lambda x: (x[0], -(x[1] - x[0])))

    filtered = []
    last_end = -1
    for start, end, css_class in matches:
        if start >= last_end:
            filtered.append((start, end, css_class))
            last_end = end

    pieces = []
    cursor = 0
    for start, end, css_class in filtered:
        if start > cursor:
            pieces.append(html.escape(text[cursor:start]))
        pieces.append(f'<span class="{css_class}">{html.escape(text[start:end])}</span>')
        cursor = end
    if cursor < len(text):
        pieces.append(html.escape(text[cursor:]))

    return "".join(pieces).replace("\n", "<br>")

# =========================
# CSV EXPORT SAFETY
# =========================
_FORMULA_LEAD_CHARS = ("=", "+", "-", "@", "\t", "\r")

def sanitize_for_csv(value):
    """Neutralizes CSV/spreadsheet formula injection: if a cell's text starts
    with a character Excel/Sheets treats as a formula prefix (=, +, -, @, or
    a leading tab/carriage-return), prefix it with a straight quote so it's
    opened as literal text instead of executed. Analyzed message text ends
    up in exported CSVs (batch results, history) and is entirely
    user-controlled, so this must run on every free-text cell before
    DataFrame.to_csv()."""
    if not isinstance(value, str):
        return value
    if value.startswith(_FORMULA_LEAD_CHARS):
        return "'" + value
    return value

# =========================
# FEEDBACK -> TRAINING DATA
# =========================
def derive_feedback_training_examples(entries, core_texts, max_per_session=20, max_examples=300):
    """Converts "was this correct?" feedback entries (see app.py's
    append_feedback_entry / FEEDBACK-DERIVED TRAINING DATA section) into
    (text, label) training pairs.

    `entries` is the raw list loaded from feedback.json - dicts with Text/
    Predicted/UserSaysCorrect/Session keys. `core_texts` is a set of
    lowercased, stripped texts already in the hand-labeled core dataset,
    used to skip feedback that wouldn't add anything new.

    Feedback is treated as weak/unverified signal, never as ground truth:
    a real scammer has a direct incentive to spam "this was wrong" on
    true-positive detections of their own template, to teach a model that
    retrains on it to wave that template through. So this function:
      - caps how many entries any single session can contribute
        (max_per_session), so one visitor can't dominate the result
      - caps the total number of examples returned (max_examples), so
        crowd-submitted data can't outweigh the curated core dataset
      - drops any message that received contradictory feedback (some
        sessions say it was correctly flagged, others say it wasn't)
        entirely, rather than guessing which side is right
      - skips anything already present in core_texts

    Entries are processed most-recent-last-in/first-out (i.e. `entries` is
    expected in original chronological order, as stored in feedback.json;
    this function walks it in reverse), so that when max_examples trims the
    result, it's the oldest signal that gets dropped, not the newest.
    """
    if not entries:
        return []

    per_session_count = {}
    text_labels = {}    # normalized text -> set of derived labels seen
    text_original = {}  # normalized text -> original-cased text to train on

    for entry in reversed(entries):
        if not isinstance(entry, dict):
            continue
        text = str(entry.get("Text", "")).strip()
        predicted = entry.get("Predicted")
        correct = entry.get("UserSaysCorrect")
        session = entry.get("Session", "")

        if not (3 <= len(text) <= 200):
            continue
        if predicted not in ("FRAUD", "SAFE") or not isinstance(correct, bool):
            continue

        normalized = text.lower()
        if normalized in core_texts:
            continue

        if session:
            per_session_count[session] = per_session_count.get(session, 0) + 1
            if per_session_count[session] > max_per_session:
                continue

        predicted_label = 1 if predicted == "FRAUD" else 0
        derived_label = predicted_label if correct else 1 - predicted_label
        text_labels.setdefault(normalized, set()).add(derived_label)
        text_original.setdefault(normalized, text)

    examples = [
        [text_original[norm], next(iter(labels))]
        for norm, labels in text_labels.items()
        if len(labels) == 1  # drop contradictory feedback outright
    ]
    return examples[:max_examples]


# =========================
# ONE-TIME-CODE NOTIFICATIONS
# =========================
# A genuine bank notification sends a one-time code and warns the user NOT to
# share it. Scams copy that shape exactly, so this check only holds when the
# message contains no request to hand the code over and no exception that
# hands it to someone: every scam of this shape in data/bank/ either asks for
# the code or adds "except the employee who calls you" (and the Kazakh
# "тек ... айтыңыз"), and those must keep being flagged.
_CODE_WORD = re.compile(
    r"код|парол|құпия\s+сөз|\botp\b|one[- ]time|verification\s+code|\bpin\b", re.I
)
_CODE_DIGITS = re.compile(r"\b\d{4,8}\b")
_CODE_DO_NOT_SHARE = re.compile(
    r"не\s+(сообщайте|передавайте|диктуйте|называйте|отправляйте|присылайте)"
    r"|никому\s+не"
    r"|\b(do not|don'?t|never)\s+(share|give|tell|send|forward|reveal|disclose)\b"
    r"|(бермеңіз|жібермеңіз|айтпаңыз|бөліспеңіз|хабарламаңыз)",
    re.I,
)
# A positive request for the code. Negated Russian and Kazakh imperatives use
# a different form ("не сообщайте", "бермеңіз"), so the perfective forms below
# cannot be part of the do-not-share warning itself.
_CODE_REQUEST = re.compile(
    r"(сообщите|передайте|продиктуйте|назовите|отправьте|пришлите|введите|скажите)"
    r"\s+(мне\s+|нам\s+)?(его\s+|этот\s+|свой\s+|ваш\s+)?(код|парол|смс|цифр|пин)"
    r"|\b(send|give|tell|share|provide|read|forward)\s+(me\s+|us\s+)?"
    r"(the\s+|your\s+|this\s+)?(code|password|otp|pin)\b"
    r"|(айтыңыз|жіберіңіз|беріңіз)\s+.{0,25}(код|құпия|пин)"
    r"|(код|құпия|пин).{0,80}(айтыңыз|жіберіңіз|беріңіз)",
    re.I,
)
_CODE_EXCEPTION = re.compile(r"\bкроме\b|\bexcept\b|\bбасқа\b|за\s+исключением", re.I)

# A real code SMS says nothing else: the code, what it is for (amount, shop,
# card), "do not share it, even with bank staff", how long it is valid and
# the bank's name - 60 to 101 characters in data/bank/. A scam of the same
# shape has to point the reader somewhere: an employee who will call, a chat,
# a link, a phone number, "only to our specialist", "reply with the code".
# Hand-written scams like that passed the request / exception check above 11
# times out of 12 although the models flagged every one
# (data/bank/code_sms_check.csv), so the message must also be plain:
#   - at most 200 characters;
#   - a person or a channel (employee, operator, call, chat, WhatsApp, @...)
#     only in a clause that denies something ("даже сотрудникам банка",
#     "сотрудники банка его не спрашивают");
#   - no request: no Russian imperative that is not negated, no Kazakh or
#     English one;
#   - no phone number and no link except to a bank's own site.
# Written to port as-is to JavaScript (browser-extension/detector.js): no \b
# next to Cyrillic, no look-behind.
_CODE_MAX_LENGTH = 200
_CODE_PERSON = re.compile(
    r"сотрудник|оператор|специалист|консультант|менеджер|безопасност|следовател|звон|свяж"
    r"|(^|[^а-яе])(чат|бот)([^а-яе]|$)|whatsapp|telegram|вотсап|ватсап|телеграм|@"
    r"|қызметкер|маман|қоңырау|хабарлас|байланыс"
    r"|agent|operator|officer|employee|staff|support|call"
)
_CODE_CLAUSE_DENIES = re.compile(
    r"(^|[^а-яе])(не|ни|даже|никогда|никому)([^а-яе]|$)|тіпті|ешқашан|ешкім|сұрамай"
    r"|(^|[^a-z])(not|never|even|no one|nobody)([^a-z]|$)|n't"
)
_CODE_CLAUSE_SPLIT = re.compile(r"[.!?;:,\n—–]+|\s-\s")
_CODE_RU_IMPERATIVE = re.compile(r"(^|[^а-яе])([а-яе]{3,}(ите|йте|ьте))(?=[^а-яе]|$)")
_CODE_OK_IMPERATIVES = {"проигнорируйте", "игнорируйте", "сохраните", "сайте"}
_CODE_NEGATED_BEFORE = re.compile(r"не\s+$")
_CODE_OTHER_REQUEST = re.compile(
    r"(^|[^а-яе])(скажи|назови|продиктуй|отправь|перешли|скинь|ответь)([^а-яе]|$)"
    r"|айтыңыз|жіберіңіз|беріңіз|айтасыз|жібересіз|бересіз|жазыңыз|хабарласыңыз|енгізіңіз"
)
_CODE_EN_REQUEST = re.compile(
    r"(^|[^a-z])(reply|send it|tell it|give it|read it|forward it|share it|call us|call back)(?=[^a-z]|$)"
)
_CODE_EN_NEGATED_BEFORE = re.compile(r"(not|n't|never)\s+$")
_CODE_PHONE = re.compile(r"\+\d[\d\s\-()]{9,}|(^|[^\d])8[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-()]*\d{2}[\s\-()]*\d{2}")
_CODE_DOMAIN = re.compile(r"(^|[^a-z0-9@.\-])((?:[a-z0-9\-]+\.)+[a-z]{2,})(?!-*[a-z0-9])")
# Banks that moved are listed under both addresses, the old one still redirects:
# jusan.kz -> alataucitybank.kz, freedombank.kz -> bankffin.kz,
# homecredit.kz -> home.kz. A domain must equal an entry or be its subdomain,
# so "home.kz" does not cover "smart-home.kz".
OFFICIAL_SMS_DOMAINS = KNOWN_BRANDS + [
    "homebank.kz", "bcc.kz", "jusan.kz", "alataucitybank.kz", "berekebank.kz",
    "freedombank.kz", "bankffin.kz", "bankrbk.kz", "altynbank.kz",
    "homecredit.kz", "home.kz", "1414.kz", "gov.kz",
]
# The checks above read the cleaned-up text, where a look-alike address turns
# into the genuine one ("hоme.kz" with a Cyrillic "о" and "h0me.kz" both become
# "home.kz") and Cyrillic after an address is not seen as part of it
# ("kaspi.kz.вход.рф"). So the addresses are also read as they were written.
# Behind a Cyrillic word, a Latin name with a Latin ending is an address
# whatever the ending is ("вход.evil.biz"). A single Latin word there may be a
# new sentence ("5 мин.Kaspi"), so "вход.biz" takes a list of endings: common
# ones that start no sentence, and every Cyrillic one that exists
# (https://data.iana.org/TLD/tlds-alpha-by-domain.txt has no .банк or .қазақ).
_CODE_URL_HOST = re.compile(r"(?:https?://)?([a-z0-9.\-]+)(?::[0-9]+)?(?:[/?#].*)?")
_CODE_ADDRESS = re.compile(
    r"[\w\-]+(?:\.[\w\-]+)*\."
    r"(?:ru|kz|com|net|org|info|xyz|top|site|online|live|icu|click|by|ua|io|me|co"
    r"|shop|store|app|pro|cc|vip|link|club|space|website|su|xn--[a-z0-9\-]+"
    r"|biz|dev|mobi|tech|fun|lol|buzz|cyou|sbs|cfd|bond|monster|ai|gg|pw|ws|tk|ml|ga|cf|gq|eu|cn|uz|kg|tj"
    r"|рф|рус|қаз|бел|укр|срб|мкд|бг|ею|мон|дети|сайт|онлайн|орг|ком|москва|католик)(?!\w)"
)
_CODE_HIDDEN_DOMAIN = re.compile(r"(^|[^a-z0-9@\-])\.((?:[a-z0-9\-]+\.)+[a-z]{2,})(?!-*[a-z0-9])")
_CODE_IP = re.compile(  # four numbers up to 255: not a date, an amount or "v1.2.3.4" ("в1.2.3.4" once cleaned)
    r"(^|[^a-zв0-9.]|[^0-9]\.)(?:(?:25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])(?![a-z0-9]|\.[0-9])"
)
_CODE_DOTTED_WORD = re.compile(r"[\w\-]+(?:\.[\w\-]+)+")
_CODE_NEXT_SENTENCE = re.compile(r"\.[а-яёәғқңөұүһі]+$")  # no space after the full stop
_CODE_ODD_DOT = re.compile("[\u3002\uff0e\uff61]")  # browsers read these as "."


def _is_official_sms_domain(d):
    return any(d == b or d.endswith("." + b) for b in OFFICIAL_SMS_DOMAINS)


def _code_shows_outside_address(t, cleaned):
    """A link, an IP address or a name with a known ending (`t` is the message
    as written, `cleaned` the cleaned text, both in lower case) that does not
    lead to an official site."""
    for shown in (t, cleaned):
        if _CODE_IP.search(shown) or not all(
                _is_official_sms_domain(m.group(2)) for m in _CODE_HIDDEN_DOMAIN.finditer(shown)):
            return True
    for url in extract_urls(t):
        host = _CODE_URL_HOST.fullmatch(url.rstrip(".,;:!?)\"'\u00bb\u201d"))
        if not host or not _is_official_sms_domain(host.group(1)):
            return True
    return not all(_is_official_sms_domain(m.group()) for m in _CODE_ADDRESS.finditer(t))


def _code_addresses_are_official(text, cleaned):
    """`text` is the ORIGINAL message: every link and address in it leads to an
    official site, and every address the cleaned text shows was really written
    that way."""
    t, cleaned = text.lower(), cleaned.lower()
    if _CODE_ODD_DOT.search(t) or _code_shows_outside_address(t, cleaned):
        return False
    written = {_CODE_NEXT_SENTENCE.sub("", m.group()).rstrip("-") for m in _CODE_DOTTED_WORD.finditer(t)}
    return all(m.group(2) in written for m in _CODE_DOMAIN.finditer(cleaned))


def _code_message_is_plain(text):
    t = text.lower().replace("ё", "е")
    if len(t) > _CODE_MAX_LENGTH:
        return False
    for clause in _CODE_CLAUSE_SPLIT.split(t):
        if _CODE_PERSON.search(clause) and not _CODE_CLAUSE_DENIES.search(clause):
            return False
    for m in _CODE_RU_IMPERATIVE.finditer(t):
        if m.group(2) not in _CODE_OK_IMPERATIVES and not _CODE_NEGATED_BEFORE.search(t[:m.start(2)]):
            return False
    for m in _CODE_EN_REQUEST.finditer(t):
        if not _CODE_EN_NEGATED_BEFORE.search(t[:m.start(2)]):
            return False
    if _CODE_OTHER_REQUEST.search(t) or _CODE_PHONE.search(t):
        return False
    return all(_is_official_sms_domain(m.group(2)) for m in _CODE_DOMAIN.finditer(t))

# Shown risk for a message recognised as a genuine notification. The models
# read "code / password" as a scam signal (usually correctly), so this caps the
# probability below the verdict line instead of hiding it: the score, the
# features and the explanation all stay on screen, with a note saying why.
CODE_NOTIFICATION_CAP = 0.35


def _has_code_sms_shape(normalized):
    """The cleaned text carries a code and says not to share it."""
    return bool(
        _CODE_WORD.search(normalized)
        and _CODE_DIGITS.search(normalized)
        and _CODE_DO_NOT_SHARE.search(normalized)
    )


def is_code_notification(text):
    """True for a bank-style one-time-code notification: it carries a code and
    warns the user not to share it, without asking for the code or naming who
    may receive it (either of which is the scam's version of this message),
    and says nothing else - no person or channel to deal with, no request, no
    phone number, no outside link, at most 200 characters."""
    if not text:
        return False
    normalized = prepare_text(text)  # cleaned, and Latin-letter Russian/Kazakh back in Cyrillic
    return bool(
        _has_code_sms_shape(normalized)
        and not _CODE_REQUEST.search(normalized)
        and not _CODE_EXCEPTION.search(normalized)
        and _code_message_is_plain(normalized)
        and _code_addresses_are_official(text, normalized)
    )


# The models score a code SMS with a strange address low ("Код: 4821. Никому
# не сообщайте код. вход.evil.biz" got 14 %), so its risk is raised to at least
# this: yellow at the default threshold, never red by itself, because genuine
# services outside the official list send codes with an address too.
CODE_OUTSIDE_LINK_FLOOR = 0.4
# The line phones read to fill in the code: "@kolesa.kz #4821". Not a link.
_CODE_AUTOFILL = re.compile(r"(^|[ \r\n\t])@[A-Za-z0-9.\-]+ #[0-9]{4,8}(?![A-Za-z0-9])")
# A new sentence without a space before it: a capital, then lower case
# ("мин.Kaspi Bank", "kaspi.kz.Nikomu"). The endings named here start none.
_CODE_GLUED_SENTENCE = re.compile(
    r"\.(?!(?:Ru|Kz|Com|Org|Xyz|Biz|Icu|Рф)(?![a-zа-яёәғқңөұүһі]))"
    r"(?=[A-ZА-ЯЁӘҒҚҢӨҰҮҺІ][a-zа-яёәғқңөұүһі]+(?![A-Za-z0-9А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі_\-/:]|\.[A-Za-z0-9А-Яа-я]))"
)
# An address whose ending is not on the list ("evil.academy"). It must not read
# as two sentences: a name of three characters or more with a letter in it, a
# lower-case ending, and no Latin word after it ("Gold.KOD", "1234.kaspi",
# "with anyone.valid for 5 min").
_CODE_OTHER_DOMAIN = re.compile(
    r"(^|[^A-Za-z0-9@.\-])((?:[A-Za-z0-9\-]+\.)*(?=[0-9\-]*[A-Za-z])[A-Za-z0-9\-]{3,}\.[a-z]{2,})"
    r"(?!-*[A-Za-z0-9]| +[A-Za-z0-9])"
)
# A bank names the shop next to the sum ("Оплата 5400 KZT WILDBERRIES.RU",
# "chocofood.kz 4500 тг"): that address is no reason to worry. Only a bare one
# in a message about a purchase, which is not about getting the money (back)
# and sends the reader nowhere.
_CODE_PURCHASE = re.compile(
    r"оплат|покупк|плат[её]ж|сумм|списан|операци|төле|сома|сатып ал"
    r"|oplat|pokupk|platezh|summ|spisan|operaci|tole|satyp al|payment|purchase|transaction"
)
_CODE_NOT_PURCHASE = re.compile(
    r"отмен|возврат|верн[уиеё]|получ(?!ател)|выплат|зачисл|начисл|компенсац|пособи|выигр"
    r"|болдырма|қайтар|жәрдемақы|[^п] ал(?:у|ыңыз)|перейдите|зайдите|войдите|откройте|ссылк[еу]|өтіңіз|ашыңыз|кіріңіз"
    r"|otmen|vozvrat|vern[ui]|poluch(?!atel)|vyplat|boldyrma|qaitar|cancel|refund|receive|click|visit"
)
_SP = "[ \\t\\r\\n\u00a0\u202f]"
_CUR = r"(?:KZT|kzt|Kzt|ТЕНГЕ|тенге|теңге|ТГ|тг|Тг|TG|tg|tenge|₸|USD|EUR|RUB|РУБ|руб|\$|€|₽)"
_SHOP = r"(?![Ww]{3}\.)((?:[A-Za-z0-9\-]+\.)+[A-Za-z]{2,})"
_CODE_SHOP_AFTER_SUM = re.compile(
    rf"(?:[0-9]{_SP}?{_CUR}|{_CUR}{_SP}?[0-9][0-9 .,\u00a0\u202f]{{0,15}})(?:[.,]{_SP}*|{_SP}+)"
    rf"(?:(?:[вВvV]|at|to){_SP}+(?:магазине{_SP}+)?)?{_SHOP}(?![.,:;!?)]*[^ \t\r\n\u00a0\u202f.,:;!?)])"
)
_CODE_SHOP_BEFORE_SUM = re.compile(  # not "Не вы? evil.biz 5000 тг"
    rf"(?:^|[^? \t\r\n\u00a0\u202f]{_SP}+){_SHOP}(?=[.,:]?{_SP}+(?:(?:на|na){_SP}+)?(?:(?:[Сс]умм[ау]|СУММА|[Ss]umm[au]|SUMMA):?{_SP}+)?"
    rf"(?:[0-9][0-9 .,\u00a0\u202f]{{0,15}}{_CUR}(?![A-Za-zА-Яа-яЁё])|{_CUR}{_SP}?[0-9]))"
)
# brand_impersonation() does not know "halyk-pay.com". halykmarket.kz is a real shop.
_CODE_BANK_NAME = re.compile(r"bank|jusan|homecredit|halyk(?!market\.kz$)")


def _without_shop(text, cleaned):
    """The message without the address of the shop a purchase was made in
    (`cleaned` is the cleaned text in lower case). One address at most, and
    none that looks bad by itself ("kaspi-bank.xyz")."""
    if not _CODE_PURCHASE.search(cleaned) or _CODE_NOT_PURCHASE.search(cleaned):
        return text
    for pattern in (_CODE_SHOP_AFTER_SUM, _CODE_SHOP_BEFORE_SUM):
        for m in pattern.finditer(text):
            shop = m.group(1).lower()
            if not _is_official_sms_domain(shop):
                bad = domain_flags(shop) or _CODE_BANK_NAME.search(shop)
                return text if bad else text[:m.start(1)] + " " + text[m.end(1):]
    return text


def is_code_with_outside_link(text):
    """True for a one-time-code message ("your code ..., do not share it") in
    which an address outside the official list was really found. Not the
    opposite of is_code_notification(): a phone number, a request or a person
    does not count, a glued sentence is not an address, and the shop of a
    purchase is not a link."""
    normalized = prepare_text(text) if text else ""
    if not _has_code_sms_shape(normalized):
        return False
    shown = _CODE_AUTOFILL.sub(" ", text)
    written = shown.lower()
    shown = _CODE_GLUED_SENTENCE.sub(". ", _CODE_ODD_DOT.sub(".", shown))
    if not _CODE_ODD_DOT.search(text):
        shown = _without_shop(shown, normalized.lower())
    cleaned = prepare_text(shown).lower()
    if _code_shows_outside_address(shown.lower(), cleaned):
        return True
    # an address that only cleaning shows is a disguised one ("kaspi.кz", "kaspi。kz")
    if any(m.group(2) not in written and _CODE_ADDRESS.fullmatch(m.group(2)) for m in _CODE_DOMAIN.finditer(cleaned)):
        return True
    others = (m.group(2).lower() for m in _CODE_OTHER_DOMAIN.finditer(shown))
    # (Latin-letter Russian is no address: cleaning turned it into Cyrillic)
    return any(d in cleaned and not _is_official_sms_domain(d) for d in others)


# =========================
# WARNING LANGUAGE
# =========================
# Police, bank and school warnings ("МВД предупреждает: никому не сообщайте
# код и не переводите деньги на «безопасный счёт»") are full of the very
# words the models learned as scam signals, so most of them score as fraud.
# So do scams that open the same way ("Осторожно, мошенники! ... чтобы
# защитить счёт, назовите код"). A rule cannot reliably tell the two apart:
# a strict "this is a genuine warning" rule let through 10 of 30, then 5 of
# 10, fresh hand-written look-alike scams it had not been tuned on
# (reports/warnings/REPORT_RU.md), while the models catch almost all of them.
#
# So this check makes no verdict. It only spots warning language - fraud is
# named AND the reader is advised NOT to do something - and the UI then
# explains why the score may be high and gives the one test that does tell
# them apart: a real warning asks for nothing. The score is left as it is.
#
# Written to port as-is to JavaScript (browser-extension/detector.js): no \b
# next to Cyrillic, no look-behind.
_WARN_MARKER = re.compile(
    r"мошенни|алаяқ|аферист|предупрежда|напомина|ескерт|бдительн|сақ\s+болыңыз|осторожн"
    r"|scam|fraudster|warn"
)
_WARN_ADVICE = re.compile(
    r"никогда\s+не|никому\s+не|не\s+(звонит|звоним|звонят|просит|просим|просят|запрашива|требу)"
    r"|не\s+(сообщайте|передавайте|называйте|диктуйте|переводите|переходите|открывайте"
    r"|устанавливайте|отправляйте|перечисляйте|оформляйте|давайте|верьте|оплачивайте"
    r"|вводите|скачивайте|делитесь|сканируйте|отвечайте)"
    r"|ешқашан|айтпаңыз|бермеңіз|аудармаңыз|ашпаңыз|өтпеңіз|орнатпаңыз|жібермеңіз|бөліспеңіз|сенбеңіз"
    r"|(never|do not|don'?t)\s+(share|give|tell|send|click|transfer|open|install|ask|pay)"
)


def has_warning_language(text):
    """True if the message reads like an anti-fraud warning: it names fraud
    and advises NOT to share a code, send money, open a link... Genuine
    warnings and scams dressed up as them both match; the caller shows a
    note, never changes the score."""
    if not text:
        return False
    t = prepare_text(text).lower().replace("ё", "е")
    return bool(_WARN_MARKER.search(t) and _WARN_ADVICE.search(t))
