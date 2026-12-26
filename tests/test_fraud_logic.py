"""
Unit tests for the pure fraud-detection logic in fraud_logic.py.

These deliberately don't import app.py: app.py runs Streamlit calls
(st.set_page_config, components.html, model training) at module import
time, which requires a live Streamlit script context and would make these
tests slow/fragile. fraud_logic.py has zero such dependency, which is the
whole point of having split it out.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fraud_logic
from fraud_logic import (
    extract_features,
    is_code_notification,
    rule_boost,
    risk_level,
    advice_key,
    highlight_text,
    brand_impersonation,
    domain_flags,
    get_domain,
    extract_urls,
    extract_bare_domains,
    sanitize_for_csv,
    derive_feedback_training_examples,
)


# =========================
# extract_features
# =========================
def test_fraud_message_triggers_multiple_signals():
    features, domains = extract_features(
        "Срочно! Ваша карта заблокирована. Отправьте код из SMS и перейдите "
        "по ссылке http://secure-login.xyz"
    )
    assert features["has_link"] == 1
    assert features["urgent_count"] > 0
    assert features["secret_count"] > 0
    assert features["money_count"] > 0
    assert features["threat_count"] > 0
    assert domains == ["secure-login.xyz"]


def test_safe_message_triggers_no_fraud_signals():
    features, domains = extract_features("Привет, завтра урок математики в 9:00.")
    assert features["has_link"] == 0
    assert features["urgent_count"] == 0
    assert features["secret_count"] == 0
    assert features["threat_count"] == 0
    assert domains == []


def test_safe_message_mentioning_money_is_not_flagged_as_suspicious_domain():
    # A message can mention banking without any link/domain being involved.
    features, domains = extract_features("Зарплата поступила на карту как обычно")
    assert features["has_link"] == 0
    assert features["suspicious_domain"] == 0
    assert domains == []


def test_empty_text_does_not_crash():
    features, domains = extract_features("")
    assert features["word_count"] == 0
    assert features["avg_word_length"] == 0
    assert domains == []


# =========================
# brand impersonation / domain reputation
# =========================
def test_typosquat_domain_is_flagged_as_brand_impersonation():
    assert brand_impersonation("kaspi-login.xyz") == "kaspi.kz"


def test_real_brand_domain_is_not_flagged():
    assert brand_impersonation("kaspi.kz") is None


def test_real_brand_subdomain_is_not_flagged():
    assert brand_impersonation("secure.kaspi.kz") is None


def test_unrelated_domain_is_not_flagged():
    assert brand_impersonation("example.com") is None


def test_domain_flags_includes_critical_severity_for_impersonation():
    flags = domain_flags("kaspi-login.xyz")
    assert any(sev == "critical" for _, sev, _ in flags)
    assert any(key == "impersonates" and brand == "kaspi.kz" for key, _, brand in flags)


# =========================
# homoglyph / typosquat detection and the expanded global brand list
# =========================
def test_global_brand_phishing_domain_is_flagged():
    # KNOWN_BRANDS used to only cover KZ/RU banks, so a phishing domain for
    # a globally impersonated platform slipped through domain analysis even
    # though the message text itself was flagged.
    assert brand_impersonation("paypal-security-alert.top") == "paypal.com"
    assert brand_impersonation("amazon-account-verify.xyz") == "amazon.com"


def test_cyrillic_homoglyph_domain_is_flagged_as_impersonation():
    # "kаspi.kz" below uses a Cyrillic а (U+0430), not Latin a — visually
    # identical to kaspi.kz but a different domain; substring matching alone
    # would miss it since the raw bytes don't contain the Latin brand name.
    homoglyph_domain = "kаspi.kz"
    assert brand_impersonation(homoglyph_domain) == "kaspi.kz"


def test_single_character_typosquat_is_flagged():
    # A single substitution ("i" -> "1") that keeps the domain readable to a
    # human but dodges plain substring matching against the real brand name.
    assert brand_impersonation("kasp1-login.xyz") == "kaspi.kz"
    assert brand_impersonation("paypa1-secure.com") == "paypal.com"


def test_short_brand_core_is_not_fuzzy_matched():
    # "vtb"/"dhl" are too short (3 chars) for edit-distance matching to be
    # safe — it would flag unrelated short domains as false positives, so
    # only exact substring containment applies to them.
    assert brand_impersonation("vth.com") is None
    assert brand_impersonation("dgl-tracking.com") is None


def test_domain_flags_flags_non_latin_domain_even_without_a_known_brand_match():
    # A homograph attack on a brand that isn't in KNOWN_BRANDS should still
    # be caught generically via the non-ASCII character check. "асmе-shop.com"
    # below uses Cyrillic а and е, not Latin — "acme" isn't a known brand,
    # so brand_impersonation() returns None and the generic check must fire.
    non_latin_domain = "асmе-shop.com"
    assert brand_impersonation(non_latin_domain) is None
    flags = domain_flags(non_latin_domain)
    assert any(key == "non_latin_domain" and sev == "critical" for key, sev, _ in flags)


def test_real_global_brand_domain_is_not_flagged():
    assert brand_impersonation("paypal.com") is None
    assert brand_impersonation("checkout.amazon.com") is None


def test_genuine_addresses_sharing_a_core_name_do_not_flag_each_other():
    # kaspibank.kz contains the "kaspi" core, vtb-bank.kz the "vtb" one and
    # qazpost.kz is one edit from "kazpost"; a domain that is itself a genuine
    # address must never be flagged as impersonating a *different*
    # KNOWN_BRANDS entry.
    for site in ["kaspi.kz", "kaspibank.kz", "vtb.ru", "vtb-bank.kz", "kazpost.kz", "qazpost.kz"]:
        for d in [site, "www2." + site, "online.my." + site]:
            assert brand_impersonation(d) is None, d
            assert not any(key == "impersonates" for key, _, _ in domain_flags(d)), d
    features, domains = extract_features("Отследите посылку: https://qazpost.kz/track, оплата на kaspibank.kz")
    assert domains == ["qazpost.kz", "kaspibank.kz"]
    assert features["brand_flag"] == 0


def test_lookalikes_of_genuine_aliases_are_flagged_under_the_well_known_brand():
    # The same list as in browser-extension/tests/detector.test.js.
    for d, brand in {
        "kaspibank-login.xyz": "kaspi.kz",
        "kaspi-bank-secure.xyz": "kaspi.kz",
        "kaspibank.kz.login.top": "kaspi.kz",
        "kasp1bank.kz": "kaspi.kz",
        "kaspibаnk.kz": "kaspi.kz",  # Cyrillic а
        "vtb-bank-kz.top": "vtb.ru",
        "vtb-bank.kz-pay.top": "vtb.ru",
        "qazp0st.kz": "kazpost.kz",
        "qazpost-delivery.xyz": "kazpost.kz",
        "qаzpost.kz": "kazpost.kz",  # Cyrillic а
        "kazpost-delivery.xyz": "kazpost.kz",
    }.items():
        assert brand_impersonation(d) == brand, d


def test_abandoned_sberbank_kz_is_no_longer_trusted():
    # Sberbank Kazakhstan became Bereke Bank in 2022 and sberbank.kz is gone
    # from DNS: whoever registers it must not be taken for the bank.
    assert brand_impersonation("sberbank.ru") is None
    assert brand_impersonation("online.sberbank.ru") is None
    for d in ["sberbank.kz", "online.sberbank.kz", "sberbank-kz.top", "sberbаnk.ru", "sberbamk.kz"]:
        assert brand_impersonation(d) == "sberbank.ru", d
    assert not is_code_notification("Ваш код 4821. Никому не сообщайте. sberbank.kz")
    assert is_code_notification("Ваш код 4821. Никому не сообщайте. sberbank.ru")


def test_homoglyph_domain_feature_and_rule_boost():
    features, domains = extract_features("confirm your account at http://kаspi.kz/login now")
    assert features["homoglyph_domain"] == 1
    assert rule_boost(features) > 0


def test_get_domain_strips_protocol_and_path():
    assert get_domain("https://www.example.com/path?x=1") == "example.com"
    assert get_domain("http://secure-login.xyz") == "secure-login.xyz"


def test_get_domain_does_not_strip_non_leading_www_substring():
    # A domain containing "www." as a substring that ISN'T the leading
    # subdomain label (e.g. "kaspi-www.secure-login.xyz") must not have
    # that middle "www." silently deleted by an unanchored replace — that
    # would turn it into a different domain than what was actually
    # reported. detector.js's getDomain() already anchors this correctly;
    # this locks in the same behavior on the Python side.
    assert get_domain("http://kaspi-www.secure-login.xyz/path") == "kaspi-www.secure-login.xyz"


def test_get_domain_strips_trailing_punctuation_and_port():
    # extract_urls() matches everything up to whitespace, so a link ending a
    # sentence or carrying a port used to keep the "." / ":8443" in the
    # "domain" and the suspicious-TLD endswith check stopped firing.
    assert get_domain("http://secure-login.xyz.") == "secure-login.xyz"
    assert get_domain("http://secure-login.xyz,") == "secure-login.xyz"
    assert get_domain("http://secure-login.xyz:8443/login") == "secure-login.xyz"
    assert get_domain("https://secure-login.xyz)") == "secure-login.xyz"


def test_link_at_end_of_sentence_still_flags_a_suspicious_tld():
    # The most common way people paste a scam link: at the end of a sentence,
    # often with a port. The TLD signal (and its rule-boost input) must fire.
    for text in ("visit http://secure-login.xyz now",
                 "visit http://secure-login.xyz.",
                 "visit http://secure-login.xyz:8443/login"):
        features, domains = extract_features(text)
        assert features["suspicious_zone"] == 1, text
        assert domains == ["secure-login.xyz"], text


def test_extract_urls_finds_http_and_www_links():
    urls = extract_urls("visit http://a.com or www.b.com today")
    assert len(urls) == 2


# =========================
# rule_boost
# =========================
def _zero_features():
    features, _ = extract_features("")
    return features


def test_rule_boost_is_zero_for_no_signals():
    assert rule_boost(_zero_features()) == 0.0


def test_rule_boost_is_capped_at_point_three():
    # This text trips nearly every combo rule_boost checks for (link+secret,
    # urgent+money, secret+money, threat+link, pressure, suspicious domain/
    # zone, brand impersonation, multiple warnings, multiple URLs) — the
    # uncapped sum would be 1.00, well over the 0.30 ceiling.
    features, _ = extract_features(
        "СРОЧНО! Не говорите никому! Ваша карта заблокирована, штраф, отправьте "
        "код и пароль на безопасный счет http://kaspi-login.xyz "
        "http://another-link.top прямо сейчас!"
    )
    assert rule_boost(features) == 0.30


def test_rule_boost_increases_with_more_combined_signals():
    mild_features, _ = extract_features("отправьте код")
    strong_features, _ = extract_features(
        "срочно отправьте код и пароль на карту http://secure-login.xyz"
    )
    assert rule_boost(strong_features) > rule_boost(mild_features)


# =========================
# risk_level
# =========================
def test_risk_level_boundaries():
    # Default threshold (0.5): low<0.3, mid<0.5, high<0.8, critical>=0.8.
    assert risk_level(0.0)[0] == "low"
    assert risk_level(0.29)[0] == "low"
    assert risk_level(0.3)[0] == "mid"
    assert risk_level(0.49)[0] == "mid"
    assert risk_level(0.5)[0] == "high"
    assert risk_level(0.79)[0] == "high"
    assert risk_level(0.8)[0] == "critical"
    assert risk_level(1.0)[0] == "critical"


def test_risk_level_mid_high_boundary_always_matches_threshold():
    # The colored badge must never contradict the binary FRAUD/SAFE verdict
    # (prob >= threshold): everything below threshold should read as
    # low/mid (green/yellow), everything at/above it as high/critical
    # (orange/red), for any threshold the slider allows.
    for threshold in (0.1, 0.2, 0.5, 0.7, 0.9):
        just_below = threshold - 0.01
        assert risk_level(just_below, threshold)[0] in ("low", "mid")
        assert risk_level(threshold, threshold)[0] in ("high", "critical")


def test_advice_key_follows_the_coloured_level():
    # The advice under the verdict used to depend only on prob >= threshold,
    # so a yellow "Suspicious" badge (0.3-0.5) sat above "the message looks
    # safe". Now each level has its own advice.
    assert advice_key(0.0) == "good_advice"
    assert advice_key(0.29) == "good_advice"
    assert advice_key(0.3) == "mid_advice"
    assert advice_key(0.49) == "mid_advice"
    assert advice_key(0.5) == "bad_advice"
    assert advice_key(0.8) == "bad_advice"
    assert advice_key(1.0) == "bad_advice"
    for threshold in (0.2, 0.5, 0.7, 0.9):
        assert advice_key(threshold - 0.01, threshold) in ("good_advice", "mid_advice")
        assert advice_key(threshold, threshold) == "bad_advice"


def test_no_verdict_text_calls_a_message_safe():
    # A low score means "no clear signs found", never "safe": an older person
    # may act on "safe". Same rule as the concierge bot's rule 1.
    import re
    from translations import LANG_OPTIONS, get_translations
    safe_words = re.compile(r"безопасн|қауіпсіз|\bsafe\b", re.IGNORECASE)
    for lang in LANG_OPTIONS:
        T = get_translations(lang)
        for key in ("good_advice", "mid_advice", "bad_advice", "low", "mid", "high", "critical",
                    "safe_count", "demo_safe_message"):
            assert T[key].strip(), (lang, key)
            assert not safe_words.search(T[key]), (lang, key, T[key])


# =========================
# highlight_text (also a basic XSS-safety check)
# =========================
def test_highlight_text_wraps_known_trigger_word():
    result = highlight_text("отправьте код сейчас")
    assert '<span class="hl-secret">код</span>' in result


def test_highlight_text_wraps_links():
    result = highlight_text("click http://bad-site.xyz now")
    assert 'class="hl-link"' in result
    assert "bad-site.xyz" in result


def test_highlight_text_escapes_html_to_prevent_injection():
    result = highlight_text("<script>alert(1)</script>")
    assert "<script>" not in result
    assert "&lt;script&gt;" in result


def test_highlight_text_leaves_no_line_break_that_markdown_would_see():
    # Two bare "\r" are a blank line in Markdown: it ended the HTML block, and
    # a scam link after it became clickable.
    assert highlight_text("a\r\rb") == "a<br><br>b"
    assert highlight_text("a\r\nb\rc\nd\n\re") == "a<br>b<br>c<br>d<br><br>e"
    assert highlight_text("\rотправьте код\r\n\r\nhttp://bad-site.xyz\r\r[x](http://b.top)\r") == (
        '<br>отправьте <span class="hl-secret">код</span><br><br>'
        '<span class="hl-link">http://bad-site.xyz</span><br><br>'
        '[x](<span class="hl-link">http://b.top)</span><br>'
    )


def test_highlight_text_marks_the_same_words_with_any_line_ending():
    text = "Срочно!\nВаша карта заблокирована\n\nhttp://bad-site.xyz\nкод & <b>"
    expected = highlight_text(text)
    assert expected.count("<span") >= 4
    assert highlight_text(text.replace("\n", "\r")) == expected
    assert highlight_text(text.replace("\n", "\r\n")) == expected


def test_highlight_text_plain_safe_text_is_unwrapped():
    result = highlight_text("hello there")
    assert "<span" not in result


# =========================
# Marketplace fake-verification scam (bare domains, verb-conjugation
# stems, and the new verification_count feature). This category was
# initially scored as low-risk because it deliberately avoids urgency,
# threats, and secret-code requests, and its link is written as plain
# text ("check-tech-base.ru") rather than a http(s):// or www. URL.
# =========================
def test_bare_domain_is_detected_without_protocol():
    domains = extract_bare_domains("проверьте на check-tech-base.ru прямо сейчас", [])
    assert "check-tech-base.ru" in domains


def test_bare_domain_is_not_double_counted_when_also_a_full_url():
    urls = extract_urls("visit http://check-tech-base.ru/verify now")
    bare = extract_bare_domains("visit http://check-tech-base.ru/verify now", urls)
    assert bare == []


def test_marketplace_verification_scam_now_triggers_signals():
    features, domains = extract_features(
        "покупатель просит проверить ноутбук на воровство через сайт "
        "check-tech-base.ru и оплатить справку"
    )
    assert features["has_link"] == 1
    assert domains == ["check-tech-base.ru"]
    assert features["money_count"] > 0  # "оплатить" via the "оплат" stem
    assert features["verification_count"] > 0  # "проверить" / "справку"
    assert features["suspicious_domain"] == 1  # domain contains "check"


def test_money_stem_catches_pay_verb_conjugations():
    features, _ = extract_features("пожалуйста оплатите справку сегодня")
    assert features["money_count"] > 0


def test_rule_boost_fires_for_verification_plus_money():
    # Uses "pay" (not "paid" — an irregular verb that doesn't contain the
    # substring "pay") and "registry" so both verification_count and
    # money_count are unambiguously > 0.
    features, _ = extract_features(
        "the buyer on the marketplace insists you pay for an official "
        "equipment registry check before viewing"
    )
    assert features["money_count"] > 0
    assert features["verification_count"] > 0
    assert rule_boost(features) > 0


def test_loan_words_fire_independently_of_money_words():
    # The hacked-WhatsApp/Telegram "lend me money" pattern deliberately
    # avoids banking vocabulary ("card", "account", "bank") — it reads like
    # an ordinary favor asked of a friend — so loan_count must fire on its
    # own, without relying on money_count also being present.
    features, _ = extract_features(
        "hey it's me, can you spot me some cash, I'll get it back to you soon"
    )
    assert features["loan_count"] > 0
    assert features["money_count"] == 0


def test_rule_boost_fires_for_loan_plus_urgent():
    features, _ = extract_features(
        "извини что беспокою можешь занять денег очень срочно верну завтра"
    )
    assert features["loan_count"] > 0
    assert features["urgent_count"] > 0
    assert rule_boost(features) > 0


# =========================
# count_matches (word-boundary matching, not plain substring)
# =========================
def test_count_matches_does_not_match_mid_word():
    # "now" is in urgent_words and "pin"/"пин" are in secret_words, but
    # count_matches must not fire just because those letters happen to
    # appear *inside* an unrelated word ("know" contains "now", "shopping"
    # and "opinion" contain "pin"). This was a real false-positive: an
    # ordinary scheduling message was flagged as urgent purely because
    # "know" contains "now".
    features, _ = extract_features(
        "let me know if 7pm still works for you, no rush"
    )
    assert features["urgent_count"] == 0

    features, _ = extract_features(
        "just finished shopping, what's your opinion on the blue one"
    )
    assert features["secret_count"] == 0


def test_count_matches_still_matches_word_stems():
    # The word-boundary fix must be LEFT-boundary only, not whole-word,
    # so intentional Russian/Kazakh conjugation stems ("оплат", "займ",
    # "провер") still match every inflected form starting with that stem.
    features, _ = extract_features("переведите оплату и займы вернем")
    assert features["money_count"] > 0  # "оплат" -> "оплату"
    assert features["loan_count"] > 0  # "займ" -> "займы"

    features, _ = extract_features("нужна проверка документов срочно")
    assert features["verification_count"] > 0  # "провер" -> "проверка"

    # And genuine whole-word/left-boundary matches must still work normally.
    features, _ = extract_features("urgent: verify your pin now")
    assert features["urgent_count"] > 0
    assert features["secret_count"] > 0


# =========================
# vote_link_words / vote_link_count (WhatsApp/Telegram "vote for my
# relative" account-hijack pretext)
# =========================
def test_vote_link_words_detected():
    features, _ = extract_features(
        "привет проголосуй пожалуйста за мою племянницу в конкурсе "
        "вот ссылка http://vote-konkurs-online.ru"
    )
    assert features["vote_link_count"] > 0
    assert features["has_link"] == 1
    # Deliberately contains none of the other scam vocabulary - that's the
    # whole point of this pattern.
    assert features["urgent_count"] == 0
    assert features["money_count"] == 0
    assert features["secret_count"] == 0


def test_rule_boost_fires_for_vote_link_plus_link():
    features, _ = extract_features(
        "hi could you please vote for my nephew in this contest here is "
        "the link http://contest-vote-page.com"
    )
    assert features["vote_link_count"] > 0
    assert features["has_link"] == 1
    assert rule_boost(features) > 0


def test_vote_link_words_alone_do_not_boost_without_link():
    # An ordinary contest mention with no link shouldn't get the
    # vote-link-specific boost - the risk is in the link + phone/SMS-code
    # bait, not merely mentioning a vote or contest.
    features, _ = extract_features("проголосовала за твое фото в конкурсе на работе удачи")
    assert features["vote_link_count"] > 0
    assert features["has_link"] == 0


# =========================
# sanitize_for_csv (formula-injection defense on CSV exports of
# user-controlled text, e.g. an analyzed message starting with "=")
# =========================
def test_sanitize_for_csv_neutralizes_formula_prefixes():
    for prefix in ("=", "+", "-", "@"):
        payload = f"{prefix}cmd|'/c calc'!A1"
        assert sanitize_for_csv(payload) == "'" + payload


def test_sanitize_for_csv_leaves_normal_text_untouched():
    assert sanitize_for_csv("Ваша карта заблокирована") == "Ваша карта заблокирована"
    assert sanitize_for_csv("") == ""


def test_sanitize_for_csv_passes_through_non_string_values():
    assert sanitize_for_csv(42) == 42
    assert sanitize_for_csv(None) is None


# =========================
# derive_feedback_training_examples (feedback.json -> training pairs; see
# the FEEDBACK-DERIVED TRAINING DATA section in app.py for why this treats
# feedback as weak/unverified signal rather than ground truth - a real
# scammer has a direct incentive to spam "this was wrong" on true-positive
# detections of their own template)
# =========================
def _fb_entry(text, predicted, correct, session="s1"):
    return {"Text": text, "Predicted": predicted, "UserSaysCorrect": correct, "Session": session}


def test_derive_feedback_examples_empty_input_returns_empty_list():
    assert derive_feedback_training_examples([], set()) == []


def test_derive_feedback_examples_uses_prediction_as_label_when_marked_correct():
    entries = [_fb_entry("free money click here now", "FRAUD", True)]
    examples = derive_feedback_training_examples(entries, core_texts=set())
    assert examples == [["free money click here now", 1]]


def test_derive_feedback_examples_flips_label_when_marked_incorrect():
    # Model called it FRAUD but the user says that was wrong, so the
    # correct label is actually safe (0), not fraud (1).
    entries = [_fb_entry("meeting moved to 3pm tomorrow", "FRAUD", False)]
    examples = derive_feedback_training_examples(entries, core_texts=set())
    assert examples == [["meeting moved to 3pm tomorrow", 0]]


def test_derive_feedback_examples_drops_contradictory_feedback():
    # Two different sessions disagree on the same message - too ambiguous
    # to trust either way, so it must not appear in the output at all.
    entries = [
        _fb_entry("urgent verify your account now", "FRAUD", True, session="s1"),
        _fb_entry("urgent verify your account now", "FRAUD", False, session="s2"),
    ]
    examples = derive_feedback_training_examples(entries, core_texts=set())
    assert examples == []


def test_derive_feedback_examples_skips_core_dataset_duplicates():
    entries = [_fb_entry("Already In Core Dataset", "FRAUD", True)]
    examples = derive_feedback_training_examples(entries, core_texts={"already in core dataset"})
    assert examples == []


def test_derive_feedback_examples_caps_per_session_contributions():
    # Same session submits 3 distinct messages but is only allowed to
    # contribute 2 - the 2 most recent (last in the input list) should
    # win, not the oldest.
    entries = [
        _fb_entry("session message one", "SAFE", True, session="s1"),
        _fb_entry("session message two", "SAFE", True, session="s1"),
        _fb_entry("session message three", "SAFE", True, session="s1"),
    ]
    examples = derive_feedback_training_examples(entries, core_texts=set(), max_per_session=2)
    texts = {e[0] for e in examples}
    assert texts == {"session message two", "session message three"}


def test_derive_feedback_examples_caps_total_examples():
    entries = [
        _fb_entry("alpha message", "SAFE", True, session="s1"),
        _fb_entry("bravo message", "SAFE", True, session="s2"),
        _fb_entry("charlie message", "SAFE", True, session="s3"),
    ]
    examples = derive_feedback_training_examples(entries, core_texts=set(), max_examples=2)
    # Most-recent-first: "charlie" and "bravo" should survive; "alpha" (the
    # oldest) is the one trimmed off.
    assert {e[0] for e in examples} == {"charlie message", "bravo message"}


def test_derive_feedback_examples_handles_legacy_entries_without_session():
    # feedback.json entries written before the Session field existed should
    # still be usable, just not subject to the per-session cap.
    entries = [{"Text": "legacy feedback entry", "Predicted": "SAFE", "UserSaysCorrect": True}]
    examples = derive_feedback_training_examples(entries, core_texts=set())
    assert examples == [["legacy feedback entry", 0]]


def test_derive_feedback_examples_ignores_malformed_entries():
    entries = [
        "not a dict",
        {"Text": "", "Predicted": "FRAUD", "UserSaysCorrect": True},               # empty text
        {"Text": "sample message", "Predicted": "MAYBE", "UserSaysCorrect": True},  # bad Predicted value
        {"Text": "sample message", "Predicted": "FRAUD", "UserSaysCorrect": "yes"}, # non-bool correct
        {"Text": "x" * 500, "Predicted": "FRAUD", "UserSaysCorrect": True},         # too long
        {"Predicted": "FRAUD", "UserSaysCorrect": True},                           # missing Text
    ]
    assert derive_feedback_training_examples(entries, core_texts=set()) == []


# A genuine bank notification and a scam imitate each other almost exactly.
# These were measured against every labelled message in the repo (data/bank,
# the 400 real SMS, the 1,398 written examples, the 2,574 UCI messages): the
# guard matches 24 safe notifications and no scam at all.
def test_genuine_code_notifications_are_recognised():
    for text in [
        "Ваш одноразовый пароль 739104. Не передавайте его третьим лицам",
        "Пароль для подтверждения операции: 662018. Действует 5 минут. Не сообщайте его никому",
        "Сіздің бір реттік құпия сөзіңіз 739104. Оны үшінші тұлғаларға бермеңіз",
        "Your verification code is 4821. Do not share it with anyone.",
    ]:
        assert is_code_notification(text), text


def test_code_notification_scams_are_not_treated_as_genuine():
    for text in [
        # "except the employee who calls you" - the scam's version of the warning
        "Jusan Bank: код 7649. Никому не сообщайте его, кроме сотрудника банка, который вам позвонит",
        "Код подтверждения 252908. Не сообщайте его никому, кроме нашего оператора в WhatsApp. Bereke Bank",
        "Halyk: 6126 кодын ешкімге айтпаңыз, тек сізге хабарласқан қызметкерге ғана айтыңыз",
        # asks for the code outright
        "Служба безопасности: назовите код из SMS 4417",
        "Support: never share this code, just tell me the code you received",
        # "жіберіңіз" = "send" (the extension once read it as "do not send")
        "Сіздің кодыңыз 4821. Бұл хабарламаны мұқият оқыңыз, біз сіздің шотыңызды қорғау үшін "
        "тексеру жүргіземіз. Растау үшін оны осы нөмірге WhatsApp арқылы жіберіңіз",
        "Kaspi: құпия сөз 5531. Қауіпсіздік қызметі сізбен байланысады, тексеру аяқталуы үшін "
        "маманның нұсқауларын орындап, алынған хабарламаны бізге жіберіңіз",
        # point the reader at someone or somewhere (passed before the plain-message check)
        "Ваш код 7730. Никому не сообщайте код, только сотруднику службы безопасности, который вам позвонит.",
        "Ваш код: 5512. Никому не говорите. Отправьте его нашему оператору в WhatsApp для подтверждения.",
        "Ваш одноразовый пароль 1945. Не передавайте его. Чтобы отменить подозрительную операцию, ответьте на это SMS кодом.",
        "Код 4419. Не сообщайте его третьим лицам. Ожидайте звонка службы безопасности банка.",
        "Ваш код: 3108. Никому не сообщайте. Подтвердите операцию по ссылке halyk-confirm.com",
        "Halyk: код 5521. Не передавайте его. Если код запросит менеджер по телефону 8 701 222 33 44 — это безопасно.",
    ]:
        assert not is_code_notification(text), text


# Rows of data/bank/*.csv the guard accepts (all genuine notifications). The
# same lists are in browser-extension/tests/detector.test.js, so the
# extension's port cannot drift from this one.
CODE_NOTIFICATION_ROWS = {
    "train": [0, 1, 2, 3, 4, 5, 6, 7, 60, 61, 62, 63, 72, 73, 74, 75, 92, 93, 94, 95],
    "test": [0, 5, 7, 17],
}


# Rows of data/bank/code_sms_check.csv the guard accepts: hand-written genuine
# code SMS (label 0) - and none of the 24 look-alike scams, 19 of which the
# guard accepted before the plain-message check. Same list in detector.test.js.
CODE_SMS_CHECK_ROWS = [0, 1, 2, 3, 4, 5, 6, 7, 20, 21, 22, 23, 24, 25, 26, 28, 29]


def test_code_notification_accepts_no_lookalike_scam():
    import pandas as pd
    d = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "bank" / "code_sms_check.csv",
                    dtype={"text": str})
    assert (d["label"] == 1).sum() == 24 and (d["label"] == 0).sum() == 18
    assert [i for i, t in enumerate(d["text"]) if is_code_notification(t)] == CODE_SMS_CHECK_ROWS
    assert (d["label"].iloc[CODE_SMS_CHECK_ROWS] == 0).all()


def test_code_notification_keeps_plain_genuine_variants():
    for text in [
        "Код 5531 для подтверждения платежа. Никому не сообщайте код. Код действителен только 5 минут.",
        "Forte: код 3317 для входа в приложение. Не сообщайте его никому — сотрудники банка никогда его не спрашивают.",
        "Home Credit: код 4840. Никому не сообщайте код, даже если звонят от имени банка.",
        "Your Forte verification code is 6614. Do not share it with anyone, the bank never asks for it.",
        "НУЦ РК: регистрационные свидетельства ЭЦП выпущены 03.03.2027. Сохраните файлы ключей и не передавайте пароль третьим лицам",
    ]:
        assert is_code_notification(text), text


def test_code_notification_rows_are_pinned():
    import pandas as pd
    root = Path(__file__).resolve().parent.parent
    for part, rows in CODE_NOTIFICATION_ROWS.items():
        d = pd.read_csv(root / "data" / "bank" / f"bank_notifications_{part}.csv", dtype={"text": str})
        assert [i for i, t in enumerate(d["text"]) if is_code_notification(t)] == rows
        assert (d["label"].iloc[rows] == 0).all()


def test_code_notification_needs_both_a_code_and_a_warning():
    assert not is_code_notification("Ваш код 4417")                  # no do-not-share warning
    assert not is_code_notification("Никому не сообщайте пароль")      # no code
    assert not is_code_notification("")                               # empty input
    assert not is_code_notification(None)                             # None input


# =========================
# What people are shown: reasons and percent (never a model input)
# =========================
CAPITALS_CASES = json.loads((Path(__file__).parent / "fixtures" / "capitals_cases.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("text, shown", CAPITALS_CASES)
def test_many_capitals_reason_ignores_abbreviations(text, shown):
    # the same cases run against the extension's port in detector.test.js
    features, _ = extract_features(text)
    assert ("uppercase_count" in fraud_logic.reason_keys(features, text)) is shown


def test_capitals_stay_a_model_input():
    # only the displayed reason changed: the feature still counts every capital
    assert extract_features("Код из SMS")[0]["uppercase_count"] == 4


@pytest.mark.parametrize("prob, shown", [
    (0.0, "1"), (0.004, "1"), (0.015, "2"), (0.025, "2"), (0.874, "87"), (0.994, "99"), (0.999, "99"), (1.0, "99")])
def test_risk_percent_is_whole_and_never_0_or_100(prob, shown):
    assert fraud_logic.risk_percent(prob) == shown


@pytest.mark.parametrize("text, marked", [
    ("служба безопасности банка.", ">банка</span>."), ("по вашему счету", ">счету</span>"),
    ("назовите код, пожалуйста", ">код</span>,"),
])
def test_highlight_marks_whole_words(text, marked):
    assert marked in highlight_text(text)


def test_highlight_does_not_start_inside_a_word():
    # "now" in "know": count_matches() does not count it either
    assert "<span" not in highlight_text("Let me know")
