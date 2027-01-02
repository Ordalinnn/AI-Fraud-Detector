"""
Integration tests for app.py's Streamlit-specific wiring: ensemble_predict(),
session-scoped history persistence, and shared feedback persistence.

Unlike test_fraud_logic.py, these deliberately DO drive the real app.py —
that's the point. ensemble_predict() and the history/feedback persistence
functions only exist in app.py (which calls st.set_page_config() and trains
models at module import time), so there's no way to exercise them without a
live Streamlit script context. streamlit.testing.v1.AppTest provides exactly
that: a headless script run that can set widget values, click buttons, and
inspect session_state and on-disk side effects, without a browser or a real
HTTP server.

Each test runs from an isolated tmp_path working directory (via the
isolated_cwd fixture) so the session_data/ and feedback.json files these
tests create never touch the real project directory.
"""
import ast
import html
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import tomllib
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import fraud_logic
import mistakes
import speech
from fraud_logic import risk_level
from translations import LANG_OPTIONS, get_translations

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def isolated_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _submit_message(at, text):
    at.text_area(key="main_input_text").set_value(text)
    # b.key is None for buttons rendered without an explicit key (the feedback
    # and download buttons are keyed, but not every button on a rendered result
    # is), so filter on key presence before matching.
    submit = [b for b in at.button if b.key and "analysis_form" in b.key][0]
    submit.click().run()
    return at


def test_analysis_produces_a_result_without_exceptions(isolated_cwd):
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    assert not at.exception, at.exception

    _submit_message(at, "Srochno! Vasha karta zablokirovana, otpravte kod iz SMS http://secure-login.xyz")
    assert not at.exception, at.exception

    result = at.session_state["last_result"]
    assert 0.0 <= result["prob"] <= 1.0
    assert 0.0 <= result["boost"] <= 0.30


def test_analysis_creates_session_scoped_history_file(isolated_cwd):
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    _submit_message(at, "test message for history http://bad-site.xyz")
    assert not at.exception, at.exception

    session_id = at.session_state["session_id"]
    history_path = isolated_cwd / "session_data" / f"history_{session_id}.json"
    assert history_path.exists()
    entries = json.loads(history_path.read_text(encoding="utf-8"))
    assert entries[-1]["Text"] == "test message for history http://bad-site.xyz"


def test_two_sessions_do_not_share_history(isolated_cwd):
    at1 = AppTest.from_file(APP_PATH, default_timeout=90)
    at1.run()
    _submit_message(at1, "message only session one should ever see")
    assert not at1.exception, at1.exception

    at2 = AppTest.from_file(APP_PATH, default_timeout=90)
    at2.run()
    _submit_message(at2, "message only session two should ever see")
    assert not at2.exception, at2.exception

    sid1 = at1.session_state["session_id"]
    sid2 = at2.session_state["session_id"]
    assert sid1 != sid2

    history1 = json.loads((isolated_cwd / "session_data" / f"history_{sid1}.json").read_text(encoding="utf-8"))
    history2 = json.loads((isolated_cwd / "session_data" / f"history_{sid2}.json").read_text(encoding="utf-8"))
    assert "session one" in history1[-1]["Text"]
    assert "session two" in history2[-1]["Text"]
    assert "session two" not in json.dumps(history1)
    assert "session one" not in json.dumps(history2)


def _storage_notes(at):
    """The captions under "My checks" that say what the server keeps."""
    T = get_translations(at.session_state["lang"])
    # 70 and 30 must match HISTORY_TEXT_CHARS and HISTORY_RETENTION_DAYS in app.py
    note = T["history_storage_note"].format(chars=70, days=30, clear=T["clear_history"])
    return [c.value for c in at.caption if c.value == note]


def test_page_says_what_history_stores_before_the_first_check(isolated_cwd):
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    for lang in LANG_OPTIONS:
        at.radio(key="lang_selector").set_value(lang).run()
        assert not at.exception, at.exception
        assert not at.session_state["history"]
        notes = _storage_notes(at)
        assert len(notes) == 1, lang
        for part in ("70", "30", get_translations(lang)["clear_history"]):
            assert part in notes[0], (lang, part)


def test_history_keeps_only_the_start_of_a_message_until_it_is_cleared(isolated_cwd):
    text = "The start of a long message. " + "x" * 41 + "THE REST IS NOT STORED"
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    _submit_message(at, text)
    assert not at.exception, at.exception
    history_path = isolated_cwd / "session_data" / f"history_{at.session_state['session_id']}.json"
    entries = json.loads(history_path.read_text(encoding="utf-8"))
    assert [e["Text"] for e in entries] == [text[:70] + "..."]
    assert "THE REST" not in history_path.read_text(encoding="utf-8")
    assert len(_storage_notes(at)) == 1

    # The note promises that this button deletes the text from the server.
    at.button(key="clear_history_btn").click().run()
    assert not at.exception, at.exception
    assert json.loads(history_path.read_text(encoding="utf-8")) == []
    assert len(_storage_notes(at)) == 1


def test_feedback_button_appends_to_shared_feedback_file(isolated_cwd):
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    _submit_message(at, "feedback wiring check message")
    assert not at.exception, at.exception

    fb_yes = [b for b in at.button if b.key == "fb_yes"][0]
    fb_yes.click().run()
    assert not at.exception, at.exception
    assert at.session_state["feedback_given"] is True

    feedback_path = isolated_cwd / "feedback.json"
    assert feedback_path.exists()
    entries = json.loads(feedback_path.read_text(encoding="utf-8"))
    assert entries[-1]["Text"] == "feedback wiring check message"
    assert entries[-1]["UserSaysCorrect"] is True
    assert entries[-1]["Session"] == at.session_state["session_id"]


def _days_ago(days):
    """A feedback row's Time, by the server's clock as in app.py."""
    return (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")


def _row(text, days=0, session="someone else"):
    return {"Time": _days_ago(days), "Text": text, "Session": session}


def _feedback_ns(path):
    """app.py's feedback functions working on `path`; ns["writes"] lists every write."""
    ns = _from_app("MAX_FEEDBACK_ENTRIES", "FEEDBACK_RETENTION_DAYS", "_load_json", "_atomic_write_json",
                   "_feedback_lock", "_is_recent_feedback", "_update_feedback", "append_feedback_entry",
                   "delete_feedback_of",
                   FEEDBACK_FILE=path, json=json, os=os, uuid=uuid, threading=threading, st=st,
                   datetime=datetime, timedelta=timedelta, logger=logging.getLogger("test"))
    real_write, ns["writes"] = ns["_atomic_write_json"], []
    ns["_atomic_write_json"] = lambda p, data: (ns["writes"].append(data), real_write(p, data))
    return ns


def _saved(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_feedback_rows_older_than_30_days_or_undated_are_removed(tmp_path):
    path = tmp_path / "feedback.json"
    fresh = [_row("fresh", days=29), _row("today")]
    undated = [{"Text": "no time"}, {**_row("bad time"), "Time": "yesterday"}, {**_row("null time"), "Time": None}, "x"]
    path.write_text(json.dumps([_row("old", days=31), *undated, *fresh]), encoding="utf-8")
    ns = _feedback_ns(path)
    ns["_update_feedback"]()
    assert _saved(path) == fresh
    assert len(ns["writes"]) == 1


@pytest.mark.parametrize("content", [
    json.dumps([_row("fresh", days=29)]).encode(), b"[]", b'{"not": "a list"}', b"[{broken", b'["\xff\xfe"]', None])
def test_feedback_file_is_not_rewritten_when_nothing_changes(tmp_path, content):
    # Also: a damaged file never breaks the page, which reads it at every run.
    path = tmp_path / "feedback.json"
    if content is not None:
        path.write_bytes(content)
    ns = _feedback_ns(path)
    ns["_update_feedback"]()
    ns["delete_feedback_of"]("a session without rows")
    assert ns["writes"] == []
    assert (path.read_bytes() if path.exists() else None) == content


def test_a_new_answer_also_removes_old_feedback_rows(tmp_path):
    path = tmp_path / "feedback.json"
    fresh, new = _row("fresh", days=29), _row("new")
    path.write_text(json.dumps([_row("old", days=31), fresh]), encoding="utf-8")
    _feedback_ns(path)["append_feedback_entry"](new)
    assert _saved(path) == [fresh, new]


def test_every_page_run_uses_the_same_feedback_lock(tmp_path):
    # Streamlit runs app.py anew each time: a plain module-level lock would
    # let one session write back the rows another one has just deleted.
    first, second = (_feedback_ns(tmp_path / "f.json")["_feedback_lock"]() for _ in range(2))
    assert first is second


def test_clear_history_deletes_only_this_sessions_feedback(isolated_cwd):
    path = isolated_cwd / "feedback.json"
    other = _row("someone else's message")
    path.write_text(json.dumps([_row("old message", days=31), other]), encoding="utf-8")
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    assert not at.exception, at.exception
    assert _saved(path) == [other], "opening the site must delete old rows"

    text = "Start of the message. " + "y" * 178 + "THE REST IS NOT STORED"
    _submit_message(at, text)
    for lang in LANG_OPTIONS:
        at.radio(key="lang_selector").set_value(lang).run()
        assert not at.exception, at.exception
        T = get_translations(lang)
        # 200 and 30 must match FEEDBACK_TEXT_CHARS and FEEDBACK_RETENTION_DAYS in app.py
        note = T["feedback_privacy_note"].format(chars=200, days=30, clear=T["clear_history"])
        assert [c.value for c in at.caption].count(note) == 1, lang
        for part in ("200", "30", T["clear_history"]):
            assert part in note, (lang, part)

    # The second round answers after the list was cleared: the verdict is still
    # shown then, so the button that deletes the answer must come back.
    for answer in ("fb_yes", "fb_no"):
        at.button(key=answer).click().run()
        assert not at.exception, at.exception
        assert [r["Text"] for r in _saved(path)] == [other["Text"], text[:200]]
        at.button(key="clear_history_btn").click().run()
        assert not at.exception, at.exception
        assert _saved(path) == [other]
        assert not at.session_state["history"]
        assert not [b for b in at.button if b.key == "clear_history_btn"], "nothing left to delete"
        assert "feedback_given" not in at.session_state  # "Your feedback was saved" is not true any more


def test_batch_csv_over_row_cap_is_truncated_with_warning(isolated_cwd):
    # This app runs as a single shared process, so an unbounded batch upload
    # would run full feature extraction + 4-model inference over every row
    # and could stall the app for every other visitor. MAX_BATCH_ROWS in
    # app.py must actually cap processing, not just exist as an unused
    # constant - this test drives a real oversized upload through the batch
    # form and checks both the warning and the actual row count processed.
    max_batch_rows = 500  # must match MAX_BATCH_ROWS in app.py
    total_rows = max_batch_rows + 50

    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    at.selectbox(key="mode_select").set_value("batch").run()
    assert not at.exception, at.exception

    lines = ["text"] + [f"row number {i} is a totally unique unremarkable line" for i in range(total_rows)]
    csv_bytes = "\n".join(lines).encode("utf-8")
    at.file_uploader(key="batch_file_uploader").set_value(("big.csv", csv_bytes, "text/csv"))

    submit = [b for b in at.button if "batch_form" in b.key][0]
    submit.click().run()
    assert not at.exception, at.exception

    warnings_text = "\n".join(w.value for w in at.warning)
    assert str(max_batch_rows) in warnings_text
    assert str(total_rows) in warnings_text

    results_df = at.dataframe[0].value
    assert len(results_df) == max_batch_rows


def test_txt_upload_over_max_chars_is_truncated_with_warning(isolated_cwd):
    # Mirrors the max_chars=MAX_INPUT_CHARS cap already enforced on the
    # text_area widget, but for uploaded .txt files, which read the raw
    # file content directly and previously had no length limit at all.
    max_input_chars = 8000  # must match MAX_INPUT_CHARS in app.py
    big_text = "A" * (max_input_chars + 500)

    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    at.selectbox(key="mode_select").set_value("file").run()
    assert not at.exception, at.exception

    at.file_uploader(key="txt_file_uploader").set_value(("big.txt", big_text.encode("utf-8"), "text/plain"))
    # The warning stands under the verdict, so it is checked after submitting.
    submit = [b for b in at.button if "analysis_form" in b.key][0]
    submit.click().run()
    assert not at.exception, at.exception

    warnings_text = "\n".join(w.value for w in at.warning)
    assert str(max_input_chars) in warnings_text

    result = at.session_state["last_result"] if "last_result" in at.session_state else {}
    assert result, "analysis should still succeed on the truncated text"


def test_pre_existing_feedback_does_not_leak_or_break_startup(isolated_cwd):
    # Simulates a prior visitor's feedback already sitting in feedback.json
    # (e.g. from before this server process last restarted). feedback.json is
    # no longer folded into training (see the TRAINING DATA comment in
    # app.py), but a fresh app run must still start on it without raising, and
    # must never render it back into anyone's page.
    (isolated_cwd / "feedback.json").write_text(json.dumps([
        {
            "Time": _days_ago(1),  # older rows are deleted at startup
            "Text": "a brand new scam phrasing not in the core dataset",
            "Predicted": "SAFE",
            "Risk %": 12.0,
            "UserSaysCorrect": False,
            "Session": "prior-visitor-session",
        }
    ]), encoding="utf-8")

    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    assert not at.exception, at.exception

    # feedback.json is a private, shared-across-users log (see the
    # HISTORY & FEEDBACK PERSISTENCE comment in app.py) - reading it at
    # startup must never cause a past submission's raw text to be rendered
    # back into anyone's page.
    rendered = "\n".join(md.value for md in at.markdown)
    assert "a brand new scam phrasing not in the core dataset" not in rendered


def test_single_link_is_not_mislabeled_as_multiple_links(isolated_cwd):
    # explain()'s min_thresholds must require url_count >= 2 before surfacing
    # feat_url_count ("Multiple links were detected") - a message with
    # exactly one link previously triggered this reason despite its own
    # wording explicitly saying "multiple". Two links must still trigger it.
    # Two separate AppTest instances are used (mirrors
    # test_two_sessions_do_not_share_history) rather than resubmitting on one
    # instance, since _submit_message's button lookup isn't guaranteed
    # stable once a first result panel (with its own extra buttons) is on screen.
    at1 = AppTest.from_file(APP_PATH, default_timeout=90)
    at1.run()
    _submit_message(at1, "here is one link to check http://example-one.com")
    assert not at1.exception, at1.exception
    lang = at1.session_state["last_result"]["lang"]
    multi_link_label = get_translations(lang)["feat_url_count"]
    assert multi_link_label not in at1.session_state["last_result"]["explanations"]

    at2 = AppTest.from_file(APP_PATH, default_timeout=90)
    at2.run()
    _submit_message(at2, "check both http://example-one.com and http://example-two.com")
    assert not at2.exception, at2.exception
    assert multi_link_label in at2.session_state["last_result"]["explanations"]


def test_wrong_verdict_offers_csv_for_the_team(isolated_cwd):
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    _submit_message(at, "Ваша к@рта зaблoкирoвана, назовите к0д из SMS")
    assert not at.exception, at.exception
    # disguised text is named as a warning sign of its own, first
    assert "замаскирован" in at.session_state["last_result"]["explanations"][0] or \
        "disguised" in at.session_state["last_result"]["explanations"][0] or \
        "бүркемеленген" in at.session_state["last_result"]["explanations"][0]
    fb_no = [b for b in at.button if b.key == "fb_no"][0]
    fb_no.click().run()
    assert not at.exception, at.exception
    rows = at.session_state["mistakes"]
    assert len(rows) == 1 and rows[0]["language"] == "ru"
    # the model called this disguised scam fraud; "wrong" means the visitor says it is not
    assert rows[0]["label"] == (0 if at.session_state["last_result"]["pred"] == 1 else 1)
    assert rows[0]["source"].startswith("site: model said")


def test_history_file_is_capped_at_max_history_entries(isolated_cwd):
    # The retention fix in app.py bounds both files a visitor writes to. The
    # cap is the whole privacy guarantee (README §Privacy promises messages
    # are not kept indefinitely), and nothing else asserts it actually holds:
    # a regression here silently re-creates the unbounded disk leak.
    max_history_entries = 50  # must match MAX_HISTORY_ENTRIES in app.py

    # A visitor who comes back to a session whose file already grew past the
    # cap (written by an older build, or raced by two tabs) must have it
    # truncated on read, and the next analysis must write back at most the cap.
    session_id = "capped-history-session"
    history_dir = isolated_cwd / "session_data"
    history_dir.mkdir(parents=True, exist_ok=True)
    entry_template = {
        "Time": "2026-01-01 00:00:00",
        "Risk %": 12.0,
        "Level": "Low risk",
        "Verdict": "✅ SAFE",
        "Features": 2,
    }
    overflow = max_history_entries + 10
    seeded = [{**entry_template, "Text": f"seeded history entry {i}"} for i in range(overflow)]
    history_path = history_dir / f"history_{session_id}.json"
    history_path.write_text(json.dumps(seeded), encoding="utf-8")

    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.session_state["session_id"] = session_id
    at.run()
    assert not at.exception, at.exception

    # Read path: load_history() keeps only the newest entries.
    assert len(at.session_state["history"]) == max_history_entries
    loaded_texts = [e["Text"] for e in at.session_state["history"]]
    assert "seeded history entry 0" not in loaded_texts, "oldest entries must be dropped"
    assert f"seeded history entry {overflow - 1}" in loaded_texts, "newest entries must be kept"

    # Write path: the analysis appends and saves, still capped.
    _submit_message(at, "newest message after the cap was already exceeded")
    assert not at.exception, at.exception

    entries = json.loads(history_path.read_text(encoding="utf-8"))
    assert len(entries) == max_history_entries
    assert entries[-1]["Text"] == "newest message after the cap was already exceeded"
    assert "seeded history entry 0" not in [e["Text"] for e in entries]


def test_feedback_file_is_capped_at_max_feedback_entries(isolated_cwd):
    # Same privacy guarantee for the shared feedback log: it is written by
    # every visitor and used to grow forever. Oldest rows must be dropped, the
    # newest click must survive. feedback.json is no longer read as training
    # data, so seeding it costs no retraining.
    max_feedback_entries = 5000  # must match MAX_FEEDBACK_ENTRIES in app.py

    seeded_entry = {
        "Time": _days_ago(1),
        "Predicted": "SAFE",
        "Risk %": 12.0,
        "UserSaysCorrect": True,
        "Session": "seeded-session",
    }
    seeded = [{**seeded_entry, "Text": f"seeded feedback row {i}"} for i in range(max_feedback_entries)]
    (isolated_cwd / "feedback.json").write_text(json.dumps(seeded), encoding="utf-8")

    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    _submit_message(at, "feedback cap check message")
    assert not at.exception, at.exception

    fb_yes = [b for b in at.button if b.key == "fb_yes"][0]
    fb_yes.click().run()
    assert not at.exception, at.exception

    entries = json.loads((isolated_cwd / "feedback.json").read_text(encoding="utf-8"))
    assert len(entries) == max_feedback_entries
    assert entries[-1]["Text"] == "feedback cap check message"
    assert "seeded feedback row 0" not in [e["Text"] for e in entries], "oldest rows must be dropped"


def test_malformed_feedback_file_does_not_break_the_feedback_click(isolated_cwd):
    # A dict (partial restore, operator edit, concurrent write by another
    # version) used to reach current.append() and raise AttributeError as an
    # unhandled traceback on a visitor's feedback click. Anything that is not
    # a JSON list must be treated as empty and the click must still work.
    (isolated_cwd / "feedback.json").write_text(json.dumps({"unexpected": "shape"}), encoding="utf-8")

    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    _submit_message(at, "malformed feedback file check")
    assert not at.exception, at.exception

    fb_no = [b for b in at.button if b.key == "fb_no"][0]
    fb_no.click().run()
    assert not at.exception, at.exception

    entries = json.loads((isolated_cwd / "feedback.json").read_text(encoding="utf-8"))
    assert isinstance(entries, list)
    assert len(entries) == 1
    assert entries[0]["Text"] == "malformed feedback file check"


def test_genuine_bank_code_notification_is_not_reported_as_fraud(isolated_cwd):
    # The single worst error this app can make is calling a user's own bank
    # notification a scam: it was 3 of 31 safe bank-test messages before this
    # guard. "Code / password" is a genuine scam signal, so the exception is
    # narrow - fraud_logic.is_code_notification() only accepts a message that
    # carries a code, warns against sharing it, and neither asks for it nor
    # names an exception.
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    _submit_message(at, "Ваш одноразовый пароль 739104. Не передавайте его третьим лицам")
    assert not at.exception, at.exception
    result = at.session_state["last_result"]
    assert result["code_notification"] is True
    assert result["pred"] == 0, "a real notification must not be called fraud"
    assert result["prob"] <= 0.35


def test_anti_fraud_warning_gets_the_warning_language_note(isolated_cwd):
    # Police / bank / school warnings use the scam vocabulary, so the models
    # flag most of them; so are scams that open like them, and no rule tells
    # the two apart reliably (reports/warnings/REPORT_RU.md). The app keeps
    # the score and shows a note with the one test that does: a real warning
    # asks for nothing.
    from translations import get_translations

    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    _submit_message(
        at,
        "МВД РК предупреждает: сотрудники банков и полиции никогда не просят назвать SMS-код "
        "или перевести деньги на «безопасный счёт». Будьте бдительны!",
    )
    assert not at.exception, at.exception
    result = at.session_state["last_result"]
    assert result["warning_language"] is True
    assert result["code_notification"] is False
    notes = [el.value for el in at.info]
    assert any(n in notes for n in (get_translations(l)["warning_language_note"] for l in ("🇷🇺 RU", "🇰🇿 KZ", "🇬🇧 EN")))


def test_ordinary_scam_gets_no_warning_language_note(isolated_cwd):
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    _submit_message(at, "Срочно! Ваша карта заблокирована, отправьте код на http://kaspi-verify.xyz")
    assert not at.exception, at.exception
    assert at.session_state["last_result"]["warning_language"] is False


def test_text_box_starts_empty_and_a_demo_fills_it(isolated_cwd):
    # A scam example already sitting in the box was easy to take for one's
    # own message, so the box starts empty and a demo fills it only when the
    # visitor picks one.
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    assert not at.exception, at.exception
    assert at.text_area(key="main_input_text").value == ""
    assert at.selectbox(key="demo_select").value is None
    at.selectbox(key="demo_select").set_value("Fraud SMS").run()
    assert not at.exception, at.exception
    assert "карта заблокирована" in at.text_area(key="main_input_text").value


def test_advice_under_the_verdict_matches_its_colour(isolated_cwd):
    # The advice follows the coloured level (fraud_logic.advice_key): red for
    # high/critical, yellow for "Suspicious", blue for low, and there is no
    # green "safe" box anywhere on a result.
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    T = get_translations(at.session_state["lang"])

    _submit_message(at, "Срочно! Ваша карта заблокирована, отправьте код из SMS http://secure-login.xyz")
    assert not at.exception, at.exception
    assert T["bad_advice"] in [e.value for e in at.error]
    assert not at.success

    _submit_message(at, "Привет, завтра урок математики в 9:00. Не забудь тетрадь.")
    assert at.session_state["last_result"]["risk_class"] == "risk-low"
    assert T["good_advice"] in [i.value for i in at.info]
    assert T["bad_advice"] not in [e.value for e in at.error]
    assert not at.success

    # "Suspicious" is the band [0.6 * threshold, threshold): pick a message
    # with a middling score and a slider value that puts it in that band.
    # "New number" messages are the ambiguous case (data/family/family_test.csv):
    # from a real son or from a scammer they read the same.
    thr = None
    for text in ("Мам, это мой новый номер, старую симку потерял. Сохрани, вечером позвоню",
                 "Апа, бұл менің жаңа нөмірім, ескі симканы жоғалтып алдым. Сақтап қой, кешке қоңырау шаламын",
                 "Здравствуйте! Вам звонили из банка, перезвоните по номеру 8 700 123 45 67."):
        _submit_message(at, text)
        p = at.session_state["last_result"]["prob"]
        thr = next((t / 100 for t in range(10, 95, 5) if p < t / 100 <= p / 0.6), None)
        if thr is not None:
            break
    assert thr is not None, "no candidate message has a score a threshold can make 'Suspicious'"
    at.slider(key="threshold_slider").set_value(thr).run()
    _submit_message(at, text)
    assert not at.exception, at.exception
    assert at.session_state["last_result"]["risk_class"] == "risk-mid"
    assert T["mid_advice"] in [w.value for w in at.warning]
    assert T["good_advice"] not in [i.value for i in at.info]
    assert not at.success


def _html(at):
    return "\n".join(m.value for m in at.markdown)


def test_threshold_is_a_percentage_in_every_language(isolated_cwd):
    # The specialists' panel said "Decision threshold 0.50" in one box and
    # "50%" in the risk meter beside it.
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    _submit_message(at, "Срочно! Ваша карта заблокирована, отправьте код из SMS http://secure-login.xyz")
    for lang in LANG_OPTIONS:
        at.radio(key="lang_selector").set_value(lang).run()
        assert not at.exception, at.exception
        T = get_translations(lang)
        page = _html(at)
        assert f'<dt>{T["threshold"]}</dt><dd>50%</dd>' in page
        assert f'{T["threshold"]}: <b>50%</b>' in page
        slider = at.slider(key="threshold_slider")
        assert slider.proto.format == "percent"
        assert slider.value == 0.5, "only the display is a percentage"
        assert "50%" in T["threshold_help"] and "0.5" not in T["threshold_help"]


def test_actions_are_numbered_only_when_there_are_several(isolated_cwd):
    # Under a low risk the advice already says all but one step, and that one
    # stood there as "1" without a "2". Under a high risk "already shared a
    # code or sent money?" comes last, so there are always several.
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    T = get_translations(at.session_state["lang"])

    _submit_message(at, "Здравствуйте, это служба безопасности банка. Срочно назовите код из SMS, "
                        "чтобы отменить перевод, или откройте http://kaspi-login.xyz")
    assert at.session_state["last_result"]["risk_class"] in ("risk-high", "risk-critical")
    page = _html(at)
    assert f'<ol class="todo-list"><li>{T["act_code"]}</li><li>{T["act_pause"]}</li><li>{T["act_already"]}</li></ol>' in page
    assert 'class="todo-list todo-one"' not in page

    _submit_message(at, "Мама, я попал в аварию, срочно переведи деньги на карту, никому не говори")
    assert at.session_state["last_result"]["risk_class"] in ("risk-high", "risk-critical")
    assert f'<ol class="todo-list"><li>{T["act_relative"]}</li><li>{T["act_pause"]}</li><li>{T["act_already"]}</li></ol>' in _html(at)

    _submit_message(at, "Привет, купи хлеб")
    assert at.session_state["last_result"]["risk_class"] == "risk-low"
    assert f'<ol class="todo-list todo-one"><li>{T["act_safe_never"]}</li></ol>' in _html(at)


def test_page_style_does_not_wait_for_the_network():
    # The site is shown without internet. The style block must not import
    # anything, and the one web font is asked for with an exact address:
    # Streamlit takes everything after the first colon as the address, so a
    # fallback list there ends up inside "display=swap".
    root = Path(APP_PATH).parent
    app = (root / "app.py").read_text(encoding="utf-8")
    css = app[app.index("<style>"):app.index("</style>")]
    assert "@import url" not in css and "http" not in css.replace("http://www.w3.org/2000/svg", "")
    config = tomllib.loads((root / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    name, _, address = config["theme"]["font"].partition(":")
    assert name == "Golos Text"
    assert address.endswith("&display=swap")
    assert '--font: "Golos Text", "Source Sans",' in css  # Source Sans is served by Streamlit itself


# ---------------------------------------------------------------------------
# UI/UX audit fixes (23.12.2026)
# ---------------------------------------------------------------------------
def _from_app(*names, **extra):
    """The named top-level functions/constants of app.py, without running the
    page (importing app.py would start Streamlit and load the models)."""
    tree = ast.parse(Path(APP_PATH).read_text(encoding="utf-8"))
    ns = {"re": re, "html": html, "pd": pd, **extra}
    for node in tree.body:
        defined = [node.name] if isinstance(node, ast.FunctionDef) else \
            [t.id for t in node.targets if isinstance(t, ast.Name)] if isinstance(node, ast.Assign) else []
        if any(n in names for n in defined):
            exec(compile(ast.Module([node], []), APP_PATH, "exec"), ns)
    return ns


def _advice_ns():
    return _from_app("_BANK_RE", "_RELATIVE_RE", "ADVICE_SAYS", "advice_actions", "todo_steps")


def _card(at):
    return next((m.value for m in at.markdown if 'id="fraud-result"' in m.value), None)


def _history_html(at):
    return next(m.value for m in at.markdown if 'class="hist-list"' in m.value)


SCAM = "Срочно! Ваша карта заблокирована, отправьте код из SMS http://secure-login.xyz"


@pytest.mark.parametrize("text", [
    "Апа, бұл мен, телефонымды жоғалтып алдым", "Апашым, ақша аударшы", "анашым қалайсың", "Әке, шұғыл", "әкем",
    "Аға сәлем", "көке", "тәтем", "інім", "қарындас", "ұлым", "Қызым", "балам", "Мама, это я", "сынок", "Mum, it's me",
])
def test_messages_from_relatives_are_recognised(text):
    assert _advice_ns()["_RELATIVE_RE"].search(text)


@pytest.mark.parametrize("text", [
    "апартаменты посуточно", "анализ готов", "аналог", "агент банка", "анапа", "агахан", "season", "балаларға", "тәтті",
])
def test_words_that_only_look_like_relatives_are_not(text):
    assert not _advice_ns()["_RELATIVE_RE"].search(text)


def test_todo_steps_show_what_the_advice_does_not_say():
    steps = _advice_ns()["todo_steps"]
    everything = dict.fromkeys(("has_link", "secret_count", "money_count", "reward_count", "urgent_count"), 1)
    for level in ("high", "critical"):
        full = steps(level, "bad_advice", everything, "Мама, карта")
        assert full == ["act_code", "act_relative", "act_reward", "act_pause", "act_already"]
        assert steps(level, "bad_advice", {}, "") == ["act_block", "act_verify", "act_already"]
        assert steps(level, "bad_advice", everything, "", code_notification=True) == ["act_already"]
    mid = steps("mid", "mid_advice", {"secret_count": 1}, "")
    assert mid == ["act_code", "act_pause"]
    assert steps("low", "good_advice", {}, "") == ["act_safe_never"]


def test_risk_shown_to_people_is_never_0_or_100():
    score = _from_app("risk_score_100", risk_percent=fraud_logic.risk_percent)["risk_score_100"]
    assert [score(p) for p in (0.0, 0.004, 0.594, 0.5947, 0.999, 1.0)] == [1, 1, 59, 59, 99, 99]


def test_text_from_a_file_is_plain_inside_markdown():
    plain = _from_app("one_line", "inert_links", "plain_text")["plain_text"]
    shown = plain("Ваша карта\n\n# http://evil.xyz www.evil.xyz a@evil.xyz <b>![x](y)</b>", 200)
    assert "\n" not in shown
    visible = re.sub(r"\\(.)", r"\1", shown)
    for live in ("http://", "www.", "a@"):  # the invisible joiner breaks the automatic links
        assert live not in visible
    assert "\\<b\\>\\!\\[x\\]\\(y\\)" in shown.replace("\u2060", "")
    assert len(plain("слово " * 50, 40)) <= 41
    assert plain("text") == "text"


def test_links_in_the_deep_analysis_are_inert_but_formatting_stays():
    inert = _from_app("inert_links")["inert_links"]
    shown = inert("**Опасно**\n\n- [вход](http://evil.xyz) ![x](https://evil.xyz/a.png)\n"
                  "- <http://evil.xyz> www.evil.xyz a@evil.xyz http\\://evil.xyz http&#58;//evil.xyz\n\n[1]: http://evil.xyz")
    for live in ("](", "]:", "<h", "http:", "https:", "http\\:", "www.", "a@", "&#"):
        assert live not in shown, live
    assert shown.startswith("**Опасно**\n\n- [вход]")
    assert inert("## Итог\n1. *Не* переводите `деньги`: риск 97%") == "## Итог\n1. *Не* переводите `деньги`: риск 97%"


def test_history_text_stays_one_line_of_plain_html(isolated_cwd):
    # Entries saved by an older build must be safe too, and still display.
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.session_state["history"] = [
        {"Time": "2026-01-01 00:00:00", "Risk %": 0.2, "Level": "x", "Verdict": "x", "Features": 0,
         "Text": "Срочно!\n\n[тут](http://evil.xyz)\r\r# <b>заголовок</b>"},
    ]
    at.run()
    assert not at.exception, at.exception
    shown = _history_html(at)
    assert "\n" not in shown and "\r" not in shown
    assert "Срочно! [тут](http://evil.xyz) # &lt;b&gt;заголовок&lt;/b&gt;" in shown
    assert ">1%<" in shown


def test_card_and_history_show_the_same_number_and_the_checked_text(isolated_cwd):
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    _submit_message(at, SCAM + "\n\n<b>" + "x" * 100)
    assert not at.exception, at.exception
    T = get_translations(at.session_state["lang"])
    card = _card(at)
    number = re.search(r"(\d+)%", card).group(1)
    assert f">{number}%<" in _history_html(at)
    assert "\n" not in card and "<b>" not in card
    checked = T["verdict_checked"].format(text=html.escape(SCAM[:60].rstrip() + "…"))
    assert checked in card and card.index(T["verdict_danger"]) < card.index(checked)  # the verdict is read first
    assert "act_already" in T and any(T["act_already"] in m.value for m in at.markdown)
    # a score that rounds differently when it is rounded twice (59.47 -> 59.5 -> 60)
    at.session_state["history"] = [{**at.session_state["history"][-1], "Risk %": 59.5, "RiskShown": 59}]
    at.run()
    assert ">59%<" in _history_html(at)


def test_another_text_in_the_box_drops_the_old_verdict(isolated_cwd):
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    T = get_translations(at.session_state["lang"])

    _submit_message(at, SCAM)
    assert _card(at)
    at.button(key="example_safe").click().run()
    assert "last_result" not in at.session_state and _card(at) is None

    _submit_message(at, SCAM)
    at.selectbox(key="demo_select").set_value("Safe Message").run()
    assert "last_result" not in at.session_state and _card(at) is None

    _submit_message(at, SCAM)
    _submit_message(at, "   ")
    assert not at.exception, at.exception
    assert "last_result" not in at.session_state and _card(at) is None
    assert [w.value for w in at.warning] == [T["no_text"]]


# A page with a clock of its own: node runs the script scroll_to() puts into
# the page. The verdict stands at 1000 px, the window is 800 px high.
SCROLL_PAGE = """
let now = 0, timers = [], on = {}, shown = [], stopped = 0;
const verdict = {y: 1000, getBoundingClientRect: () => ({top: verdict.y - page.at}), closest: () => null,
    focus: () => { document.activeElement = verdict; },
    scrollIntoView: () => { shown.push(now); page.at = Math.min(verdict.y - 72, page.scrollHeight - page.clientHeight); }};
const page = {at: 0, scrollHeight: 4000, clientHeight: 800,
    get scrollTop() { return this.at; }, set scrollTop(y) { this.at = y; stopped++; }};
const window = {innerHeight: 800, matchMedia: () => ({matches: false})};
const document = {body: {}, activeElement: null, querySelector: () => page, scrollingElement: page,
    getElementById: () => verdict,
    addEventListener: (name, f) => { (on[name] = on[name] || new Set()).add(f); },
    removeEventListener: (name, f) => { on[name].delete(f); }};
const setTimeout = (f, ms) => timers.push([now + ms, f]);
const event = (name, target = {closest: () => null}) => on[name].forEach(f => f({type: name, target}));
const checkButton = {closest: () => checkButton};
const until = (ms) => {
    for (;;) {
        timers.sort((a, b) => a[0] - b[0]);
        if (!timers.length || timers[0][0] > ms) break;
        const [t, f] = timers.shift(); now = t; f();
    }
    now = ms;
};
"""


@pytest.mark.parametrize("what_happens, shown", [
    ("", [250]),
    # Scrolled to "Check something else" by something that sends no event: the
    # page jumped back at 1200 or 2500 ms, the press hit plain text, and the old
    # verdict stayed on the page.
    ("until(1000); page.at = 1900;", [250]),
    ("until(2300); page.at = 1900;", [250]),
    # The same before the page's own first scroll
    ("page.at = 1900;", []),
    # By a finger, before the page's own first scroll
    ("until(100); event('pointerdown'); event('touchmove'); page.at = 300;", []),
    ("until(400); event('pointerdown'); page.at = 1900;", [250]),
    # A second tap on Check still brings the verdict into view
    ("until(100); event('pointerdown', checkButton);", [250]),
    # The reason to look again: a warning above the verdict went after the
    # scroll, or the page was still too short to get there
    ("until(400); verdict.y = 300;", [250, 1200]),
    ("page.scrollHeight = 900; until(400); page.scrollHeight = 4000;", [250, 1200]),
])
def test_the_page_scrolls_to_the_verdict_but_never_takes_a_press_away(what_happens, shown):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    frames = []
    _from_app("PAGE_SCRIPT", "scroll_to", st=SimpleNamespace(iframe=lambda code, **kw: frames.append(code)))[
        "scroll_to"]("fraud-result", 1)
    script = re.search(r'id="body">(.*?)</script>', frames[0], re.S).group(1)
    code = f"{SCROLL_PAGE}(function () {{{script}}})();{what_happens} until(9000);"
    code += "console.log(JSON.stringify([shown, stopped, Object.values(on).map(s => s.size)]));"
    r = subprocess.run([node, "-"], input=code, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    times, stopped, listeners = json.loads(r.stdout)
    assert times == shown
    # A press during the page's own scroll stops it: the button stays under the finger
    assert stopped == ("until(400); event('pointerdown')" in what_happens)
    assert set(listeners) == {0}  # nothing is left behind after every check


def test_too_long_text_is_cut_on_the_server_with_a_warning(isolated_cwd):
    # max_chars made the browser ignore the paste and check the old message.
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    assert not at.text_area(key="main_input_text").max_chars
    _submit_message(at, "я" * 8500)
    assert not at.exception, at.exception
    T = get_translations(at.session_state["lang"])
    warning = T["text_truncated"].format(max_chars=8000)
    assert len(at.session_state["last_result"]["input_text"]) == 8000
    assert warning in [w.value for w in at.warning]
    at.run()  # still there next to the verdict after another interaction
    assert _card(at) and warning in [w.value for w in at.warning]


def _batch(at, name, data, column="text"):
    at.file_uploader(key="batch_file_uploader").set_value((name, data, "text/csv"))
    at.text_input(key="batch_column_input").set_value(column)
    [b for b in at.button if b.key and "batch_form" in b.key][0].click().run()
    assert not at.exception, at.exception
    return at


def test_batch_results_stay_and_follow_the_language(isolated_cwd):
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    at.selectbox(key="mode_select").set_value("batch").run()
    assert any("500" in c.value for c in at.caption)
    _batch(at, "a.csv", f"text\n{SCAM.replace(',', '')}\nПривет купи хлеб\n".encode("utf-8"))
    assert len(at.dataframe[0].value) == 2
    assert any('id="batch-results"' in m.value for m in at.markdown)

    at.radio(key="lang_selector").set_value("🇬🇧 EN").run()
    assert not at.exception, at.exception
    T = get_translations("🇬🇧 EN")
    table = at.dataframe[0].value
    assert list(table[T["col_verdict"]])[0] == T["short_danger"]
    assert table[T["col_risk"]].between(1, 99).all()

    at.file_uploader(key="batch_file_uploader").set_value(("b.csv", b"text\nhello\n", "text/csv")).run()
    assert "batch_result" not in at.session_state

    _batch(at, "b.csv", b"text\nhello\n")
    assert "batch_result" in at.session_state
    at.selectbox(key="mode_select").set_value("sms").run()
    assert "batch_result" not in at.session_state


def test_batch_table_shows_verdict_risk_and_text_first_on_a_phone(isolated_cwd, monkeypatch):
    # At 360-375 px the risk and the message were outside the visible part.
    downloads = []
    real = st.download_button
    monkeypatch.setattr(st, "download_button", lambda label, data, **kw: (downloads.append(data), real(label, data, **kw))[1])
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    at.selectbox(key="mode_select").set_value("batch").run()
    _batch(at, "a.csv", f"text\n{SCAM.replace(',', '')}\nПривет купи хлеб\n".encode("utf-8"))
    for lang in LANG_OPTIONS:
        at.radio(key="lang_selector").set_value(lang).run()
        assert not at.exception, at.exception
        T = get_translations(lang)
        names = [T[k] for k in ("col_verdict", "col_risk", "col_text")]
        table = at.dataframe[0]
        assert list(table.value) == names + [T["col_level"]]
        config = json.loads(table.proto.columns)
        # 326 px: a 360 px phone less the page's margins and the table's border
        assert sum(config[n]["width"] for n in names) <= 326
        # Higher than 4rem, or the words do not wrap and the verdict is cut
        rem = tomllib.loads((Path(APP_PATH).parent / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]["baseFontSize"]
        assert table.proto.row_height > 4 * rem
    # The file for download keeps its columns and their order
    csvs = [d for d in downloads if isinstance(d, bytes) and d.startswith(b"Text,Risk %,Level,Verdict")]
    assert len(csvs) >= len(LANG_OPTIONS)


def test_batch_reads_a_windows_file_and_never_links_its_header(isolated_cwd):
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    at.selectbox(key="mode_select").set_value("batch").run()
    _batch(at, "excel.csv", "text;n\nПривет, купи хлеб;1\n".encode("cp1251"))
    assert "Привет, купи хлеб" in at.dataframe[0].value.to_string()

    _batch(at, "nohdr.csv", "Карта заблокирована http://evil.xyz\nПривет\n".encode("utf-8"))
    shown = [w.value for w in at.warning]
    assert len(shown) == 1 and "Карта заблокирована" in shown[0]
    assert "http://" not in re.sub(r"\\(.)", r"\1", shown[0])
    assert "batch_result" not in at.session_state


def test_unreadable_txt_file_gives_no_verdict(isolated_cwd):
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    T = get_translations(at.session_state["lang"])
    at.selectbox(key="mode_select").set_value("file").run()

    def check(data):
        # The page sends the file by itself, before the button can be pressed.
        at.file_uploader(key="txt_file_uploader").set_value(("m.txt", data, "text/plain")).run()
        [b for b in at.button if b.key and "analysis_form" in b.key][0].click().run()
        assert not at.exception, at.exception

    check(SCAM.encode("cp1251"))
    assert at.session_state["last_result"]["input_text"] == SCAM
    check(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x02\x00\x00\x00\x02\x00" + bytes(range(256)) * 4)
    assert [e.value for e in at.error] == [T["file_unreadable"]]
    assert "last_result" not in at.session_state and _card(at) is None
    assert not at.success and not at.warning

    # The error says to paste the text into the box: the box is there, empty,
    # and what is pasted is checked although the file is still attached.
    assert at.text_area(key="main_input_text").value == ""
    _submit_message(at, "Привет, купи хлеб")
    assert at.session_state["last_result"]["input_text"] == "Привет, купи хлеб"
    assert T["file_unreadable"] not in [e.value for e in at.error]

    check(b"  \n")  # an empty file: nothing was "uploaded successfully"
    assert [w.value for w in at.warning] == [T["no_text"]]
    assert "last_result" not in at.session_state and not at.success and not at.error


def test_cut_notice_for_a_link_and_a_file_stays_with_the_verdict(isolated_cwd):
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.query_params["text"] = "я" * 8500  # the phone's share menu; checked at once
    at.run()
    assert not at.exception, at.exception
    T = get_translations(at.session_state["lang"])
    assert len(at.session_state["last_result"]["input_text"]) == 8000
    assert [w.value for w in at.warning] == [T["text_truncated"].format(max_chars=8000)]

    at.selectbox(key="mode_select").set_value("file").run()
    at.file_uploader(key="txt_file_uploader").set_value(("big.txt", ("ж" * 8500).encode("utf-8"), "text/plain"))
    [b for b in at.button if b.key and "analysis_form" in b.key][0].click().run()
    assert at.session_state["last_result"]["input_text"] == "ж" * 8000
    notice = [T["file_truncated"].format(max_chars=8000)]
    assert [w.value for w in at.warning] == notice  # once, not twice
    at.selectbox(key="mode_select").set_value("sms").run()
    assert not at.exception, at.exception
    assert _card(at) and [w.value for w in at.warning] == notice


def test_examples_are_hidden_while_a_readable_file_is_attached(isolated_cwd):
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    at.selectbox(key="mode_select").set_value("file").run()

    def examples():
        return [b.key for b in at.button if b.key and b.key.startswith("example_")] + \
               [s.key for s in at.selectbox if s.key == "demo_select"]

    def attach(data):
        at.file_uploader(key="txt_file_uploader").set_value(("m.txt", data, "text/plain"))
        [b for b in at.button if b.key and "analysis_form" in b.key][0].click().run()
        assert not at.exception, at.exception

    assert len(examples()) == 4
    # Already when the file is attached, before the check.
    at.file_uploader(key="txt_file_uploader").set_value(("m.txt", "Привет".encode("utf-8"), "text/plain")).run()
    assert examples() == [] and not _card(at)
    attach(SCAM.encode("utf-8"))
    assert examples() == [] and _card(at)
    attach(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + bytes(range(256)) * 4)  # not text: the box is there to fill
    assert len(examples()) == 4
    attach(SCAM.encode("utf-8"))
    at.selectbox(key="mode_select").set_value("sms").run()
    assert not at.exception, at.exception
    assert len(examples()) == 4


def test_batch_uses_the_chosen_column_and_names_it_with_the_results(isolated_cwd):
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    at.selectbox(key="mode_select").set_value("batch").run()
    data = "from,note,n\nБанк,Срочно, отправьте код,1\nМама,Купи хлеб,2\n".encode("utf-8")
    _batch(at, "a.csv", data, column=" note ")
    assert list(at.dataframe[0].value[get_translations(at.session_state["lang"])["col_text"]]) == ["Срочно, отправьте код", "Купи хлеб"]

    # The name typed next reaches the page only with the button, so the results
    # say which column they are for.
    label = get_translations(at.session_state["lang"])["batch_column"]
    assert f"{label}: note" in [c.value for c in at.caption]
    _batch(at, "a.csv", data, column="from")
    assert f"{label}: from" in [c.value for c in at.caption]
    # The loose piece goes to the chosen column, not to the one with the
    # longest cells, which would be taken without a choice.
    assert list(at.dataframe[0].value[get_translations(at.session_state["lang"])["col_text"]]) == ["Банк,Срочно, отправьте код", "Мама"]
    _batch(at, "a.csv", data, column="other")
    assert "batch_result" not in at.session_state and not at.dataframe


def test_uploaders_speak_the_page_language(isolated_cwd, monkeypatch):
    # Streamlit's own "Upload" and "5MB per file" are English in every language.
    styles = []
    monkeypatch.setattr(st, "html", lambda body, **kw: styles.append(body))
    monkeypatch.setattr(speech, "is_available", lambda: True)
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    uploaders = {"batch": ("batch_file_uploader", ["csv"]), "file": ("txt_file_uploader", ["txt"]),
                 "voice": ("voice_file_uploader", speech.SUPPORTED_AUDIO_TYPES)}
    for mode, (key, types) in uploaders.items():
        at.selectbox(key="mode_select").set_value(mode).run()
        for lang in LANG_OPTIONS:
            styles.clear()
            at.radio(key="lang_selector").set_value(lang).run()
            assert not at.exception, at.exception
            T, css = get_translations(lang), styles[-1]
            assert css.startswith("<style>") and css.count(f".st-key-{key} ") == 4
            # What it promises is what the page takes: the server's limit (for a
            # recording not more than speech.py reads) and the types asked for
            mb = at.file_uploader(key=key).proto.max_upload_size_mb
            if mode == "voice":
                mb = min(mb, speech.MAX_AUDIO_BYTES // 2 ** 20)
            limit = T["upload_limit"].format(mb=mb, types=", ".join(t.upper() for t in types))
            assert f'content: "{T["upload_button"]}";' in css and f'content: "{limit}";' in css
            # Never an empty button: words are hidden only in an element that shows ours
            hidden = [s.strip().rsplit(" > ", 1)[0] for s in css[7:css.index("{ display: none; }")].split(",")]
            assert len(hidden) == 2 and all(f"{h}::after {{ content:" in css for h in hidden)
    # One way to draw an uploader, so that no new one stays English
    assert Path(APP_PATH).read_text(encoding="utf-8").count("st.file_uploader(label,") == 1
    assert len(re.findall(r"= st\.file_uploader\(", Path(APP_PATH).read_text(encoding="utf-8"))) == 0


def test_batch_says_when_a_message_was_cut(isolated_cwd):
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    at.selectbox(key="mode_select").set_value("batch").run()
    notice = get_translations(at.session_state["lang"])["batch_cells_truncated"].format(max_chars=8000)
    _batch(at, "long.csv", f"text\n{'я' * 8001}\nПривет\n".encode("utf-8"))
    assert [w.value for w in at.warning] == [notice]
    at.run()
    assert [w.value for w in at.warning] == [notice]
    _batch(at, "short.csv", f"text\n{'я' * 8000}\nПривет\n".encode("utf-8"))
    assert not at.warning and len(at.dataframe[0].value) == 2


# =========================
# Examples and demo messages in the page language
# =========================
RU, KZ, EN = "🇷🇺 RU", "🇰🇿 KZ", "🇬🇧 EN"
EXAMPLES = {"ex_bank_text": True, "ex_relative_text": True, "ex_safe_text": False}  # key -> is it fraud
DEMOS = {  # option of the demo list -> (key of its message, is it fraud)
    "Fraud SMS": ("demo_fraud_sms_text", True),
    "Fraud Call": ("demo_fraud_call_text", True),
    "Safe Message": ("demo_safe_message_text", False),
    "Fake Delivery": ("demo_fake_delivery_text", True),
    "Fake Prize": ("demo_fake_prize_text", True),
    "Relative Scam": ("demo_relative_scam_text", True),
    "Fake Job Offer": ("demo_fake_job_offer_text", True),
    "Marketplace Prepayment Scam": ("demo_marketplace_scam_text", True),
    "Fake Utility Debt": ("demo_fake_utility_debt_text", True),
    "Investment Scam": ("demo_investment_scam_text", True),
}
READY_TEXTS = {**EXAMPLES, **dict(DEMOS.values())}


def _box(at):
    return at.text_area(key="main_input_text").value


def test_each_language_has_its_own_ready_made_texts():
    def links(text):
        return [u.rstrip(".") for u in re.findall(r"https?://\S+", text)]

    texts = {lang: get_translations(lang) for lang in (RU, KZ, EN)}
    for key in READY_TEXTS:
        ru, kz, en = (texts[lang][key] for lang in (RU, KZ, EN))
        assert re.search("[әғқңөұүһі]", kz.lower()), kz
        assert re.search("[а-я]", ru.lower()) and not re.search("[әғқңөұүһі]", ru.lower()), ru
        assert not re.search("[а-яәғқңөұүһі]", en.lower()), en
        assert links(ru) == links(kz) == links(en), key  # the same situation, no other site


def test_examples_and_demos_fill_the_box_in_the_page_language(isolated_cwd):
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    assert at.selectbox(key="demo_select").options == [get_translations(RU)[k.removesuffix("_text")] for k, _ in DEMOS.values()]
    for lang in (KZ, EN, RU):
        T = get_translations(lang)
        at.radio(key="lang_selector").set_value(lang).run()
        for key in EXAMPLES:
            at.button(key=f"example_{key.split('_')[1]}").click().run()
            assert _box(at) == T[key]
        for option, (key, _fraud) in DEMOS.items():
            at.selectbox(key="demo_select").set_value(option).run()
            assert _box(at) == T[key]
        assert not at.exception, at.exception


def test_ready_made_texts_get_the_verdict_their_label_promises(isolated_cwd):
    # All of them at once, through the page's own scoring (batch mode). A text
    # that fails here is reworded; the model and the rules stay as they are.
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    at.selectbox(key="mode_select").set_value("batch").run()
    cases = [(get_translations(lang)[key], fraud) for lang in (RU, KZ, EN) for key, fraud in READY_TEXTS.items()]
    csv = pd.DataFrame({"text": [text for text, _ in cases]}).to_csv(index=False)
    _batch(at, "examples.csv", csv.encode("utf-8"))
    rows = at.session_state["batch_result"]["rows"]
    assert len(rows) == len(cases)
    for (text, fraud), (_shown, prob) in zip(cases, rows):
        level = risk_level(prob)[0]
        assert level in (("high", "critical") if fraud else ("low",)), (text, level, prob)


def test_language_switch_keeps_the_text_and_offers_the_demo_again(isolated_cwd):
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    at.selectbox(key="demo_select").set_value("Fake Prize").run()
    ru_text = get_translations(RU)["demo_fake_prize_text"]
    _submit_message(at, _box(at))
    assert at.session_state["last_result"]["risk_class"] in ("risk-high", "risk-critical")

    at.radio(key="lang_selector").set_value(KZ).run()
    assert not at.exception, at.exception
    assert _box(at) == ru_text and _card(at)  # the text and the verdict on it stay
    assert at.selectbox(key="demo_select").value is None  # so that the same demo can be picked again
    at.selectbox(key="demo_select").set_value("Fake Prize").run()
    assert _box(at) == get_translations(KZ)["demo_fake_prize_text"]
    assert "last_result" not in at.session_state and _card(at) is None

    # "Check something else" empties the box and the list as before
    _submit_message(at, _box(at))
    assert at.session_state["last_result"]["risk_class"] in ("risk-high", "risk-critical")
    [b for b in at.button if b.label == get_translations(KZ)["check_another"]][0].click().run()
    assert _box(at) == "" and at.selectbox(key="demo_select").value is None

    # The visitor's own words are not replaced either. The text is sent first:
    # unsent text exists only in the browser, which never sends it with a
    # language switch, and AppTest drops it on such a run (Streamlit 1.69).
    # Unsent text stays on the page because the form and the box stay the same.
    _submit_message(at, "Мой текст")
    before = _box_keys(at)
    for lang in (EN, RU, KZ):
        at.radio(key="lang_selector").set_value(lang).run()
        assert not at.exception, at.exception
        assert _box(at) == "Мой текст" and _card(at)
        assert _box_keys(at) == before


# =========================
# The verdict is for the text in the box, not for what was typed before it
# =========================
def _box_keys(at):
    """(form of the message box, key of the container around that form)."""
    containers = [m.group() for block in at.main
                  if (m := re.search(r"message_box_\d+", getattr(getattr(block, "proto", None), "id", "")))]
    assert len(containers) == 1, containers
    return at.text_area(key="main_input_text").form_id, containers[0]


def test_every_text_the_code_puts_into_the_box_comes_with_a_new_form(isolated_cwd):
    # The browser keeps the text that was typed but not sent with the FORM and
    # sends it with the button, although the box shows the example picked since:
    # a scam in the box got the calm verdict of "hello". AppTest has no unsent
    # text, so this checks what drops it: another form and another box.
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    seen = [_box_keys(at)]

    def filled(text):
        assert not at.exception, at.exception
        assert _box(at) == text
        form, container = _box_keys(at)
        assert form not in [f for f, _ in seen] and container not in [c for _, c in seen]
        seen.append((form, container))

    def kept():
        assert not at.exception, at.exception
        assert _box_keys(at) == seen[-1]

    T = get_translations(RU)
    at.button(key="example_bank").click().run()
    filled(T["ex_bank_text"])
    at.button(key="example_bank").click().run()  # the same one again: typed text may be over it
    filled(T["ex_bank_text"])
    at.selectbox(key="demo_select").set_value("Fake Prize").run()
    filled(T["demo_fake_prize_text"])

    # What the visitor does must not re-create the box: it would lose the text
    # being typed, the cursor and the phone's keyboard.
    _submit_message(at, _box(at))
    kept()
    at.radio(key="lang_selector").set_value(KZ).run()
    kept()
    at.selectbox(key="mode_select").set_value("call").run()
    kept()
    _submit_message(at, "Мой текст")
    kept()
    _submit_message(at, " ")
    kept()

    _submit_message(at, "Мой текст")
    [b for b in at.button if b.label == get_translations(KZ)["check_another"]][0].click().run()
    filled("")

    at.selectbox(key="mode_select").set_value("file").run()
    kept()
    _submit_message(at, "Мой текст")
    kept()
    at.file_uploader(key="txt_file_uploader").set_value(("m.txt", b"\x89PNG\r\n\x1a\n" + bytes(range(256)), "text/plain")).run()
    filled("")
    at.run()  # once per file
    kept()


def test_a_link_with_a_text_opens_a_new_form(isolated_cwd):
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    before = _box_keys(at)
    at.query_params["text"] = SCAM
    at.run()
    assert not at.exception, at.exception
    assert _box(at) == at.session_state["last_result"]["input_text"] == SCAM
    after = _box_keys(at)
    assert after[0] != before[0] and after[1] != before[1]
    at.run()
    assert _box_keys(at) == after


def test_a_transcript_comes_with_a_new_form(isolated_cwd, monkeypatch, request):
    # test_speech.py checks real decoding, where speech-to-text is installed.
    # The app caches the None model below for the whole process: a later voice
    # test would get it instead of its own model.
    request.addfinalizer(st.cache_resource.clear)
    monkeypatch.setattr(speech, "is_available", lambda: True)
    monkeypatch.setattr(speech, "load_model", lambda size=None: None)
    monkeypatch.setattr(speech, "transcribe", lambda model, audio, language=None: {
        "text": SCAM, "language": "ru", "duration": 3.0, "truncated": False})
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    at.selectbox(key="mode_select").set_value("voice").run()
    before = _box_keys(at)
    at.file_uploader(key="voice_file_uploader").set_value(("call.wav", b"RIFF", "audio/wav")).run()
    assert _box_keys(at) == before
    at.button(key="voice_transcribe_btn").click().run()
    assert not at.exception, at.exception
    assert _box(at) == SCAM
    after = _box_keys(at)
    assert after[0] != before[0] and after[1] != before[1]


def test_only_set_box_writes_the_message_box():
    # Everything else must go through it, or the new text has the old form.
    tree = ast.parse(Path(APP_PATH).read_text(encoding="utf-8"))
    set_box = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "set_box")

    def writes(root):
        return [n.lineno for n in ast.walk(root) if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store)
                and isinstance(n.slice, ast.Constant) and n.slice.value == "main_input_text"]

    assert len(writes(set_box)) == 1 and writes(tree) == writes(set_box)


# ---------------------------------------------------------------------------
# The visitor's local time
# ---------------------------------------------------------------------------
class _ServerClock(datetime):
    """A server on UTC, as on Streamlit Cloud, stopped at one moment. So these
    tests do not depend on the time zone of the PC they run on."""
    @classmethod
    def now(cls, tz=None):
        moment = datetime(2026, 12, 31, 20, 9, 30, tzinfo=timezone.utc)
        return moment.astimezone(tz) if tz else moment.replace(tzinfo=None)


@pytest.mark.parametrize("browser_zone, expected", [
    ("Asia/Tokyo", datetime(2027, 1, 1, 5, 9, 30)),
    ("America/New_York", datetime(2026, 12, 31, 15, 9, 30)),
    ("Asia/Almaty", datetime(2027, 1, 1, 1, 9, 30)),
    # no zone, or a name that is not one: Kazakhstan's time
    *[(bad, datetime(2027, 1, 1, 1, 9, 30))
      for bad in (None, "", "Mars/Base", "America", "../../etc/passwd", "a\0b", "x" * 300)],
])
def test_local_now_is_the_visitors_time_not_the_servers(browser_zone, expected):
    ns = _from_app("local_now", datetime=_ServerClock, timedelta=timedelta, timezone=timezone, ZoneInfo=ZoneInfo,
                   st=SimpleNamespace(context=SimpleNamespace(timezone=browser_zone)))
    now = ns["local_now"]()
    assert now == expected and now.tzinfo is None


def test_local_now_in_almaty_does_not_need_a_fresh_zone_table():
    def old_table(name):  # Almaty before 1 March 2024
        return timezone(timedelta(hours=6))
    ns = _from_app("local_now", datetime=_ServerClock, timedelta=timedelta, timezone=timezone, ZoneInfo=old_table,
                   st=SimpleNamespace(context=SimpleNamespace(timezone="Asia/Almaty")))
    assert ns["local_now"]() == datetime(2027, 1, 1, 1, 9, 30)


def test_a_check_is_saved_with_the_visitors_time(isolated_cwd, monkeypatch):
    # Kiritimati is UTC+14 all year: no server and no PC of ours is there.
    monkeypatch.setattr(type(st.context), "timezone", property(lambda self: "Pacific/Kiritimati"))
    # The report for the team must not ask the server for the date either.
    monkeypatch.setattr(mistakes, "date", None)

    def there():
        return (datetime.now(timezone.utc) + timedelta(hours=14)).replace(tzinfo=None, microsecond=0)

    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    before = there()
    _submit_message(at, SCAM)
    assert not at.exception, at.exception
    saved = datetime.strptime(at.session_state["history"][-1]["Time"], "%Y-%m-%d %H:%M:%S")
    assert before <= saved <= there()
    assert f">{saved:%d.%m %H:%M}</time>" in _history_html(at)

    at.button(key="fb_no").click().run()
    assert not at.exception, at.exception
    day = at.session_state["mistakes"][0]["date_collected"]
    assert before.date().isoformat() <= day <= there().date().isoformat()


def test_nothing_a_visitor_sees_reads_the_servers_clock():
    # That must go through local_now(). Left: the shared feedback file and the cooldown.
    app = Path(APP_PATH).read_text(encoding="utf-8")
    assert [line.strip() for line in re.findall(r".*datetime\.now\(\).*", app)] == [
        'return when >= datetime.now() - timedelta(days=FEEDBACK_RETENTION_DAYS)',
        '"Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),',
        'st.session_state["deep_analysis_last_click"] = datetime.now()']


# ---------------------------------------------------------------------------
# A one-time-code SMS with an address outside the official list
# ---------------------------------------------------------------------------
CODE_WITH_LINK = "Код: 4821. Никому не сообщайте код. вход.evil.biz"


@pytest.mark.parametrize("text, model, shown", [
    (CODE_WITH_LINK, 0.14, 0.4), (CODE_WITH_LINK, 0.45, 0.45), (CODE_WITH_LINK, 0.93, 0.93),
    ("Код: 4821. Никому не сообщайте код. kaspi.kz", 0.93, 0.35), ("Код: 4821. Никому не сообщайте код.", 0.14, 0.14),
    ("Привет, урок перенесли на пятницу", 0.14, 0.14),
])
def test_code_sms_with_an_outside_address_is_at_least_yellow(text, model, shown):
    import numpy as np

    names = ("is_code_notification", "CODE_NOTIFICATION_CAP", "is_code_with_outside_link", "CODE_OUTSIDE_LINK_FLOOR")
    predict = _from_app("ensemble_predict", np=np, **{n: getattr(fraud_logic, n) for n in names}, fraud_model=SimpleNamespace(
        score=lambda texts, feats: {"average": [model] * len(texts), "final": [model] * len(texts)}))["ensemble_predict"]
    assert list(predict([{}, {}], [text, text])["final"]) == [shown, shown]
    assert risk_level(fraud_logic.CODE_OUTSIDE_LINK_FLOOR)[0] == "mid"


def test_outside_address_note_is_on_the_page_and_in_the_report(isolated_cwd, monkeypatch):
    from streamlit.delta_generator import DeltaGenerator

    files = []
    monkeypatch.setattr(DeltaGenerator, "download_button", lambda self, label, data, *a, **k: files.append(str(data)))

    def notes(name):
        return {get_translations(lang)[name] for lang in LANG_OPTIONS}

    outside, genuine, warning = map(notes, ("code_outside_link_note", "code_notification_note", "warning_language_note"))
    assert len(outside) == 3
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    # warning language too: only the note about the address is shown
    _submit_message(at, "Осторожно, мошенники! " + CODE_WITH_LINK)
    assert not at.exception, at.exception
    result = at.session_state["last_result"]
    assert result["code_outside_link"] is True and result["warning_language"] is True
    assert result["prob"] >= 0.4
    for lang in LANG_OPTIONS:
        files.clear()
        at.radio(key="lang_selector").set_value(lang).run()
        assert not at.exception, at.exception
        note = get_translations(lang)["code_outside_link_note"]
        assert [i.value for i in at.info if i.value in outside | genuine | warning] == [note]
        assert note in next(f for f in files if "AI Fraud Detector Report" in f)

    files.clear()
    _submit_message(at, "Код: 4821. Никому не сообщайте код. kaspi.kz")
    assert not at.exception, at.exception
    assert at.session_state["last_result"]["code_outside_link"] is False
    note = get_translations(lang)["code_notification_note"]
    assert [i.value for i in at.info if i.value in outside | genuine | warning] == [note]
    report = next(f for f in files if "AI Fraud Detector Report" in f)
    assert note in report and not any(n in report for n in outside)


def test_todo_steps_leave_the_link_to_the_note_about_it():
    # the note says it with the exception: enter the code where you requested it
    steps = _advice_ns()["todo_steps"]
    found = {"has_link": 1, "secret_count": 1, "pressure_count": 1}
    assert steps("mid", "mid_advice", found, "") == ["act_link", "act_code", "act_pause"]
    assert steps("mid", "mid_advice", found, "", code_outside_link=True) == ["act_code", "act_pause"]
    assert "act_link" not in steps("high", "bad_advice", found, "", code_outside_link=True)
