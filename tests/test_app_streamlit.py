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
import json
import tomllib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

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
    # The uploader lives inside st.form, and newer Streamlit (>=1.6x) only
    # commits a form widget's value on submit, so the truncation warning is
    # checked after submitting rather than after a bare rerun.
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
            "Time": "2026-01-01 00:00:00",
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
        "Time": "2026-01-01 00:00:00",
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
    # The red advice already says most actions. The one that was left stood
    # there as "1" without a "2", and the cut to four actions was made before
    # the repeated ones were taken out, so a fifth one could get lost.
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    T = get_translations(at.session_state["lang"])

    _submit_message(at, "Здравствуйте, это служба безопасности банка. Срочно назовите код из SMS, "
                        "чтобы отменить перевод, или откройте http://kaspi-login.xyz")
    assert at.session_state["last_result"]["risk_class"] in ("risk-high", "risk-critical")
    assert f'<ol class="todo-list todo-one"><li>{T["act_pause"]}</li></ol>' in _html(at)

    _submit_message(at, "Мама, я попал в аварию, срочно переведи деньги на карту, никому не говори")
    assert at.session_state["last_result"]["risk_class"] in ("risk-high", "risk-critical")
    page = _html(at)
    assert f'<ol class="todo-list"><li>{T["act_relative"]}</li><li>{T["act_pause"]}</li></ol>' in page
    assert 'class="todo-list todo-one"' not in page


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
