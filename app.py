import html
import io
import json
import logging
import os
import threading
import time
import uuid
import zipfile
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo
import base64
import importlib
import re
import sys
import text_normalize
import mistakes
import deep_analysis
import fraud_logic
import fraud_model
import message_files
import speech
import translations


def _reload_changed_local_modules():
    """Streamlit Cloud pulls a new commit into the RUNNING server: app.py is
    re-executed, but modules it imports stay as they were first imported.
    A merge that adds a translation key then crashes with KeyError until
    someone reboots the app (this happened with "share_title"). Reload our
    own modules whenever their file changed since they were loaded."""
    # In dependency order. If any changed, reload it and everything after it
    # (fraud_logic does `from text_normalize import ...`, so it must be
    # reloaded to pick up a new text_normalize).
    mods = (text_normalize, mistakes, fraud_logic, fraud_model, speech, deep_analysis, message_files,
            translations)
    changed = False
    for mod in mods:
        mod = sys.modules.get(mod.__name__, mod)
        path = getattr(mod, "__file__", None)
        if not path:
            continue
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            continue
        loaded = getattr(mod, "_loaded_mtime", None)
        if loaded is None and not changed:
            mod._loaded_mtime = mtime
        elif changed or mtime != loaded:
            changed = True
            importlib.reload(mod)
            sys.modules[mod.__name__]._loaded_mtime = mtime


_reload_changed_local_modules()
fm = fraud_model
from fraud_logic import (
    domain_flags, extract_features, risk_level, risk_percent, reason_keys, advice_key, highlight_text,
    sanitize_for_csv, is_code_notification, CODE_NOTIFICATION_CAP,
    is_code_with_outside_link, CODE_OUTSIDE_LINK_FLOOR,
    has_warning_language,
)
from translations import LANG_OPTIONS, LANG_LABELS, OLD_LANG_MAP, DEFAULT_LANG, get_translations

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("ai_fraud_detector")

# Anchor every relative file path (logo, icons, browser-extension source,
# session data) to this script's own directory rather than the process's
# current working directory. "streamlit run /abs/path/app.py" does NOT
# guarantee cwd == this file's folder — it depends on how/from where the
# process was launched (differs across local dev launchers, Docker WORKDIR,
# systemd services, etc.). A bare relative path like Path("logo.png") silently
# resolves to nothing (not an error) when cwd is wrong, degrading the hero
# logo to a plain emoji fallback with no visible error. BASE_DIR makes path
# resolution independent of launch context.
BASE_DIR = Path(__file__).resolve().parent

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="AI Fraud Detector",
    # The real branded favicon (static/icon.png) is injected into window.top's
    # <head> by the PWA script below. Using it here too (rather than a generic
    # emoji) means the very first paint already shows the correct icon instead
    # of a placeholder that gets swapped a moment later.
    page_icon=str(BASE_DIR / "static" / "icon.png"),
    layout="wide",
    # Opened from the phone's Share menu: go straight to the verdict instead
    # of covering it with the sidebar (which fills the whole screen on mobile).
    initial_sidebar_state="collapsed" if any(k in st.query_params for k in ("title", "text", "url")) else "expanded",
)

# Real SMS/chat messages and call transcripts are rarely more than a couple
# thousand characters; this caps pathological pastes (e.g. an entire
# document dropped in by mistake) that would otherwise slow down feature
# extraction/model inference and, for the Deep Analysis feature, burn
# unnecessary Anthropic API tokens.
MAX_INPUT_CHARS = 8000

# This app runs as a single shared process (e.g. Streamlit Community Cloud),
# so one visitor uploading a huge CSV would run extract_features() + 4-model
# inference over every row and could stall the app for every other visitor.
# Capping the batch size keeps worst-case batch latency bounded regardless
# of how large a file gets uploaded.
MAX_BATCH_ROWS = 500

# =========================
# PWA SUPPORT (installable "Add to Home Screen" on mobile)
# =========================
# Streamlit renders st.markdown into the page body, not the document <head>,
# so a manifest link / theme-color meta / service worker registration can
# only be added by reaching into the real top-level document from inside an
# st.iframe.
#
# IMPORTANT: use window.top, not window.parent. Streamlit Community Cloud
# wraps the actual app in its OWN nested "streamlitApp" iframe inside the
# real top-level page, so this component lives two frames deep. window.parent
# only reaches that middle iframe (confirmed by inspecting a live deployment:
# our tags landed in the streamlitApp iframe's <head>, while the real outer
# page still showed Streamlit Cloud's own manifest/icon). window.top always
# jumps straight to the true outermost document regardless of nesting depth.
#
# IMPORTANT #2: don't hardcode "/app/static/..." as an absolute, root-relative
# path. Streamlit Community Cloud proxies the actual app (including static
# files) only under an internal "/~/+/" path prefix — a request to the bare
# "/app/static/icon.png" at the domain root gets swallowed by Streamlit
# Cloud's own routing and returns its wrapper HTML instead of our file
# (confirmed with a direct fetch against a live deployment: 200 OK but
# text/html, not image/png). That prefix is Cloud-specific and doesn't exist
# on Codespaces/self-hosted, so hardcoding it would break those instead.
# Fix: resolve the static path against window.parent.location — the actual
# app iframe's own URL — which already contains whatever prefix the current
# host needs, then use that fully-resolved absolute URL on window.top's tags.
#
# Hosts like Streamlit Community Cloud inject their OWN <link rel="manifest">
# / favicon tags for their platform branding, so this must forcibly replace
# any existing tags rather than skip-if-present, or our icon never wins.
#
# Bump this whenever the icon/manifest content changes. Browsers (especially
# iOS Safari) cache favicons/manifests very aggressively, sometimes
# independent of a normal page reload — appending a version query string
# forces a fresh fetch instead of relying on the user to clear their cache.
# If you change static/manifest.json or static/icon.png, bump this AND the
# matching "?v=" inside static/manifest.json's own icon entries.
PWA_ASSET_VERSION = "5"

st.iframe("""
<script>
(function () {
    const topDoc = window.top.document;
    const v = "__PWA_VERSION__";
    const baseHref = window.parent.location.href;

    function resolvedUrl(path) {
        return new URL(path, baseHref).href + '?v=' + v;
    }

    function setLink(rel, path, type) {
        topDoc.querySelectorAll('link[rel="' + rel + '"]').forEach(function (el) {
            el.remove();
        });
        const link = topDoc.createElement('link');
        link.rel = rel;
        link.href = resolvedUrl(path);
        if (type) link.type = type;
        topDoc.head.appendChild(link);
    }

    setLink('manifest', 'app/static/manifest.json');
    setLink('icon', 'app/static/icon.png', 'image/png');
    setLink('shortcut icon', 'app/static/icon.png', 'image/png');
    setLink('alternate icon', 'app/static/icon.png', 'image/png');
    setLink('apple-touch-icon', 'app/static/icon.png');

    function setMeta(selector, attrs) {
        topDoc.querySelectorAll(selector).forEach(function (el) { el.remove(); });
        const meta = topDoc.createElement('meta');
        Object.keys(attrs).forEach(function (key) { meta.setAttribute(key, attrs[key]); });
        topDoc.head.appendChild(meta);
    }

    setMeta('meta[name="theme-color"]', { name: 'theme-color', content: '#F6F4EF' });

    // Link-preview metadata (Slack/WhatsApp/Twitter/iMessage unfurls, search
    // snippets) so the very first impression of this site - the shared-link
    // card, before anyone even opens it - looks intentional and branded
    // instead of a bare/generic title.
    const SITE_TITLE = 'AI Fraud Detector';
    const SITE_DESC = 'AI prototype for detecting fraud in SMS, messages, and call transcripts.';
    const SITE_IMAGE = resolvedUrl('app/static/icon.png');

    setMeta('meta[name="description"]', { name: 'description', content: SITE_DESC });
    setMeta('meta[property="og:type"]', { property: 'og:type', content: 'website' });
    setMeta('meta[property="og:url"]', { property: 'og:url', content: baseHref });
    setMeta('meta[property="og:title"]', { property: 'og:title', content: SITE_TITLE });
    setMeta('meta[property="og:description"]', { property: 'og:description', content: SITE_DESC });
    setMeta('meta[property="og:image"]', { property: 'og:image', content: SITE_IMAGE });
    setMeta('meta[name="twitter:card"]', { name: 'twitter:card', content: 'summary' });
    setMeta('meta[name="twitter:title"]', { name: 'twitter:title', content: SITE_TITLE });
    setMeta('meta[name="twitter:description"]', { name: 'twitter:description', content: SITE_DESC });
    setMeta('meta[name="twitter:image"]', { name: 'twitter:image', content: SITE_IMAGE });

    // iPhone Shortcut links use "#text=..." (a fragment): unlike "?text=",
    // browsers keep a fragment through any redirect the host does on first
    // visit. Turn it into "?text=..." so the Python side can read it. Runs
    // via a <script> added to the TOP document because this iframe is
    // sandboxed and may not navigate the top window itself.
    try {
        const topLoc = window.top.location;
        const m = /^#text=(.*)$/s.exec(topLoc.hash || '');
        if (m && !/[?&](text|text_missing)=/.test(topLoc.search)) {
            // An empty "#text=" means the Shortcut ran without any input
            // (e.g. started after copying, without "Get Clipboard" set up):
            // tell the page so it can explain the fix instead of an empty box.
            const target = topLoc.origin + topLoc.pathname +
                (m[1].trim() ? '?text=' + m[1] : '?text_missing=1');
            const s = topDoc.createElement('script');
            s.textContent = 'location.replace(' + JSON.stringify(target) + ');';
            topDoc.head.appendChild(s);
        }
    } catch (e) {}

    if ('serviceWorker' in navigator) {
        navigator.serviceWorker.register(resolvedUrl('app/static/sw.js')).catch(function () {});
    }
})();
</script>
""".replace("__PWA_VERSION__", PWA_ASSET_VERSION), height=1, width=1)

# =========================
# LOGO HELPER
# =========================
@st.cache_data(show_spinner=False)
def image_to_base64(path: str) -> str:
    """Reads an image file and returns it as a base64 string, so it can be
    embedded directly in HTML (e.g. <img src="data:image/png;base64,...">)
    without a separate network request. Cached so the file is only read once
    per session instead of on every Streamlit rerun."""
    file_path = Path(path)
    if not file_path.exists():
        return ""
    return base64.b64encode(file_path.read_bytes()).decode()

LOGO_B64 = image_to_base64(str(BASE_DIR / "logo.png"))
LOGO_HTML = f"data:image/png;base64,{LOGO_B64}" if LOGO_B64 else ""

# =========================
# BROWSER EXTENSION DOWNLOAD
# =========================
# Zips browser-extension/ in memory so users can get the extension straight
# from the site instead of needing a GitHub account/visit. Built from the
# folder on disk (not a prebuilt artifact committed to the repo) so it can
# never drift out of sync with the actual extension source.
EXTENSION_DIR = BASE_DIR / "browser-extension"
EXTENSION_EXCLUDED_DIRS = {"tests", "node_modules"}
EXTENSION_EXCLUDED_FILES = {"package.json", "package-lock.json"}

def _extension_files() -> list[Path]:
    files = []
    for path in sorted(EXTENSION_DIR.rglob("*")):
        if not path.is_file():
            continue
        if EXTENSION_EXCLUDED_DIRS & set(path.relative_to(EXTENSION_DIR).parts):
            continue
        if path.name in EXTENSION_EXCLUDED_FILES:
            continue
        files.append(path)
    return files


def extension_fingerprint() -> tuple:
    """Changes whenever an extension file changes. Passed to the cached
    builder below so a redeploy with a new extension never serves the old
    ZIP from cache (st.cache_data keys on arguments + the function's own
    source, which doesn't change when only the extension files do)."""
    return tuple((str(p.relative_to(EXTENSION_DIR)), p.stat().st_mtime_ns, p.stat().st_size)
                 for p in _extension_files())


def extension_version() -> str:
    try:
        return json.loads((EXTENSION_DIR / "manifest.json").read_text(encoding="utf-8"))["version"]
    except Exception:
        return ""


@st.cache_data(show_spinner=False, max_entries=2)
def build_extension_zip(fingerprint: tuple = ()) -> bytes:
    """Packages browser-extension/ (excluding dev-only files like tests/ and
    package.json) into a ZIP a user can unpack and load unpacked into
    Chrome/Edge. Cached per `fingerprint` (see extension_fingerprint)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in _extension_files():
            zf.write(path, Path("browser-extension") / path.relative_to(EXTENSION_DIR))
    return buf.getvalue()

# =========================
# HISTORY & FEEDBACK PERSISTENCE
# =========================
# history.json used to be a single file shared by every visitor to this
# Streamlit instance. On a multi-user deployment (one server process
# serving many concurrent browser sessions, e.g. Streamlit Community Cloud)
# that meant every session's analyzed messages — often pasted bank/personal
# text people are actively worried about — showed up in every OTHER
# session's History tab. History is now scoped to a random per-session id
# stored in st.session_state, so one visitor's data is never visible to
# another. feedback.json stays a single shared file by design (its whole
# purpose is aggregating labeled examples across users for future dataset
# improvement, and — unlike history — it's never displayed back to any
# user), but appends now go through a lock + read-modify-write against the
# live file instead of persisting a session-local copy of the whole list,
# so two concurrent submissions can no longer silently overwrite each
# other. All writes are atomic (temp file + os.replace) so a crash
# mid-write can't leave a corrupted, unparseable JSON file behind.
#
# Deliberately CWD-relative (NOT BASE_DIR-anchored like the static assets
# above) since this is writable runtime data, not read-only files shipped
# with the repo: the test suite sandboxes it via monkeypatch.chdir(tmp_path)
# (see tests/test_app_streamlit.py's isolated_cwd fixture) so tests never
# touch the real session_data/feedback.json, and pinning it to the process's
# working directory the same way lets an operator control where data is
# persisted (e.g. a mounted volume) without editing code.
DATA_DIR = Path("session_data")
FEEDBACK_FILE = Path("feedback.json")
# Retention limits. Both files are written by every visitor and neither used to
# be bounded, so a long-running public deployment grew without limit AND kept
# people's messages forever. History keeps the newest N checks per session, the
# shared feedback file keeps the newest N rows, and history files belonging to
# sessions that never came back are deleted after a month, like feedback rows.
MAX_HISTORY_ENTRIES = 50
HISTORY_TEXT_CHARS = 70  # the note under "My checks" names this number
MAX_FEEDBACK_ENTRIES = 5000
HISTORY_RETENTION_DAYS = 30
# The note under "Was it right?" names both numbers.
FEEDBACK_TEXT_CHARS = 200
FEEDBACK_RETENTION_DAYS = 30
_prune_done = False

def _prune_old_history(directory=DATA_DIR, days=HISTORY_RETENTION_DAYS):
    """Deletes history files last written more than `days` days ago and returns
    how many were removed. Runs on every page run: Streamlit executes this file
    anew each time, so _prune_done only stops a second scan within one run."""
    global _prune_done
    if _prune_done:
        return 0
    _prune_done = True
    cutoff = time.time() - days * 86400
    removed = 0
    try:
        for path in Path(directory).glob("history_*.json"):
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
                    removed += 1
            except OSError:
                logger.warning("Failed to prune %s", path, exc_info=True)
    except OSError:
        logger.warning("Failed to scan %s for old history files", directory, exc_info=True)
    return removed

_prune_old_history()

def _session_id():
    """A random id generated once per browser session (not per rerun),
    used to give each visitor their own history file."""
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = uuid.uuid4().hex
    return st.session_state["session_id"]

def _history_file():
    return DATA_DIR / f"history_{_session_id()}.json"

def _load_json(path):
    """Reads a JSON list. Anything unreadable, corrupt, or not a list is
    treated as empty: these files are written only by this app, but a partial
    restore or an operator edit must not turn the next feedback click into an
    unhandled AttributeError."""
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):  # broken JSON or broken UTF-8
            logger.warning("Failed to read/parse %s, treating as empty", path, exc_info=True)
            return []
        if not isinstance(data, list):
            logger.warning("%s did not contain a JSON list, treating as empty", path)
            return []
        return data
    return []

def _atomic_write_json(path, data):
    """Writes via a temp file + os.replace so a reader (or a crash) never
    observes a half-written file."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
        tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
    except OSError:
        logger.warning("Failed to write %s", path, exc_info=True)

def load_history():
    """Loads this browser session's own past analysis results, so the
    History tab survives an app restart/rerun without ever showing another
    visitor's data. Only the newest MAX_HISTORY_ENTRIES are kept."""
    return _load_json(_history_file())[-MAX_HISTORY_ENTRIES:]

def save_history(history):
    """Writes this session's history list back to its own file, keeping only
    the newest MAX_HISTORY_ENTRIES entries so the file - and the server disk
    behind it - cannot grow without limit. Called after every analysis and
    after clearing history."""
    _atomic_write_json(_history_file(), list(history)[-MAX_HISTORY_ENTRIES:])

@st.cache_resource(show_spinner=False)
def _feedback_lock():
    """One lock for the whole server. A plain module-level lock would be a new
    one in every page run (see _prune_old_history), and a click in one session
    could then write back the rows another session has just deleted."""
    return threading.Lock()

def _is_recent_feedback(row):
    """Whether a feedback row is young enough to keep. A row whose Time is
    missing or unreadable counts as old: nobody can tell when it is due."""
    try:
        when = datetime.strptime(row["Time"], "%Y-%m-%d %H:%M:%S")
    except (KeyError, TypeError, ValueError):
        return False
    return when >= datetime.now() - timedelta(days=FEEDBACK_RETENTION_DAYS)

def _update_feedback(change=lambda rows: rows):
    """Rewrites the shared feedback.json as change(rows younger than
    FEEDBACK_RETENTION_DAYS), under a lock and re-reading the file first so a
    concurrent submission from another session isn't lost. Only the newest
    MAX_FEEDBACK_ENTRIES rows are kept. Writes nothing if nothing changed."""
    with _feedback_lock():
        current = _load_json(FEEDBACK_FILE)
        kept = change([row for row in current if _is_recent_feedback(row)])[-MAX_FEEDBACK_ENTRIES:]
        if kept != current:
            _atomic_write_json(FEEDBACK_FILE, kept)

def append_feedback_entry(entry):
    """Appends one "was this correct?" entry to the shared feedback.json."""
    _update_feedback(lambda rows: rows + [entry])

def delete_feedback_of(session_id):
    """Deletes one session's rows from the shared feedback.json."""
    _update_feedback(lambda rows: [row for row in rows if row.get("Session") != session_id])

_update_feedback()  # old rows go when anyone opens the site, like old history files

# =========================
# DEEP ANALYSIS (optional, external — sends text to the Anthropic API)
# =========================
# Unlike the rest of the app, this feature sends the message text to a
# third-party API and therefore breaks the "nothing leaves your device"
# guarantee. It's opt-in per analysis (a button, not an automatic call) and
# clearly labeled as such in the UI. Configure via Streamlit secrets:
#   .streamlit/secrets.toml -> ANTHROPIC_API_KEY = "sk-ant-..."
# (never commit that file — it's already in .gitignore) or the
# ANTHROPIC_API_KEY environment variable for non-Streamlit-Cloud hosts.
# The prompt building, response handling and cooldown live in
# deep_analysis.py (no Streamlit import) so they are unit-tested - see
# tests/test_deep_analysis.py. Only the cooldown length is needed here, for the
# caption under the button.
DEEP_ANALYSIS_COOLDOWN_SECONDS = deep_analysis.DEEP_ANALYSIS_COOLDOWN_SECONDS

def get_anthropic_api_key():
    """Reads the API key from Streamlit secrets first, then the
    environment. Returns None (not an error) if unconfigured, so the
    feature can degrade gracefully instead of crashing the app."""
    try:
        key = st.secrets.get("ANTHROPIC_API_KEY")
        if key:
            return key
    except FileNotFoundError:
        # No secrets.toml present — expected when the key is configured via
        # environment variable instead. StreamlitSecretNotFoundError
        # subclasses FileNotFoundError.
        pass
    return os.environ.get("ANTHROPIC_API_KEY")

def run_deep_analysis(text, lang_name):
    """Second opinion from Claude for this message. Delegates to
    deep_analysis.analyse(), which builds the injection-hardened prompt (the
    message is data between fixed markers, never part of the instructions) and
    raises DeepAnalysisError for the two expected failures; network/API errors
    propagate, and the caller shows a friendly message for all of them."""
    return deep_analysis.analyse(text, lang_name, get_anthropic_api_key())

# =========================
# LANGUAGE
# =========================
# LANG_OPTIONS, OLD_LANG_MAP, and all translated strings live in
# translations.py, which validates at import time that every language has
# the same set of keys (see validate_translations() there).
if "lang" not in st.session_state:
    st.session_state.lang = DEFAULT_LANG

st.session_state.lang = OLD_LANG_MAP.get(st.session_state.lang, st.session_state.lang)

if st.session_state.lang not in LANG_OPTIONS:
    st.session_state.lang = DEFAULT_LANG

def apply_lang_change():
    """Runs before the rerun triggered by the radio click, so the new
    language is already in session_state when the script body executes
    (avoids needing a second, explicit st.rerun())."""
    # .get() rather than a bare attribute read: on Streamlit Cloud, a
    # browser tab reconnecting after a redeploy can fire this callback
    # before "lang_selector" is re-initialized in the fresh session state —
    # fall back to the current language instead of crashing.
    st.session_state.lang = st.session_state.get("lang_selector", st.session_state.lang)
    # Re-assign the mode so the browser gets it again under the new
    # language's label (otherwise the switch keeps showing the old wording).
    if "mode_select" in st.session_state:
        st.session_state["mode_select"] = st.session_state["mode_select"]
    # The text in the box stays as it is, but the demo list goes back to its
    # placeholder: picking the same demo again gives it in the new language.
    if "demo_select" in st.session_state:
        st.session_state["demo_select"] = None

lang = st.session_state.lang
T = get_translations(lang)


def set_box(text):
    """Put a text into the message box: the ONLY way the code may write it.

    The browser keeps what was typed but not sent with the form and sends that
    with the button, even when the box has since been given another text here:
    the example stood in the box and the verdict was about the visitor's own
    words. So every text set here comes with a new form and a new box
    (box_no is in both keys), which know nothing about the old one."""
    st.session_state["main_input_text"] = text
    st.session_state["box_no"] = st.session_state.get("box_no", 0) + 1


# =========================
# SHARED TEXT ("Share -> AI Fraud Detector" on Android, iPhone Shortcut)
# =========================
# Android: static/manifest.json declares a Web Share Target, so once the
# site is installed to the home screen it appears in the system Share menu;
# sharing text opens the app at /?title=...&text=...&url=... .
# iPhone: a Shortcut in the Share menu opens the same URL with ?text=... .
# Either way the shared message is put in the text box, the mode is set to
# "message" and the analysis runs immediately - two taps from a suspicious
# message to a verdict, with no copy-paste.
SHARE_PARAMS = ("title", "text", "url")


def shared_text_from_params(params) -> str:
    """Joins the share-target fields into one message. Android apps differ
    in which field they fill (and often repeat the link in both "text" and
    "url"), so empty and repeated parts are dropped."""
    parts = []
    for key in SHARE_PARAMS:
        value = (params.get(key) or "").strip()
        if value and not any(value in p for p in parts):
            parts.append(value)
    # One character over the limit is kept, so that the page can see that the
    # text was longer and say so (text_cut).
    return "\n".join(parts)[:MAX_INPUT_CHARS + 1]


_shared = shared_text_from_params(st.query_params)
# The text is deliberately LEFT in the URL. On iPhone the page opened from a
# Shortcut often reloads once right after the first load (Safari / Streamlit
# Cloud reconnecting); when the parameter had already been cleared, that
# reload came back with an empty box. Keeping it means any reload analyses
# the same message again. Within one session it is consumed only once, so
# the user can still edit the text and re-analyse normally.
if not _shared and ("text_missing" in st.query_params or "text" in st.query_params):
    # Opened by the Shortcut but it sent no text (no "Get Clipboard" fallback).
    st.warning(T["share_empty_hint"])
# The clipboard still held the shortcut's own link (copied while setting the
# shortcut up) instead of a message: explain rather than "analyse" a URL.
if _shared and re.fullmatch(r"https?://\S+[?&#]text=\S*", _shared.strip()):
    st.warning(T["share_copied_link_hint"])
    _shared = ""
if _shared and st.session_state.get("shared_consumed") != _shared:
    st.session_state["shared_consumed"] = _shared
    set_box(_shared)
    st.session_state["mode_select"] = "sms"
    st.session_state["shared_autorun"] = True
    st.session_state["scroll_to_result"] = True


ANDROID_APK_URL = "https://github.com/Ordalinnn/AI-Fraud-Detector/releases/download/android-latest/AI-Fraud-Detector.apk"


def public_app_url() -> str:
    """Base URL for the iPhone Shortcut instructions: APP_PUBLIC_URL if set,
    else the origin the visitor is actually using."""
    configured = os.environ.get("APP_PUBLIC_URL", "").strip()
    if configured:
        return configured.rstrip("/") + "/"
    try:
        from urllib.parse import urlsplit
        u = urlsplit(st.context.url or "")
        if u.scheme and u.netloc:
            return f"{u.scheme}://{u.netloc}/"
    except Exception:
        pass
    return "https://ai-fraud-detector-p6jkftqrssphfcsxxepipo.streamlit.app/"


# The offline checker for phones: static/check/ (scripts/build_web_checker.py),
# served by Streamlit itself (server.enableStaticServing). Streamlit Community
# Cloud only serves app static files under its own "/~/+/" prefix (see the
# PWA comment near PWA_ASSET_VERSION), other hosts at the plain path.
CHECKER_PATH = "app/static/check/index.html"


def _serving_url() -> str:
    """The address this app is actually served from ("" if unknown)."""
    try:
        return st.context.url or ""
    except Exception:
        return ""


def local_now() -> datetime:
    """The visitor's current time, without a zone. The server's own clock
    (UTC on Streamlit Cloud) is hours off for them. The zone comes from the
    browser; if it is missing or unknown here, Kazakhstan's time is used:
    UTC+5 in the whole country since 1 March 2024. Its own zones are not looked
    up, because an older zone table still has UTC+6 for Almaty."""
    zone = timezone(timedelta(hours=5))
    try:
        name = st.context.timezone
        if name not in ("Asia/Almaty", "Asia/Qostanay", "Asia/Qyzylorda", "Asia/Aqtobe",
                        "Asia/Aqtau", "Asia/Atyrau", "Asia/Oral"):
            zone = ZoneInfo(name)
    except Exception:  # the name comes from the client, so it can be anything
        pass
    return datetime.now(zone).replace(tzinfo=None)


def checker_url(lang_key: str | None = None, serving_url: str | None = None) -> str:
    """On Streamlit Cloud the static file is only reachable on the
    *.streamlit.app host itself (with the "/~/+/" prefix), so that host wins
    over a vanity APP_PUBLIC_URL that merely forwards to it."""
    from urllib.parse import urlsplit
    served = urlsplit(_serving_url() if serving_url is None else serving_url)
    if served.netloc.endswith(".streamlit.app"):
        base, prefix = f"{served.scheme or 'https'}://{served.netloc}/", "~/+/"
    else:
        base = public_app_url()
        prefix = "~/+/" if urlsplit(base).netloc.endswith(".streamlit.app") else ""
    url = base + prefix + CHECKER_PATH
    if lang_key:
        url += "?lang=" + lang_key.split()[-1].lower()
    return url

# =========================
# EXPANDED TRAINING DATA
# =========================
data = [
    # FRAUD: bank / card / account
    ["срочно отправьте код из SMS", 1],
    ["ваша карта заблокирована перейдите по ссылке http://secure-login.xyz", 1],
    ["перейдите по ссылке http://kaspi-login.xyz", 1],
    ["назовите пароль чтобы защитить счет", 1],
    ["введите CVV и номер карты", 1],
    ["ваш аккаунт будет удален срочно подтвердите вход", 1],
    ["не говорите никому и отправьте код", 1],
    ["сотрудник банка просит код из SMS", 1],
    ["ваш счет под угрозой продиктуйте пароль", 1],
    ["мы обнаружили подозрительную активность подтвердите личность", 1],
    ["подтвердите вход иначе аккаунт будет удален", 1],
    ["переведите деньги на безопасный счет", 1],
    ["это служба безопасности банка срочно назовите код", 1],
    ["вам одобрен кредит отправьте код подтверждения", 1],
    ["ваша карта временно ограничена подтвердите данные", 1],
    ["банк предупреждает о списании подтвердите операцию", 1],
    ["ваш личный кабинет заблокирован войдите по ссылке", 1],

    # FRAUD: delivery / prize / fake government / relatives
    ["вы выиграли приз оплатите доставку", 1],
    ["вы получили бонус перейдите по ссылке и введите данные", 1],
    ["ваша посылка задержана оплатите пошлину по ссылке", 1],
    ["подтвердите оплату иначе штраф", 1],
    ["ваш номер выиграл в акции отправьте данные карты", 1],
    ["мы из полиции ваш счет используется мошенниками срочно действуйте", 1],
    ["ваш родственник попал в аварию срочно переведите деньги", 1],
    ["на ваше имя оформлен кредит срочно свяжитесь с оператором", 1],
    ["это госуслуги подтвердите учетную запись иначе доступ будет закрыт", 1],
    ["вам начислена компенсация введите номер карты для получения", 1],

    # FRAUD: English examples
    ["urgent your card is blocked verify your account now", 1],
    ["your account will be suspended enter your password", 1],
    ["security department needs your verification code", 1],
    ["you won a prize pay delivery fee by link", 1],
    ["transfer money to a safe account immediately", 1],
    ["your parcel is on hold pay customs fee", 1],
    ["confirm your identity using this secure login link", 1],
    ["click here to verify your bank account details now", 1],
    ["your otp code is required to protect your account", 1],
    ["do not tell anyone call us back with your pin", 1],
    ["last chance to claim your reward enter card details", 1],
    ["your account has been compromised login immediately", 1],

    # FRAUD: Kazakh examples
    ["құттықтаймыз сіз ұтыс ұттыңыз карта деректерін енгізіңіз", 1],
    ["сіздің картаңыз бұғатталды SMS кодты жіберіңіз", 1],
    ["шұғыл түрде сілтемеге өтіп аккаунтты растаңыз", 1],
    ["банк қызметкерімін кодты айтыңыз", 1],
    ["қауіпсіз шотқа ақша аударыңыз", 1],
    ["жеке кабинетіңіз жабылады құпия кодты енгізіңіз", 1],
    ["сіздің шотыңыз бұғатталды ресми нөмірге хабарласыңыз", 1],
    ["жеделдетілген несие алыңыз кодты растаңыз", 1],

    # FRAUD: Investment / job scams
    ["guaranteed 30% weekly returns send money to activate account", 1],
    ["work from home earn 500 a day send registration fee", 1],
    ["your investment is ready withdraw by entering card details", 1],
    ["гарантированный доход 30 процентов переведите деньги для активации", 1],
    ["удаленная работа заработок 500 в день отправьте регистрационный взнос", 1],

    # FRAUD: Tech support scams
    ["внимание ваш компьютер заражен вирусом позвоните в службу поддержки немедленно", 1],
    ["your computer has been infected call microsoft support immediately to fix it", 1],
    ["компьютеріңізде вирус табылды қолдау қызметіне дереу хабарласыңыз", 1],

    # FRAUD: Romance scams
    ["любимая мне нужны деньги на билет чтобы прилететь к тебе переведи на карту", 1],
    ["i love you but i am stuck at customs please send money to release my package", 1],

    # FRAUD: Crypto / investment platform scams
    ["ваш криптокошелек скомпрометирован подтвердите seed фразу немедленно", 1],
    ["confirm your wallet seed phrase now or you will lose access to your crypto", 1],
    ["инвестируйте в криптовалюту и удвойте деньги за 24 часа переведите биткоин", 1],

    # FRAUD: QR code scams
    ["отсканируйте qr код для оплаты парковки штраф удвоится если не оплатить сейчас", 1],
    ["scan this qr code to pay the parking fine immediately or it will double", 1],

    # FRAUD: Charity scams
    ["помогите пострадавшим от наводнения переведите пожертвование на карту срочно", 1],
    ["donate now to help earthquake victims click this link to send money", 1],

    # FRAUD: Subscription / free trial scams
    ["ваша бесплатная подписка заканчивается сегодня введите данные карты чтобы не потерять доступ", 1],
    ["your free trial ends today enter your card details now to keep access", 1],

    # FRAUD: SIM swap / number deactivation scams
    ["ваш номер будет отключен через час подтвердите данные по ссылке", 1],
    ["your sim card will be deactivated confirm your identity now by clicking here", 1],

    # FRAUD: Social media account recovery scams
    ["ваш инстаграм аккаунт будет удален через 24 часа подтвердите личность по ссылке", 1],
    ["your whatsapp account will be suspended verify now or lose all your chats", 1],
    ["ватсап аккаунтыңыз жойылады растау үшін сілтемеге өтіңіз", 1],

    # FRAUD: Fake tax refund scams
    ["вам одобрен налоговый возврат введите реквизиты карты для получения", 1],
    ["you are eligible for a tax refund enter your bank details to claim it", 1],

    # FRAUD: Lottery / inheritance from abroad
    ["вам полагается наследство от дальнего родственника за границей вышлите данные для перевода", 1],
    ["you have inherited money from a relative abroad send your bank details to claim", 1],

    # FRAUD: More bank/card variants
    ["ваша карта приостановлена нажмите здесь чтобы восстановить доступ", 1],
    ["уважаемый клиент ваш счет заморожен до подтверждения личности", 1],
    ["we detected unusual login activity confirm your identity within 24 hours", 1],
    ["your debit card has been flagged please verify to avoid permanent block", 1],
    ["банкіңіз сізден шұғыл құпия кодты растауды сұрайды", 1],
    ["please update your banking information immediately to avoid service interruption", 1],

    # FRAUD: More delivery / government / relative-in-trouble variants
    ["курьер не смог доставить посылку оплатите повторную доставку по ссылке", 1],
    ["налоговая служба уведомляет о задолженности оплатите штраф немедленно", 1],
    ["your package requires additional customs clearance fee click to pay now", 1],
    ["this is the tax office you owe a fine pay immediately to avoid arrest", 1],
    ["сіздің отбасы мүшесі ауруханада жедел ақша керек", 1],
    ["mom i lost my phone this is my new number please send money urgently", 1],

    # FRAUD: More investment / job variants
    ["earn passive income 1000 dollars daily just sign up and deposit now", 1],
    ["exclusive investment opportunity limited slots deposit today to secure your spot", 1],
    ["стабильный доход без вложений просто зарегистрируйтесь и подтвердите карту", 1],
    ["job offer confirmed send your bank details to receive your first paycheck advance", 1],
    ["сізге жоғары жалақылы жұмыс табылды алдын ала төлем жасаңыз", 1],

    # FRAUD: More tech support variants
    ["apple support your icloud account has been locked verify now to prevent data loss", 1],
    ["предупреждение системы обнаружены критические ошибки звоните в техподдержку", 1],
    ["your license key has expired call this number immediately to renew", 1],

    # FRAUD: More romance scam variants
    ["darling the customs officer needs a fee to release the gift i sent you", 1],
    ["я нахожусь за границей и мне нужна твоя помощь с деньгами на билет", 1],
    ["i cannot video call right now but i need money for an emergency surgery", 1],

    # FRAUD: More crypto variants
    ["binance support team requires your private key to resolve account issue", 1],
    ["удвоение биткоина гарантировано отправьте на этот кошелек и получите х2", 1],
    ["your exchange account is suspended verify your recovery phrase to restore access", 1],
    ["эксклюзивный airdrop подключите кошелек и подпишите транзакцию для получения токенов", 1],

    # FRAUD: More QR code variants
    ["сканируйте код чтобы получить компенсацию за задержку рейса", 1],
    ["scan to claim your free gift card before it expires today", 1],

    # FRAUD: More charity variants
    ["сбор средств для больных детей переведите любую сумму прямо сейчас", 1],
    ["urgent disaster relief fund click here to donate before it is too late", 1],

    # FRAUD: More subscription variants
    ["netflix оплата не прошла обновите данные карты чтобы не потерять доступ", 1],
    ["your streaming subscription payment failed update card details within 24 hours", 1],

    # FRAUD: More SIM swap / social media variants
    ["код восстановления telegram отправлен никому не сообщайте его кроме нас", 1],
    ["your facebook account was reported confirm identity or it will be permanently deleted", 1],
    ["сіздің telegram аккаунтыңызға кіру талабы расталмаса жабылады", 1],
    ["someone tried to log into your account verify now by sharing the code we sent", 1],

    # FRAUD: More tax / inheritance variants
    ["irs notice you have unclaimed funds provide account details to receive payment", 1],
    ["адвокат за границей нашел вам наследство пришлите документы и оплатите сбор", 1],
    ["government stimulus payment pending verify your bank account to receive it", 1],

    # FRAUD: Global brand impersonation (PayPal / Amazon / Apple / Google)
    ["your paypal account has been limited click here to restore full access", 1],
    ["amazon order could not be processed update your payment method immediately", 1],
    ["apple id disabled tap to verify before your account is permanently closed", 1],
    ["google security alert someone tried to access your account verify now", 1],

    # FRAUD: Business email compromise — impersonating a boss or vendor to
    # rush an urgent payment (FBI IC3 2025: among the top scam categories by
    # dollar losses)
    ["срочно оплатите счет поставщику иначе сорвется важная сделка перевод сегодня", 1],
    ["this is the ceo i need you to process an urgent wire transfer today confidentially", 1],
    ["please update the vendor bank account details before today's payment run", 1],
    ["бухгалтерия смените реквизиты поставщика и переведите оплату срочно сегодня", 1],

    # FRAUD: AI-generated deepfake investment videos (FBI IC3 2025 added
    # "AI-related" as a new formal crime category; also reported in
    # Kazakhstan as deepfakes of public figures promoting fake investments)
    ["посмотрите видео известного бизнесмена он лично приглашает вложить деньги и утроить их", 1],
    ["watch this exclusive video where a famous investor personally invites you to triple your money", 1],
    ["белгілі бизнесмен бейнеролда ақшаңызды үш еседе өсіруге шақырады сілтеме арқылы тіркеліңіз", 1],

    # FRAUD: Fake courier demanding the SMS code at the door (reported in
    # Kazakhstan as fake couriers claiming to be from Kaspi.kz)
    ["курьер kaspi доставляет посылку назовите код из смс чтобы подтвердить получение", 1],
    ["delivery courier at your door needs the sms code to confirm you received the package", 1],

    # FRAUD: Expiring rewards points (FTC-reported pattern)
    ["ваши бонусные баллы сгорают сегодня войдите по ссылке чтобы успеть их использовать", 1],
    ["your reward points expire tonight click here before you lose them forever", 1],

    # FRAUD: Traffic violation QR code scam (FTC-reported pattern: fake
    # official notice with a QR code demanding immediate payment)
    ["штраф за нарушение пдд отсканируйте qr код и оплатите сегодня во избежание суда", 1],
    ["unpaid traffic ticket scan this qr code now to avoid court action", 1],

    # FRAUD: Fake "verify you're human" instructions (FTC-reported pattern
    # mimicking CAPTCHA checks to trick users into running malicious steps)
    ["подтвердите что вы не робот и следуйте инструкциям чтобы получить доступ к файлу", 1],
    ["verify you are human by following these steps to unlock your download", 1],

    # FRAUD: QR code swapped at a physical location (table, parking meter)
    ["scan the qr code on the table to pay your bill and get a discount today only", 1],

    # FRAUD: Bank bonus-exchange phishing (reported in Kazakhstan
    # impersonating Halyk Bank)
    ["обменяйте бонусы halyk bank на деньги перейдите по ссылке и подтвердите карту", 1],

    # FRAUD: Unpaid toll SMS scam (FCC/FBI IC3: 60,000+ complaints by 2025,
    # impersonating E-ZPass, FasTrak, and similar toll payment systems)
    ["you have an unpaid toll balance pay now to avoid additional fees and license suspension", 1],
    ["missed toll payment detected settle your balance today via the link to avoid a fine", 1],
    ["у вас есть неоплаченный проезд по платной дороге оплатите сейчас чтобы избежать штрафа", 1],

    # FRAUD: AI voice-cloning "family emergency" scam (2026 reporting: a
    # cloned voice of a grandchild/relative begging for urgent money,
    # generated from a few seconds of public audio)
    ["бабушка это я я попал в аварию мне очень больно пожалуйста переведи деньги никому не говори", 1],
    ["grandma it's me i've been in a car accident please send money right away don't tell anyone", 1],
    ["немен телефон арқылы сөйлесе алмаймын дауысым өзгерген шұғыл ақша керек", 1],

    # FRAUD: "Pig butchering" — romance scam that pivots into a fake crypto
    # investment platform
    ["любимый я нашла платформу для инвестиций в криптовалюту давай вместе вложим и разбогатеем", 1],
    ["darling i've been making great profits on this crypto platform let me help you invest too", 1],

    # FRAUD: Bank "callback" scheme (2026 Russian banking fraud reporting:
    # scammer asks the victim to call back a number instead of clicking a link)
    ["это служба безопасности сбербанка перезвоните на этот номер срочно по поводу вашего счета", 1],
    ["sberbank security department call us back immediately regarding suspicious activity on your account", 1],

    # FRAUD: NFC "tap your phone" scam (2026 reporting: caller talks the
    # victim into tapping their phone on a terminal under a fake pretext,
    # linking it to the scammer's payment device)
    ["поднесите телефон к терминалу чтобы отменить платеж следуйте инструкциям оператора", 1],
    ["hold your phone near the terminal and follow the operator's instructions to cancel the charge", 1],

    # FRAUD: Landlord impersonation / rent redirection scam
    ["это арендодатель переведите оплату за квартиру на новые реквизиты счета", 1],
    ["hi it's your landlord please send this month's rent to my new bank account details below", 1],
    ["арендодатель сменил банк переведите оплату по новым реквизитам во вложении", 1],
    ["your landlord changed banks please transfer rent to the new account attached", 1],
    ["риэлтор сообщает что депозит нужно перевести на другой счет срочно", 1],
    ["the realtor says the deposit must be transferred to a different account urgently", 1],
    ["хозяин дома просит оплатить аренду заранее на карту его помощника", 1],
    ["the homeowner is asking you to prepay rent to his assistant's card instead", 1],
    ["арендодатель пишет что банк заблокировал его счет переведите на этот номер", 1],
    ["the landlord says his bank account is frozen please send rent to this number instead", 1],
    ["үй иесі жаңа шотқа ақы төлеуді сұрайды міне деректемелер", 1],
    ["жалдаушы төлемді басқа шотқа аударуды сұрайды шұғыл", 1],

    # FRAUD: Marketplace fake-verification scam (Avito/OLX/Telegram) — the
    # scammer poses as a BUYER, not the usual seller-side scam, and talks
    # the seller into paying a small fee on a fake "stolen item registry"
    # site before a meetup, promising reimbursement, then disappears once
    # the seller pays and sends the PDF "certificate"
    ["покупатель просит проверить ноутбук на воровство через сайт check-tech-base.ru и оплатить справку", 1],
    ["buyer asks you to verify the laptop isn't stolen through a paid verification website before meeting", 1],
    ["покупатель обещает вернуть деньги за проверку при встрече но пропадает после оплаты", 1],
    ["the buyer promises to reimburse the verification fee at pickup then goes silent after you pay", 1],
    ["покупатель на авито просит оплатить официальный реестр техники прежде чем приедет смотреть товар", 1],
    ["the buyer on the marketplace insists you pay for an official equipment registry check before viewing", 1],
    ["сатып алушы ноутбукты тексеру үшін ақылы сайтқа сілтеме жіберіп ақша төлеуді сұрайды", 1],
    ["сатып алушы кездесуден бұрын заттың тазалығын растайтын ақылы қызметке төлеуді талап етеді", 1],

    # =========================
    # SYNTHETIC AUGMENTATION: the batch below systematically varies real bank
    # and service names, and rephrases the categories above, so the model
    # sees each pattern across many concrete institutions rather than one
    # fixed name. These are written examples, not independently sourced
    # incidents — the underlying patterns are the ones researched above.
    # =========================

    # FRAUD: Bank/card, more bank names
    ["ваша карта kaspi заблокирована перейдите по ссылке для разблокировки", 1],
    ["служба безопасности kaspi обнаружила подозрительную операцию сообщите код из смс", 1],
    ["kaspi ваш счет временно ограничен подтвердите личность по ссылке", 1],
    ["внимание клиент kaspi лимит по карте превышен отправьте код для снятия ограничения", 1],
    ["kaspi онлайн банкинг требует обновления пароля перейдите по ссылке иначе доступ закроется", 1],
    ["уважаемый клиент kaspi на вашей карте обнаружена подозрительная активность звоните немедленно", 1],
    ["ваша карта halyk bank заблокирована перейдите по ссылке для разблокировки", 1],
    ["служба безопасности halyk bank обнаружила подозрительную операцию сообщите код из смс", 1],
    ["halyk bank ваш счет временно ограничен подтвердите личность по ссылке", 1],
    ["внимание клиент halyk bank лимит по карте превышен отправьте код для снятия ограничения", 1],
    ["halyk bank онлайн банкинг требует обновления пароля перейдите по ссылке иначе доступ закроется", 1],
    ["уважаемый клиент halyk bank на вашей карте обнаружена подозрительная активность звоните немедленно", 1],
    ["ваша карта jusan bank заблокирована перейдите по ссылке для разблокировки", 1],
    ["служба безопасности jusan bank обнаружила подозрительную операцию сообщите код из смс", 1],
    ["jusan bank ваш счет временно ограничен подтвердите личность по ссылке", 1],
    ["внимание клиент jusan bank лимит по карте превышен отправьте код для снятия ограничения", 1],
    ["jusan bank онлайн банкинг требует обновления пароля перейдите по ссылке иначе доступ закроется", 1],
    ["уважаемый клиент jusan bank на вашей карте обнаружена подозрительная активность звоните немедленно", 1],
    ["ваша карта sberbank заблокирована перейдите по ссылке для разблокировки", 1],
    ["служба безопасности sberbank обнаружила подозрительную операцию сообщите код из смс", 1],
    ["sberbank ваш счет временно ограничен подтвердите личность по ссылке", 1],
    ["внимание клиент sberbank лимит по карте превышен отправьте код для снятия ограничения", 1],
    ["sberbank онлайн банкинг требует обновления пароля перейдите по ссылке иначе доступ закроется", 1],
    ["уважаемый клиент sberbank на вашей карте обнаружена подозрительная активность звоните немедленно", 1],
    ["ваша карта втб заблокирована перейдите по ссылке для разблокировки", 1],
    ["служба безопасности втб обнаружила подозрительную операцию сообщите код из смс", 1],
    ["втб ваш счет временно ограничен подтвердите личность по ссылке", 1],
    ["внимание клиент втб лимит по карте превышен отправьте код для снятия ограничения", 1],
    ["втб онлайн банкинг требует обновления пароля перейдите по ссылке иначе доступ закроется", 1],
    ["уважаемый клиент втб на вашей карте обнаружена подозрительная активность звоните немедленно", 1],
    ["ваша карта tinkoff заблокирована перейдите по ссылке для разблокировки", 1],
    ["служба безопасности tinkoff обнаружила подозрительную операцию сообщите код из смс", 1],
    ["tinkoff ваш счет временно ограничен подтвердите личность по ссылке", 1],
    ["внимание клиент tinkoff лимит по карте превышен отправьте код для снятия ограничения", 1],
    ["tinkoff онлайн банкинг требует обновления пароля перейдите по ссылке иначе доступ закроется", 1],
    ["уважаемый клиент tinkoff на вашей карте обнаружена подозрительная активность звоните немедленно", 1],

    # FRAUD: Delivery/government/relative, more services
    ["ваша посылка от казпочты задержана на таможне оплатите пошлину по ссылке", 1],
    ["казпочта не может доставить ваш заказ подтвердите адрес и оплатите повторную доставку", 1],
    ["ваша посылка от сдэк задержана на таможне оплатите пошлину по ссылке", 1],
    ["сдэк не может доставить ваш заказ подтвердите адрес и оплатите повторную доставку", 1],
    ["ваша посылка от kaspi post задержана на таможне оплатите пошлину по ссылке", 1],
    ["kaspi post не может доставить ваш заказ подтвердите адрес и оплатите повторную доставку", 1],
    ["ваша посылка от boxberry задержана на таможне оплатите пошлину по ссылке", 1],
    ["boxberry не может доставить ваш заказ подтвердите адрес и оплатите повторную доставку", 1],
    ["your parcel from dhl is held at customs pay the clearance fee to release it", 1],
    ["dhl delivery failed confirm your address and pay a redelivery fee online", 1],
    ["your parcel from fedex is held at customs pay the clearance fee to release it", 1],
    ["fedex delivery failed confirm your address and pay a redelivery fee online", 1],
    ["your parcel from ups is held at customs pay the clearance fee to release it", 1],
    ["ups delivery failed confirm your address and pay a redelivery fee online", 1],
    ["your parcel from usps is held at customs pay the clearance fee to release it", 1],
    ["usps delivery failed confirm your address and pay a redelivery fee online", 1],
    ["это акимат вам назначен штраф за нарушение оплатите немедленно по ссылке", 1],
    ["государственная служба сообщает о неоплаченном сборе оплатите сегодня во избежание пени", 1],
    ["this is the department of motor vehicles you have an unpaid fine pay today online", 1],
    ["government notice you owe an outstanding fee settle it now to avoid penalties", 1],
    ["ваш брат попал в полицию нужны деньги на залог срочно переведи и никому не говори", 1],
    ["your cousin was arrested and needs bail money urgently please transfer now and stay quiet", 1],
    ["сын мама я разбил чужую машину нужны деньги чтобы уладить дело срочно", 1],
    ["son here i crashed someone's car and need money to settle it quickly don't tell dad", 1],

    # FRAUD: Investment/job, more variants
    ["гарантированная доходность 40 процентов в месяц вложите сейчас и получите бонус", 1],
    ["guaranteed 40 percent monthly returns invest now and get a bonus", 1],
    ["эксклюзивный инвестиционный клуб примем только сегодня внесите депозит для входа", 1],
    ["exclusive investment club accepting new members today only deposit now to join", 1],
    ["удаленная работа модератором зарплата 300000 тенге отправьте паспортные данные", 1],
    ["remote moderator job pays 3000 dollars a month send your id documents to apply", 1],
    ["вакансия менеджера без опыта высокая зарплата оплатите оформление документов", 1],
    ["no experience manager position high salary pay a processing fee to get hired", 1],
    ["инвестируйте в акции с гарантией без риска переведите средства на партнерский счет", 1],
    ["invest in guaranteed risk free stocks transfer funds to our partner account today", 1],
    ["форекс трейдинг обучение бесплатно только сегодня внесите депозит для старта", 1],
    ["free forex trading course today only deposit funds to start trading now", 1],
    ["работа из дома печать конвертов оплата после первого взноса за материалы", 1],
    ["work from home stuffing envelopes payment after your first materials deposit", 1],
    ["быстрый заработок в интернете переведите активационный взнос чтобы начать", 1],
    ["quick online income transfer an activation fee to get started today", 1],
    ["хайп проект удваивает вклады каждую неделю успейте вложить сейчас", 1],
    ["this hyip project doubles deposits every week invest now before it closes", 1],
    ["приглашаем в mlm бизнес купите стартовый пакет чтобы начать зарабатывать", 1],
    ["join our mlm business buy the starter kit to begin earning today", 1],
    ["тіркеліңіз біздің инвестициялық платформамызға ақша салыңыз және пайда табыңыз", 1],
    ["жұмысқа алу растамасы үшін құжаттарыңызды және ақы төлеңіз", 1],
    ["удаленная вакансия без собеседования зарплата ежедневно отправьте данные карты", 1],
    ["no interview remote job daily payouts send your card details to get paid", 1],

    # FRAUD: Tech support, more brands
    ["microsoft support your windows license has expired call now to avoid data loss", 1],
    ["предупреждение windows обнаружен опасный вирус звоните в поддержку немедленно", 1],
    ["norton antivirus subscription failed renew now or your device stays unprotected", 1],
    ["mcafee alert critical threats detected call this number to remove them now", 1],
    ["apple support your device storage is full and corrupted call now to fix it", 1],
    ["google chrome security warning your browser is infected call support immediately", 1],
    ["техподдержка windows обнаружила ошибку системы звоните по указанному номеру", 1],
    ["антивирус нортон истек срок действия продлите сейчас по ссылке", 1],
    ["внимание вирус заблокировал ваш компьютер звоните в службу поддержки microsoft", 1],
    ["your computer has been hacked call apple support immediately to secure your data", 1],
    ["предупреждение системы безопасности google обнаружена угроза звоните сейчас", 1],
    ["critical alert your system has multiple infections call tech support now to fix", 1],
    ["лицензия windows истекла продлите немедленно чтобы избежать блокировки", 1],
    ["your antivirus expired today renew now by calling this number to stay protected", 1],
    ["внимание ваш ip адрес скомпрометирован звоните в службу безопасности сейчас", 1],
    ["warning your ip address has been compromised call security support right away", 1],
    ["техническая поддержка apple обнаружила проблему с вашим icloud звоните немедленно", 1],
    ["microsoft detected unusual activity on your account call support now to secure it", 1],

    # FRAUD: Romance, more variants
    ["любимый мне нужна виза чтобы приехать к тебе пришли деньги на оформление документов", 1],
    ["sweetheart i need money for a visa to finally come see you please help me", 1],
    ["дорогая у меня заблокирована карта на границе переведи денег чтобы я смог вылететь", 1],
    ["my love my card is frozen at the airport please send money so i can fly to you", 1],
    ["я на буровой платформе интернет плохой но я тебя люблю пришли денег на связь", 1],
    ["i am stationed overseas and need money for a phone card to keep talking to you", 1],
    ["любимая врач сказал что мне нужна срочная операция помоги с деньгами", 1],
    ["darling the doctor says i need urgent surgery please help me with the cost", 1],
    ["сердце мое посылка с подарками застряла на таможне пришли денег на растаможку", 1],
    ["my heart the gift package i sent is stuck in customs please send the clearance fee", 1],
    ["махаббатым саған жақын арада келемін алдымен билетке ақша керек", 1],
    ["жаным қолым сынды операция үшін ақша жіберші өтінемін", 1],

    # FRAUD: Crypto, more variants
    ["срочно переведите биткоин иначе ваш кошелек будет заблокирован навсегда", 1],
    ["urgent transfer your bitcoin now or your wallet will be permanently locked", 1],
    ["binance поддержка просит подтвердить seed фразу для восстановления доступа", 1],
    ["coinbase support needs your recovery phrase to verify your account now", 1],
    ["инвестируйте в новый токен сейчас цена вырастет в 10 раз завтра", 1],
    ["invest in this new token now the price will 10x by tomorrow guaranteed", 1],
    ["эксклюзивный airdrop подключите кошелек metamask чтобы получить бесплатные токены", 1],
    ["exclusive airdrop connect your metamask wallet to claim free tokens now", 1],
    ["ваш криптосчет binance заморожен подтвердите личность перейдя по ссылке", 1],
    ["your binance account has been frozen verify your identity by clicking this link", 1],
    ["удвойте свой биткоин за 24 часа отправьте на этот адрес и получите х2", 1],
    ["double your bitcoin in 24 hours send to this address and receive double back", 1],
    ["новая криптобиржа дает бонус 500 долларов за регистрацию и депозит", 1],
    ["new crypto exchange gives a 500 dollar bonus for signing up and depositing", 1],
    ["технический сбой на бирже переведите средства на резервный кошелек срочно", 1],
    ["exchange technical error transfer your funds to this backup wallet immediately", 1],
    ["крипто-гуру делится секретным сигналом присоединяйтесь к платному каналу сейчас", 1],
    ["crypto guru sharing a secret signal join the paid channel now before it closes", 1],
    ["ваш nft будет удален подтвердите кошелек по ссылке в течение часа", 1],
    ["your nft will be deleted verify your wallet through this link within the hour", 1],
    ["криптобот гарантированно приносит прибыль каждый день внесите депозит сейчас", 1],
    ["this crypto trading bot guarantees daily profit deposit now to activate it", 1],
    ["тіркеліңіз крипто платформасына бонус алу үшін әмиянды қосыңыз", 1],
    ["әмияныңызды растаңыз әйтпесе токендеріңіз жоғалады", 1],

    # FRAUD: QR code, more variants
    ["отсканируйте qr код чтобы получить кэшбэк за последнюю покупку", 1],
    ["scan this qr code to claim your cashback from your last purchase", 1],
    ["qr код на чеке дает скидку 50 процентов отсканируйте прямо сейчас", 1],
    ["scan the qr code on your receipt for a 50 percent discount today only", 1],
    ["отсканируйте код для участия в розыгрыше автомобиля сегодня последний день", 1],
    ["scan this code to enter today's car giveaway last day to participate", 1],
    ["qr код для бесплатного wifi введите данные карты для подтверждения возраста", 1],
    ["scan this qr code for free wifi enter your card details to verify your age", 1],
    ["отсканируйте qr на объявлении чтобы получить полную информацию о квартире", 1],
    ["scan the qr code on this flyer to view the full apartment listing and pay a deposit", 1],
    ["qr код оплаты штрафа гибдд отсканируйте и оплатите со скидкой сегодня", 1],
    ["scan this qr code to pay your traffic fine with a discount available today only", 1],

    # FRAUD: Charity, more variants
    ["сбор денег для пострадавших от пожара переведите любую сумму на этот номер", 1],
    ["collecting funds for wildfire victims send any amount to this number now", 1],
    ["помогите больному ребенку срочно нужна операция переведите деньги сейчас", 1],
    ["help this sick child urgent surgery needed please transfer money right now", 1],
    ["фонд помощи животным собирает пожертвования переходите по ссылке и переводите", 1],
    ["animal rescue fund collecting donations click the link and contribute now", 1],
    ["сбор на восстановление после наводнения каждый рубль важен переведите сейчас", 1],
    ["flood relief fundraiser every dollar helps please donate through this link now", 1],
    ["благотворительная акция для ветеранов войны переведите средства сегодня", 1],
    ["charity drive for war veterans please donate today through this link", 1],
    ["мешіт қайырымдылық жинауда қазір көмек беріңіз сілтеме арқылы", 1],
    ["балаларға көмек керек шұғыл ақша аударыңыз осы нөмірге", 1],

    # FRAUD: Subscription/trial, more services
    ["netflix payment declined update your card details now to avoid losing access", 1],
    ["netflix оплата не прошла обновите карту сейчас чтобы не потерять доступ", 1],
    ["spotify premium subscription failed update your payment method today", 1],
    ["spotify премиум подписка не оплачена обновите способ оплаты сегодня", 1],
    ["youtube premium trial ending update payment info now to continue without ads", 1],
    ["youtube premium пробный период заканчивается обновите оплату сейчас", 1],
    ["icloud storage full upgrade now by entering your payment details to avoid data loss", 1],
    ["icloud хранилище заполнено обновите тариф введя данные карты", 1],
    ["google one payment failed renew your subscription now to keep your files safe", 1],
    ["google one оплата не прошла продлите подписку введя данные карты", 1],
    ["amazon prime membership expiring renew now with your card to keep free shipping", 1],
    ["amazon prime подписка истекает продлите сейчас картой чтобы сохранить доставку", 1],
    ["kaspi pay подписка не оплачена обновите карту чтобы не потерять сервис", 1],
    ["your streaming trial is ending enter payment details now to avoid interruption", 1],
    ["disney plus payment issue update your card now to keep watching", 1],
    ["disney plus проблема с оплатой обновите карту сейчас чтобы продолжить просмотр", 1],
    ["жазылымыңыз аяқталады картаны жаңартыңыз әйтпесе қызмет тоқтайды", 1],
    ["тегін сынақ мерзімі бітеді картаны растап жазылымды жалғастырыңыз", 1],

    # FRAUD: SIM swap / social media, more platforms
    ["ваш whatsapp аккаунт будет заблокирован подтвердите код который мы отправили", 1],
    ["your whatsapp account will be banned confirm the code we just sent you", 1],
    ["telegram обнаружил вход с нового устройства подтвердите код немедленно", 1],
    ["telegram detected a login from a new device confirm the code immediately", 1],
    ["ваш instagram аккаунт нарушил правила подтвердите личность по ссылке или он будет удален", 1],
    ["your instagram account violated our policy verify your identity or it will be deleted", 1],
    ["facebook security alert someone logged in from another country verify now", 1],
    ["facebook безопасность кто то вошел в аккаунт из другой страны подтвердите сейчас", 1],
    ["tiktok обнаружил подозрительную активность подтвердите аккаунт чтобы не потерять его", 1],
    ["tiktok detected suspicious activity verify your account now or lose access", 1],
    ["gmail аккаунт будет удален через 24 часа подтвердите личность по ссылке", 1],
    ["your gmail account will be deleted in 24 hours verify your identity via this link", 1],
    ["ваш номер будет отключен оператором подтвердите данные чтобы сохранить сим карту", 1],
    ["your number will be disconnected by the carrier confirm your details to keep your sim", 1],
    ["сим карта будет заблокирована из за неактивности подтвердите личность сейчас", 1],
    ["your sim card will be blocked due to inactivity verify your identity now", 1],
    ["код восстановления вашего аккаунта отправлен никому его не сообщайте кроме нас", 1],
    ["your account recovery code was sent do not share it with anyone except us", 1],
    ["ваш linkedin аккаунт будет закрыт подтвердите профиль по ссылке немедленно", 1],
    ["your linkedin account will be closed verify your profile through this link now", 1],
    ["twitter x аккаунт нарушил правила сообщества подтвердите личность или потеряете доступ", 1],
    ["your x account violated community guidelines verify your identity or lose access", 1],
    ["whatsapp құпия кодыңызды ешкімге айтпаңыз тек осы жерге растаңыз", 1],
    ["telegram аккаунтыңыз жаңа құрылғыдан кірді кодты растаңыз", 1],

    # FRAUD: Tax/inheritance, more variants
    ["налоговая служба одобрила возврат введите реквизиты карты чтобы получить деньги", 1],
    ["the tax authority approved your refund enter your card details to receive it", 1],
    ["вам полагается компенсация от государства подтвердите счет для перевода", 1],
    ["you are owed a government compensation payment confirm your account to receive it", 1],
    ["нотариус сообщает о наследстве от родственника за границей вышлите документы и оплатите сбор", 1],
    ["a notary reports an inheritance from a relative abroad send documents and pay a small fee", 1],
    ["нераспределенные средства ожидают вас введите банковские реквизиты для получения", 1],
    ["unclaimed funds are waiting for you enter your bank details to claim them today", 1],
    ["налоговый инспектор требует немедленной оплаты штрафа по ссылке", 1],
    ["a tax inspector demands immediate payment of a fine through this link", 1],
    ["салық қайтарымын алу үшін карта деректерін енгізіңіз қазір", 1],
    ["мұрагерлік құжаттарын растау үшін ақы төлеңіз", 1],

    # FRAUD: Global brand impersonation, more brands
    ["microsoft account suspended verify now to restore access to your files", 1],
    ["netflix account on hold update your payment info to keep streaming", 1],
    ["ebay account limited confirm your identity to continue buying and selling", 1],
    ["your dhl shipment requires payment confirmation click here now", 1],
    ["fedex tracking issue update your delivery address to receive your package", 1],
    ["linkedin account flagged verify your profile or lose access permanently", 1],
    ["microsoft аккаунт приостановлен подтвердите сейчас чтобы восстановить доступ", 1],
    ["netflix аккаунт заморожен обновите платежные данные чтобы продолжить просмотр", 1],
    ["ebay аккаунт ограничен подтвердите личность чтобы продолжить покупки", 1],
    ["ваша посылка dhl требует подтверждения оплаты нажмите здесь сейчас", 1],
    ["проблема с отслеживанием fedex обновите адрес доставки для получения посылки", 1],
    ["linkedin аккаунт помечен подтвердите профиль иначе потеряете доступ навсегда", 1],
    ["your microsoft 365 subscription payment failed update now to avoid losing access", 1],
    ["steam account suspended verify your identity to restore access to your games", 1],
    ["steam аккаунт заблокирован подтвердите личность чтобы восстановить доступ к играм", 1],
    ["your ebay payment could not be processed update your card details now", 1],
    ["amazon security alert unusual sign in attempt verify your account immediately", 1],
    ["amazon аккаунт безопасность необычная попытка входа подтвердите аккаунт немедленно", 1],

    # FRAUD: Business email compromise, more variants
    ["это финансовый директор переведите оплату новому поставщику сегодня конфиденциально", 1],
    ["this is the cfo please process payment to the new vendor today confidentially", 1],
    ["срочно нужна ваша подпись на счете переведите оплату до конца дня", 1],
    ["urgent i need your approval on this invoice please process payment by end of day", 1],
    ["бухгалтерия обновите реквизиты для перевода зарплаты в этом месяце", 1],
    ["accounting please update the payroll account details for this month's transfer", 1],
    ["поставщик сменил банк переведите оплату по новым реквизитам во вложении", 1],
    ["our vendor changed banks please send payment to the new account details attached", 1],
    ["директор просит срочно оплатить счет через личный кабинет без обычной проверки", 1],
    ["the director is asking for an urgent payment to be processed without the usual review", 1],
    ["менеджер сіз шотты дереу төлеуіңіз керек компания атынан", 1],
    ["бухгалтер жаңа деректемелерге ақша аударыңыз шұғыл", 1],

    # FRAUD: AI-generated deepfake investment videos, more variants
    ["белгілі әнші сізді жаңа инвестициялық платформаға шақырады бейнені қараңыз", 1],
    ["известный актер лично приглашает вас в свой инвестиционный проект посмотрите видео", 1],
    ["a famous celebrity personally invites you to join this investment app watch the video", 1],
    ["финансовый блогер показывает как утроить деньги за неделю смотрите эксклюзивное видео", 1],
    ["watch this exclusive interview where a tech billionaire reveals his investment secret", 1],
    ["новости показывают известного предпринимателя рекламирующего эту платформу вложите сейчас", 1],
    ["breaking news a well known entrepreneur is backing this platform invest before it closes", 1],
    ["видеообращение известного банкира приглашает инвестировать через новое приложение", 1],
    ["watch this video message from a famous banker inviting you to invest through this app", 1],
    ["искусственный интеллект гарантирует доход 20 процентов в день присоединяйтесь сейчас", 1],
    ["this ai trading bot guarantees 20 percent daily returns join now before spots run out", 1],
    ["тегін вебинар белгілі кәсіпкерден инвестиция туралы қазір тіркеліңіз", 1],

    # FRAUD: Fake courier demanding the code, more variants
    ["курьер fedex у вашей двери назовите код из смс чтобы подтвердить личность", 1],
    ["fedex courier at your door needs the sms code to confirm your identity", 1],
    ["курьер сдэк доставляет посылку продиктуйте код подтверждения оператору", 1],
    ["cdek courier delivering your package please read the confirmation code to the operator", 1],
    ["курьер kaspi просит код из смс для завершения доставки заказа", 1],
    ["kaspi courier is asking for the sms code to complete your order delivery", 1],
    ["водитель яндекс доставки просит код подтверждения перед передачей заказа", 1],
    ["the delivery driver is asking for your confirmation code before handing over the order", 1],
    ["курьер боксберри у подъезда назовите код чтобы получить посылку", 1],
    ["boxberry courier is outside your building read the code to receive your package", 1],
    ["жеткізуші кодты сұрайды растау үшін қазір айтыңыз", 1],
    ["курьер сізден смс кодты сұрайды тапсырысты алу үшін", 1],

    # FRAUD: Expiring rewards points, more variants
    ["ваши бонусы magnum сгорают завтра войдите по ссылке чтобы успеть их потратить", 1],
    ["your magnum loyalty points expire tomorrow log in now through this link to use them", 1],
    ["бонусные мили аэрофлот истекают сегодня подтвердите аккаунт чтобы сохранить их", 1],
    ["your airline miles expire today verify your account now to keep them", 1],
    ["баллы небольшая карта сгорают через час перейдите по ссылке немедленно", 1],
    ["your loyalty card points expire in one hour click this link immediately to save them", 1],
    ["кэшбэк баллы будут аннулированы сегодня войдите в приложение по ссылке", 1],
    ["your cashback points will be cancelled today log in through this link now", 1],
    ["подарочная карта истекает завтра активируйте ее прямо сейчас по ссылке", 1],
    ["your gift card balance expires tomorrow activate it right now through this link", 1],
    ["бонустарыңыз ертең жойылады сілтеме арқылы кіріп пайдаланыңыз", 1],
    ["ұпайларыңыз сағат ішінде жойылады қазір растаңыз", 1],

    # FRAUD: Traffic violation QR code, more variants
    ["штраф за превышение скорости отсканируйте qr код и оплатите сегодня со скидкой", 1],
    ["speeding fine scan this qr code and pay today with a discount before it doubles", 1],
    ["нарушение парковки зафиксировано камерой оплатите штраф по qr коду немедленно", 1],
    ["parking violation recorded by camera pay the fine via this qr code right away", 1],
    ["штраф за проезд на красный свет отсканируйте код и оплатите в течение часа", 1],
    ["red light violation fine scan the code and pay within one hour to avoid court", 1],
    ["нарушение пдд зафиксировано фотофиксацией оплатите штраф по коду сегодня", 1],
    ["traffic camera recorded a violation pay the fine using this code today only", 1],
    ["штраф гибдд можно оплатить со скидкой 50 процентов через qr код сейчас", 1],
    ["pay your traffic fine with a 50 percent discount by scanning this qr code now", 1],
    ["жол ережесін бұзу тіркелді qr кодты сканерлеп бүгін төлеңіз", 1],
    ["айыппұлды жеңілдікпен төлеу үшін qr кодты қазір сканерлеңіз", 1],

    # FRAUD: Fake "verify you're human" scam, more variants
    ["чтобы продолжить подтвердите что вы не робот следуя этим инструкциям", 1],
    ["to continue please verify you are not a robot by following these steps", 1],
    ["система безопасности требует пройти проверку человек ли вы выполните действия ниже", 1],
    ["our security system requires a human verification check complete the steps below", 1],
    ["нажмите здесь и следуйте инструкциям чтобы подтвердить что вы не бот", 1],
    ["click here and follow the instructions to prove you are not a bot", 1],
    ["для доступа к файлу подтвердите что вы человек выполнив следующие шаги", 1],
    ["to access this file verify you are human by completing the following steps", 1],
    ["проверка безопасности cloudflare выполните действия чтобы продолжить загрузку", 1],
    ["cloudflare security check complete these actions to continue your download", 1],
    ["робот еместігіңізді растаңыз әйтпесе файлға қол жеткізе алмайсыз", 1],
    ["адам екеніңізді тексеру үшін төмендегі қадамдарды орындаңыз", 1],

    # FRAUD: QR code swapped at a physical location, more variants
    ["отсканируйте qr код у входа в парковку чтобы оплатить и получить скидку", 1],
    ["scan the qr code at the parking entrance to pay and get a discount today", 1],
    ["qr код на автомате для оплаты проезда в автобусе отсканируйте сейчас", 1],
    ["scan this qr code on the bus payment terminal to pay your fare now", 1],
    ["новый qr код для оплаты в этом кафе старый больше не работает", 1],
    ["this cafe has a new qr code for payment the old one no longer works", 1],
    ["отсканируйте qr на билборде чтобы получить купон на скидку сегодня", 1],
    ["scan the qr code on this billboard to get a discount coupon today only", 1],
    ["qr код в лифте для оплаты консьерж услуг отсканируйте и введите данные карты", 1],
    ["scan the qr code in the elevator to pay for concierge services enter your card", 1],
    ["тұрақ ақысын төлеу үшін кіреберістегі qr кодты сканерлеңіз", 1],
    ["асхана үстеліндегі жаңа qr код арқылы төлеңіз ескісі жұмыс істемейді", 1],

    # FRAUD: Bank bonus-exchange phishing, more banks
    ["обменяйте бонусы sberbank на деньги перейдите по ссылке и подтвердите карту", 1],
    ["exchange your sberbank bonus points for cash click here and confirm your card", 1],
    ["обменяйте баллы tinkoff на рубли перейдите по ссылке сейчас", 1],
    ["exchange your tinkoff points for cash click this link now to claim them", 1],
    ["переведите бонусы kaspi в тенге подтвердив карту по ссылке", 1],
    ["convert your kaspi bonus points to cash by confirming your card through this link", 1],
    ["обменяйте мили halyk bank на деньги подтвердите данные карты сейчас", 1],
    ["exchange your halyk bank miles for cash confirm your card details now", 1],
    ["втб бонусная программа истекает обменяйте баллы на деньги сегодня по ссылке", 1],
    ["vtb rewards program ending exchange your points for cash today via this link", 1],
    ["банк бонустарын ақшаға айырбастаңыз картаны растап сілтемеге өтіңіз", 1],
    ["бонустарыңызды бүгін айырбастаңыз әйтпесе олар жойылады", 1],

    # FRAUD: Unpaid toll SMS scam, more variants
    ["you have an outstanding toll fee of 6.99 pay now to avoid a late penalty", 1],
    ["final notice unpaid toll balance pay immediately to avoid dmv reporting", 1],
    ["your ezpass account shows an unpaid toll pay today to avoid additional fees", 1],
    ["fastrak toll violation notice pay now before your license is suspended", 1],
    ["ipass unpaid toll detected settle your balance today through this link", 1],
    ["toll authority final reminder pay your outstanding balance now to avoid court", 1],
    ["у вас есть неоплаченный проезд по платной дороге m1 оплатите сегодня", 1],
    ["проезд по трассе не оплачен штраф увеличится если не оплатить сейчас", 1],
    ["финальное уведомление о неоплаченном проезде оплатите немедленно по ссылке", 1],
    ["камера зафиксировала проезд без оплаты пошлины оплатите штраф сейчас", 1],
    ["your toll invoice is overdue pay today to avoid collections and a credit report mark", 1],
    ["unpaid highway toll notice settle now before the fine doubles tomorrow", 1],
    ["жол ақысы төленбеген бүгін төлеңіз әйтпесе айыппұл көбейеді", 1],
    ["ақылы жолмен өту ақысы төленбеді сілтеме арқылы қазір төлеңіз", 1],
    ["toll payment overdue click here to settle your balance and avoid legal action", 1],
    ["your recent toll trip was not paid pay now to prevent account suspension", 1],
    ["state toll authority notice unpaid balance detected pay immediately online", 1],
    ["camera detected an unpaid toll crossing pay the fine today via this link", 1],

    # FRAUD: AI voice-cloning family emergency scam, more variants
    ["мама это я меня задержала полиция нужны деньги на залог не говори папе", 1],
    ["dad it's me i got arrested and need bail money please don't tell mom", 1],
    ["папа я попал в аварию и мне нужно оплатить ремонт машины сейчас", 1],
    ["mom i was in a car crash and need money for repairs right now please hurry", 1],
    ["бабуля я в больнице мне нужна операция переведи деньги быстрее пожалуйста", 1],
    ["grandpa i'm in the hospital and need surgery money please send it quickly", 1],
    ["это твой внук у меня украли телефон и кошелек пришли денег на такси домой", 1],
    ["it's your grandson someone stole my phone and wallet please send taxi money home", 1],
    ["мама не удивляйся моему голосу я простыл мне очень нужны деньги сейчас", 1],
    ["mom don't worry about my voice i have a cold i really need money right now", 1],
    ["папа полиция задержала меня по ошибке нужен залог срочно не говори маме", 1],
    ["dad police arrested me by mistake i need bail immediately don't tell mom", 1],
    ["әжем мен апатқа ұшырадым ақша керек ешкімге айтпа", 1],
    ["атам мен ауруханадамын операцияға ақша керек тез арада", 1],
    ["sister it's me my card got frozen abroad please wire money to this account now", 1],
    ["сестра у меня заблокировали карту за границей переведи деньги на этот счет", 1],
    ["brother i'm stuck at the border and need cash immediately to cross please help", 1],
    ["братан я застрял на границе срочно нужны деньги чтобы проехать помоги", 1],

    # FRAUD: Pig butchering, more variants
    ["милый я заработала 5000 долларов за неделю на этой платформе присоединяйся ко мне", 1],
    ["babe i made 5000 dollars this week on this platform join me and invest too", 1],
    ["любимая моя инвестиционная группа удвоила деньги за месяц вступай скорее", 1],
    ["sweetheart my investment group doubled our money this month join quickly", 1],
    ["дорогой наставник учит меня трейдингу криптовалюты давай учиться вместе", 1],
    ["honey my mentor is teaching me crypto trading let's learn together and invest", 1],
    ["я нашла надежную платформу для роста капитала переведи туда немного денег", 1],
    ["i found a reliable platform to grow our savings send a little money there", 1],
    ["жанашырым мен криптоға ақша салдым пайда көп келші бірге инвестициялайық", 1],
    ["сен де қосыл бұл платформаға бірге байимыз", 1],
    ["милая эта площадка платит каждый день без риска давай попробуем вместе", 1],
    ["this platform pays out daily with zero risk darling let's try it together", 1],

    # FRAUD: Bank "call us back" scheme, more banks
    ["это служба безопасности halyk bank перезвоните срочно по поводу вашего счета", 1],
    ["halyk bank security department call us back immediately about your account", 1],
    ["это служба безопасности kaspi перезвоните на этот номер по поводу операции", 1],
    ["kaspi security team please call us back regarding a recent transaction", 1],
    ["это служба безопасности tinkoff перезвоните срочно операция требует подтверждения", 1],
    ["tinkoff security department call back now this transaction needs confirmation", 1],
    ["это служба безопасности втб перезвоните немедленно на этот номер", 1],
    ["vtb security team call this number back immediately regarding your card", 1],
    ["банк альфа банк служба безопасности просит перезвонить по счету срочно", 1],
    ["alfa bank security is asking you to call back regarding your account urgently", 1],
    ["жусан банк қауіпсіздік қызметі осы нөмірге дереу қоңырау шалыңыз", 1],
    ["forte bank сізден шотыңыз бойынша қайта қоңырау шалуды сұрайды", 1],
    ["это банк отбасы служба безопасности перезвоните срочно по счету", 1],
    ["otbasy bank security asks you to call back immediately about your account", 1],
    ["почта банк служба безопасности сообщает подозрительную операцию перезвоните", 1],
    ["post bank security detected a suspicious transaction please call us back now", 1],
    ["совкомбанк служба безопасности просит подтвердить операцию по телефону", 1],
    ["sovcombank security is asking you to confirm a transaction over the phone now", 1],

    # FRAUD: NFC "tap your phone" scam, more variants
    ["приложите телефон к терминалу пока я отменяю платеж следуйте моим инструкциям", 1],
    ["hold your phone to the terminal while i cancel the payment follow my instructions", 1],
    ["для отмены операции поднесите телефон к считывающему устройству сейчас", 1],
    ["to cancel the transaction hold your phone near the reader device right now", 1],
    ["оператор банка просит поднести телефон к терминалу для защиты счета", 1],
    ["the bank operator is asking you to tap your phone on the terminal to protect your account", 1],
    ["чтобы вернуть деньги приложите телефон к pos терминалу как я скажу", 1],
    ["to get your refund hold your phone against the pos terminal as i instruct", 1],
    ["служба безопасности просит выполнить бесконтактную оплату для проверки карты", 1],
    ["security is asking you to perform a contactless tap to verify your card works", 1],
    ["картаны қорғау үшін телефонды терминалға апарыңыз нұсқауды орындаңыз", 1],
    ["операцияны болдырмау үшін телефонды pos терминалға тигізіңіз", 1],

    # =========================
    # MORE REAL-WORLD-GROUNDED CATEGORIES: additional reported scam patterns
    # (FTC, FBI IC3, CFPB, SSA-OIG, US Marshals, FCC, Action Fraud UK,
    # Airbnb/Booking trust & safety, BBB Scam Tracker) not yet covered above
    # =========================

    # FRAUD: Grandparent bail-money scam — classic elder fraud reported by
    # the FTC where a caller pretends to be a grandchild arrested and in
    # need of bail money, pressuring secrecy from other family members
    ["бабушка это я меня арестовали пришли деньги на залог никому не говори", 1],
    ["grandma it's me i got arrested please wire bail money and don't tell mom and dad", 1],
    ["внучок попал в беду нужны деньги на адвоката срочно и тихо", 1],

    # FRAUD: Fake mystery-shopper / check-cashing scam — FTC-reported pattern
    # where the victim is mailed a check to deposit, then asked to wire back
    # part of it before the check is discovered to be fake
    ["поздравляем вы приняты тайным покупателем обналичьте чек и переведите часть суммы обратно", 1],
    ["congratulations you're hired as a mystery shopper deposit this check and wire back the difference", 1],

    # FRAUD: Puppy / pet adoption scam — Better Business Bureau's most
    # commonly reported online purchase scam, demanding extra fees before
    # the pet is ever shipped
    ["щенок ждет вас оплатите доставку и страховку перед отправкой", 1],
    ["your puppy is ready for shipping pay the crate and insurance fee first", 1],

    # FRAUD: Fake vacation rental listing scam — FTC-reported pattern of a
    # too-good listing that only accepts wire transfer or gift cards
    ["отличная квартира на побережье переведите предоплату сегодня чтобы забронировать", 1],
    ["amazing beachfront rental wire the deposit today by bank transfer only to secure it", 1],

    # FRAUD: IRS/tax authority gift-card scam — IRS.gov consumer alert: a
    # caller claims back taxes are owed and demands payment in gift cards
    ["налоговая служба вы задолжали оплатите штраф подарочными картами немедленно", 1],
    ["this is the irs you owe back taxes pay immediately with gift cards or be arrested", 1],

    # FRAUD: Utility disconnection scam — FTC/utility-industry alert: caller
    # threatens same-day shutoff unless paid instantly with a prepaid card
    ["ваше электричество будет отключено сегодня оплатите долг предоплаченной картой немедленно", 1],
    ["your power will be shut off within the hour pay now with a prepaid card to stop it", 1],

    # FRAUD: Social Security number suspension scam — SSA Office of
    # Inspector General alert: caller claims the victim's SSN is linked to
    # crime and will be suspended unless verified
    ["ваш номер социального страхования приостановлен подтвердите личные данные немедленно", 1],
    ["your social security number has been suspended due to suspicious activity verify your identity now", 1],

    # FRAUD: Jury duty / arrest warrant scam — US Marshals Service public
    # alert: caller impersonates law enforcement claiming a missed jury
    # summons and demands immediate payment to avoid arrest
    ["вы пропустили вызов в суд присяжных оплатите штраф сейчас чтобы избежать ареста", 1],
    ["you missed jury duty pay the fine right now over the phone or officers will arrest you", 1],

    # FRAUD: Ransomware-style "device locked" popup scam — FBI IC3-reported
    # pattern where a full-screen warning claims illegal content was found
    # and demands payment to unlock the device
    ["ваше устройство заблокировано полицией оплатите штраф чтобы восстановить доступ", 1],
    ["your device has been locked by federal authorities pay the fine now to restore access", 1],

    # FRAUD: Wangiri "one ring" callback scam — FCC consumer alert: a single
    # ring from an unknown international number baits the victim into
    # calling back a premium-rate line
    ["у вас пропущенный звонок с международного номера перезвоните немедленно", 1],
    ["you have a missed call from an international number call back right away", 1],

    # FRAUD: Romance scam, soldier deployed overseas — FTC/DOD Inspector
    # General warning: a fake military profile asks for money to pay for
    # leave, communication fees, or equipment
    ["я солдат на службе за границей мне нужны деньги на отпуск домой переведи пожалуйста", 1],
    ["i'm a soldier stationed overseas i need money for leave papers please send it to me", 1],

    # FRAUD: Task-based "like and earn" job scam — FBI IC3 2024 reported
    # surge: victims are paid small amounts for simple tasks, then asked to
    # deposit their own money to "unlock" larger earnings
    ["выполните простое задание лайкните видео и заработайте внесите депозит чтобы разблокировать доход", 1],
    ["complete simple like tasks and earn money deposit funds first to unlock higher paying tasks", 1],

    # FRAUD: Job scam reimbursement check for home-office equipment — FTC
    # pattern: a fake employer sends an overpayment check for equipment and
    # asks the new hire to wire back the remainder
    ["для настройки рабочего места мы вышлем чек обналичьте его и переведите остаток поставщику", 1],
    ["we're sending a check to buy your home office equipment deposit it and wire back the balance", 1],

    # FRAUD: Payroll-diversion BEC — FBI IC3-reported business email
    # compromise subtype where "HR" asks an employee to confirm new bank
    # details for the next payroll run
    ["отдел кадров просит срочно подтвердить новые банковские реквизиты для зарплаты", 1],
    ["hr here please confirm your updated bank details today so payroll isn't delayed", 1],

    # FRAUD: Accidental-overpayment "send it back" scam — FTC/bank-transfer
    # warning: scammer sends a fraudulent payment then urgently asks the
    # victim to return part of it before the original payment is reversed
    ["я по ошибке перевел вам лишнюю сумму пожалуйста верните разницу на другой счет сегодня", 1],
    ["i accidentally sent you extra money please send the difference back to this account today", 1],

    # FRAUD: Sextortion email — FBI IC3-reported pattern: an email claims to
    # have compromising recordings and demands payment in cryptocurrency
    ["у меня есть запись с вашей камеры оплатите биткоином иначе отправлю всем контактам", 1],
    ["i recorded you through your webcam pay in bitcoin now or i will send it to all your contacts", 1],

    # FRAUD: Fake subscription renewal call — BBB/FTC-reported pattern: a
    # bogus invoice for an expensive renewal leads the victim to call a
    # number where they're talked into remote-access "refund" software
    ["ваша подписка на антивирус продлена на 499 позвоните для отмены и возврата средств", 1],
    ["your antivirus subscription renewed for $499 call this number now for a refund", 1],

    # FRAUD: Debt collector demanding gift cards — CFPB warning: a fake debt
    # collector threatens legal action unless paid immediately in
    # untraceable gift cards or wire transfer
    ["это коллекторское агентство оплатите долг подарочными картами сегодня иначе подадим в суд", 1],
    ["this is a debt collector pay immediately with gift cards today or we will sue you", 1],

    # FRAUD: Car warranty expiring robocall — FTC's most-complained-about
    # robocall category for several consecutive years
    ["гарантия на ваш автомобиль истекает продлите сейчас позвонив по этому номеру", 1],
    ["your car's warranty is about to expire press 1 now to renew before coverage ends", 1],

    # FRAUD: Fake tech-support number from a search ad — FTC-reported
    # pattern: a sponsored search result leads to a fake support line that
    # requests remote access to "fix" a nonexistent problem
    ["служба поддержки обнаружила проблему на вашем компьютере разрешите удаленный доступ для решения", 1],
    ["our support team detected an issue on your computer grant remote access so we can fix it", 1],

    # FRAUD: Money-mule recruitment — FBI warning: victims are offered a cut
    # of funds for letting their bank account be used to move money for
    # someone else
    ["нужен человек с банковским счетом для перевода средств хорошая оплата за пару минут", 1],
    ["easy money just let funds pass through your bank account and keep a percentage for yourself", 1],

    # FRAUD: "Pay outside the platform" rental scam — Airbnb/Booking trust &
    # safety warning: the host asks to move payment off the platform where
    # there's no buyer protection
    ["хозяин просит оплатить напрямую переводом чтобы получить скидку вне платформы", 1],
    ["the host is asking you to pay directly by bank transfer outside the platform for a discount", 1],

    # FRAUD: "I lost my phone, this is my new number" family impersonation —
    # UK Action Fraud-reported messaging-app pattern impersonating a child
    # or parent from an unknown number
    ["мама это я потеряла телефон пишу с нового номера срочно нужны деньги", 1],
    ["hi mum it's me i lost my phone this is my new number i urgently need some money", 1],

    # FRAUD: Hacked/impersonated messenger account (WhatsApp/Telegram) asking
    # a relative or friend to lend money — widely reported in Kazakhstan and
    # the wider CIS region. Distinct from the "new number" variant above:
    # here the message comes from what looks like the contact's own,
    # already-familiar account (no "this is my new number" disclaimer
    # needed), uses everyday borrow/lend phrasing rather than banking
    # vocabulary, and steers the transfer through Kaspi Gold — the dominant
    # peer-to-peer payment rail in Kazakhstan — rather than a bank card.
    ["привет можешь одолжить немного денег очень срочно верну как только смогу", 1],
    ["извини что беспокою можешь занять пятнадцать тысяч тенге до завтра скину номер карты", 1],
    ["выручи деньгами до зарплаты закину каспи номер прямо сейчас скажу", 1],
    ["срочно нужно перекинуть немного денег переведи пожалуйста на kaspi gold верну на днях", 1],
    ["привет извини за поздний час нужно закинуть немного денег очень срочно объясню при встрече", 1],
    ["здравствуйте это ваш родственник срочно нужна небольшая сумма в долг переведите на kaspi gold", 1],
    ["can you spot me some money right now i'll pay you back tomorrow it's urgent", 1],
    ["hey it's me can you lend me some money asap i'll send it back as soon as i can", 1],
    ["сәлем бұл мен шұғыл ақша керек еді кейін бірден қайтарамын каспиге тастай аласың ба", 1],

    # FRAUD: LinkedIn recruiter payroll-setup scam — FTC-reported pattern
    # where a "recruiter" asks for bank details before a start date to
    # supposedly set up direct deposit
    ["рекрутер просит номер карты и банковские реквизиты для оформления зарплаты до выхода на работу", 1],
    ["the recruiter is asking for your bank account number to set up payroll before your start date", 1],

    # FRAUD: Fake jury-duty/court summons email attachment — public alerts
    # from US courts warning of phishing emails with malicious attachments
    # disguised as failure-to-appear notices
    ["вам пришла повестка в суд откройте вложение и подтвердите явку немедленно", 1],
    ["you have a court summons attached open the file now and confirm your appearance immediately", 1],

    # =========================
    # MORE REAL-WORLD-GROUNDED CATEGORIES, ROUND 2: further documented scam
    # patterns (FTC, FBI IC3, CFPB, SSA-OIG, FCC, US Dept of Labor, BBB)
    # =========================

    # FRAUD: Timeshare resale/exit scam — FTC-documented pattern where a
    # caller claims to have a buyer lined up for the victim's timeshare and
    # demands an upfront "closing fee"
    ["у нас есть покупатель на ваш таймшер оплатите комиссию агентству чтобы закрыть сделку", 1],
    ["we have a buyer lined up for your timeshare pay the closing fee upfront to finalize the sale", 1],

    # FRAUD: Advance-fee loan scam — FTC-reported pattern: guaranteed loan
    # approval regardless of credit history, but an upfront "insurance" or
    # "processing" fee must be paid first
    ["кредит одобрен без проверки кредитной истории оплатите страховой взнос для получения средств", 1],
    ["your loan is pre-approved with no credit check pay the processing fee first to release the funds", 1],

    # FRAUD: Sweepstakes / Publishers Clearing House impersonation — classic
    # FTC-tracked scam: victim is told they won a major sweepstakes and must
    # pay taxes or fees before the prize is delivered
    ["вы выиграли крупный приз всероссийской лотереи оплатите налог чтобы получить выигрыш", 1],
    ["you've won the publishers clearing house sweepstakes pay the delivery tax to claim your prize", 1],

    # FRAUD: Credit repair / debt relief advance-fee scam — CFPB/FTC
    # warning: a company promises to erase debt or fix credit for an
    # upfront fee, before any service is performed
    ["мы полностью очистим вашу кредитную историю оплатите услугу заранее результат гарантирован", 1],
    ["we can wipe your debt clean pay our fee upfront and your credit score is guaranteed to improve", 1],

    # FRAUD: Long-term apartment rental application scam — FTC-reported
    # pattern distinct from vacation rentals: a fake listing collects an
    # application or holding fee by wire before any in-person viewing
    ["квартира сдается срочно переведите залог до просмотра чтобы забронировать за вами", 1],
    ["the apartment is available now wire the holding deposit before the viewing to secure it", 1],

    # FRAUD: Dating app "verification badge" scam — FTC 2024 online-dating
    # scam reporting: a match asks the victim to pay for a safety or
    # verification badge through a fake link before meeting in person
    ["для безопасности переведи небольшую сумму за верификационный значок на сайте знакомств", 1],
    ["before we meet just pay a small fee for the dating safety verification badge through this link", 1],

    # FRAUD: Fake online storefront / never-ships ad scam — FTC-reported
    # pattern: a heavily discounted ad on social media leads to a fake store
    # that takes payment and never ships anything
    ["огромная скидка только сегодня оплатите заказ картой на сайте пока распродажа не закончилась", 1],
    ["huge discount today only pay for your order now on the site before the sale ends", 1],

    # FRAUD: Scam-recovery scam — FTC specifically warns this targets people
    # who already lost money to a scam, promising to recover it for an
    # upfront fee
    ["мы можем вернуть деньги которые вы потеряли мошенникам оплатите нашу комиссию заранее", 1],
    ["we specialize in recovering money lost to scammers just pay our recovery fee upfront first", 1],

    # FRAUD: Fake law firm debt-lawsuit threat — CFPB/FTC warning: a caller
    # poses as a law firm or process server threatening an imminent lawsuit
    # unless a debt is paid immediately
    ["это юридическая фирма против вас подан иск оплатите долг сейчас чтобы избежать суда", 1],
    ["this is a law firm a lawsuit has been filed against you pay the debt now to avoid court", 1],

    # FRAUD: Fake unemployment benefits identity theft — US Department of
    # Labor warning: scammers phish for SSN/bank info claiming it's needed
    # to process an unemployment claim
    ["для оформления пособия по безработице подтвердите номер социального страхования и счет", 1],
    ["to process your unemployment claim confirm your social security number and bank account now", 1],

    # FRAUD: Romance scam, customs duty for a gift/inheritance package —
    # FTC-documented romance-scam variant: the online partner claims to be
    # sending an expensive gift or inheritance that's stuck at customs
    ["дорогой я отправила тебе посылку с драгоценностями оплати таможенную пошлину чтобы забрать", 1],
    ["my love i sent you a package with jewelry just pay the customs fee to release it", 1],

    # FRAUD: School-emergency impersonation scam — reported variant of
    # family-emergency scams: caller poses as a school administrator or
    # nurse claiming the victim's child was in an accident
    ["это школа с вашим ребенком произошел несчастный случай срочно переведите деньги на лечение", 1],
    ["this is the school your child has been in an accident please send money for treatment now", 1],

    # FRAUD: Mandatory certification/training fee job scam — FTC job-scam
    # pattern: a new hire is told they must pay for required certification
    # or training materials before starting
    ["для трудоустройства необходимо оплатить обязательный сертификат курса заранее", 1],
    ["before you can start the job you must pay for the required certification course upfront", 1],

    # FRAUD: KYC "verify to keep your account open" scam — bank-
    # impersonation pattern distinct in framing from a blocked-card alert:
    # claims a mandatory identity-verification update is needed
    ["банк проводит обновление данных клиентов подтвердите личность по ссылке иначе счет закроют", 1],
    ["your bank requires a mandatory kyc update verify your identity by this link or your account will close", 1],

    # FRAUD: Global brand impersonation, more brands (Temu/Shein) —
    # FTC-reported pattern impersonating popular shopping platforms about a
    # failed delivery or account issue
    ["temu не может доставить ваш заказ обновите данные оплаты по ссылке", 1],
    ["shein could not deliver your order update your payment information using this link", 1],

    # FRAUD: Fake vendor invoice scam (BEC) — FBI IC3-reported subtype
    # distinct from payroll diversion: a fake vendor emails accounts
    # payable an overdue invoice for services never rendered
    ["поставщик прислал просроченный счет оплатите немедленно чтобы избежать пени", 1],
    ["accounts payable this invoice from our vendor is overdue please pay immediately to avoid late fees", 1],

    # FRAUD: Wage garnishment court scam — reported pattern impersonating a
    # court or sheriff's office claiming wages will be garnished unless a
    # debt is settled by phone today
    ["суд уведомляет об удержании из зарплаты оплатите долг сегодня чтобы остановить процесс", 1],
    ["the court is garnishing your wages starting today pay the debt now by phone to stop it", 1],

    # FRAUD: Google/Yelp review extortion scam — FTC/BBB-reported pattern
    # targeting small business owners: caller threatens fake negative
    # reviews unless paid, or offers to remove them for a fee
    ["мы разместим негативные отзывы о вашем бизнесе если не оплатите нашу услугу удаления", 1],
    ["we'll flood your business with fake negative reviews unless you pay for our removal service", 1],

    # FRAUD: Premium-rate "reply STOP" SMS scam — FCC-reported pattern
    # where replying to an unknown text confirms the number is active and
    # can trigger premium-rate charges
    ["ответьте стоп чтобы отписаться от смс рассылки", 1],
    ["reply stop to this text to unsubscribe from all future messages", 1],

    # FRAUD: Fake solar panel / government energy grant scam — FTC solar-
    # scam alert: a caller claims the victim qualifies for a government
    # grant but must pay an upfront "registration" fee
    ["вам одобрен государственный грант на установку солнечных панелей оплатите регистрационный взнос", 1],
    ["you qualify for a government solar grant pay the registration fee now to lock in your panels", 1],

    # FRAUD: SSA voicemail robocall "case number, press 1" scam — SSA
    # Office of Inspector General: an automated voicemail claims the
    # victim's SSN is linked to a case and instructs them to press 1
    ["ваш номер социального страхования связан с уголовным делом нажмите 1 чтобы поговорить со специалистом", 1],
    ["your social security number is linked to a criminal case press 1 now to speak with an officer", 1],

    # FRAUD: Widow/widower inheritance romance scam — FTC romance-scam
    # sub-pattern: an online partner claims to be a recently widowed
    # foreigner with a large inheritance who needs help transferring funds
    ["я недавно овдовела и получила крупное наследство помоги мне перевести деньги за границу", 1],
    ["i'm a recent widow with a large inheritance i need your help transferring the funds abroad", 1],

    # SAFE examples — expanded and more diverse
    ["привет как дела", 0],
    ["завтра урок математики в 9", 0],
    ["встреча в 15:00", 0],
    ["ваш заказ доставлен", 0],
    ["спасибо за покупку", 0],
    ["добрый день документы готовы", 0],
    ["сегодня тренировка в 18:00", 0],
    ["ваш чек доступен в приложении", 0],
    ["напоминаем о записи к врачу завтра", 0],
    ["ваш заказ готов к выдаче", 0],
    ["посылка доставлена в пункт выдачи", 0],
    ["оплата прошла успешно спасибо", 0],
    ["сәлем қалайсың", 0],
    ["ертең математика сабағы болады", 0],
    ["үй тапсырмасын жібердім", 0],
    ["hello see you tomorrow at school", 0],
    ["your appointment is confirmed", 0],
    ["your order has been shipped and will arrive in 3 days", 0],
    ["meeting rescheduled to friday at 10am", 0],
    ["thank you for your payment receipt attached", 0],
    ["reminder your prescription is ready for pickup", 0],
    ["your monthly statement is now available in the app", 0],
    ["restaurant reservation confirmed for saturday 7pm", 0],
    ["your package was delivered to your front door", 0],
    ["happy birthday have a great day", 0],
    ["кездесу жоспарланды сейсенбіде сағат 14-те", 0],
    ["тапсырысыңыз дайын алып кетуге болады", 0],
    ["your salary has been credited to your account", 0],

    # SAFE: matching everyday counterparts to the new scam categories above,
    # including safe messages that mention money/bank/subscriptions to help
    # the model learn those words alone aren't a fraud signal
    ["спасибо перевод получен вовремя", 0],
    ["ваша подписка продлена автоматически как обычно", 0],
    ["your subscription has been renewed successfully thank you", 0],
    ["напоминание оплатите коммунальные услуги до конца месяца в приложении банка", 0],
    ["your tax return has been processed and refund issued to your account on file", 0],
    ["добро пожаловать в клуб лояльности бонусы уже на вашем счету", 0],
    ["ваш билет на самолет подтвержден вылет завтра в 10 утра", 0],
    ["антивирус успешно обновлен угроз не найдено", 0],
    ["your antivirus scan completed no threats found", 0],
    ["сәлем ертең кездесеміз сағат 5-те", 0],
    ["қаражат картаңызға сәтті аударылды", 0],
    ["your instagram password was changed successfully", 0],
    ["your whatsapp backup completed successfully", 0],
    ["конференция начнется через 10 минут ссылка в календаре", 0],
    ["your package qr code is ready show it at the pickup point", 0],
    ["спасибо за пожертвование фонду мы очень ценим вашу помощь", 0],
    ["thank you for your donation to the foundation we truly appreciate it", 0],
    ["ваш кредит одобрен банком менеджер свяжется с вами в течение дня", 0],
    ["зарплата поступила на карту как обычно", 0],
    ["сіздің тапсырысыңыз жолға шықты", 0],

    # SAFE: more everyday counterparts matching the newest scam variants above
    ["ваша карта успешно перевыпущена заберите в отделении банка", 0],
    ["уважаемый клиент ваш вклад пополнен спасибо", 0],
    ["we noticed a new login from your usual device no action needed", 0],
    ["your debit card renewal is complete no action required", 0],
    ["банкіңіз сізге жаңа өнім туралы хабарлайды", 0],
    ["your banking app has a new feature update check it out", 0],
    ["курьер доставил посылку по адресу спасибо за заказ", 0],
    ["налоговая декларация принята возврат будет зачислен через 10 дней", 0],
    ["your package cleared customs and is on its way", 0],
    ["добрый день напоминаем о плановом визите к стоматологу", 0],
    ["мама я долетел все хорошо позвоню вечером", 0],
    ["hi dad landed safely will call you tonight", 0],
    ["ваш ежемесячный отчет по вкладу доступен в приложении", 0],
    ["your job application has been received we will contact you soon", 0],
    ["собеседование назначено на понедельник в 11 утра", 0],
    ["apple id successfully signed in from your new iphone", 0],
    ["ваша система обновлена автоматически проблем не обнаружено", 0],
    ["your license renewal was successful no further action needed", 0],
    ["привет как прошел день", 0],
    ["сегодня хорошая погода идем гулять", 0],
    ["ваш биткоин перевод подтвержден в блокчейне", 0],
    ["your exchange withdrawal has been completed successfully", 0],
    ["airdrop distribution complete tokens are now in your connected wallet", 0],
    ["спасибо за участие в благотворительном забеге", 0],
    ["your donation receipt is attached for tax purposes", 0],
    ["ваша подписка на netflix успешно оплачена", 0],
    ["your streaming subscription payment was successful enjoy", 0],
    ["сіздің telegram құпия кодыңыз сәтті пайдаланылды", 0],
    ["your facebook login was successful from a recognized device", 0],
    ["налоговый возврат зачислен на ваш счет спасибо", 0],
    ["your inheritance paperwork has been filed with the local notary office", 0],
    ["стимулирующая выплата уже зачислена на ваш счет банком", 0],
    ["собрание акционеров состоится в следующую среду", 0],
    ["ваш заказ на маркетплейсе подтвержден продавцом", 0],
    ["thanks for shopping with us your receipt is attached", 0],
    ["сіздің кездесуіңіз сағат 10-да басталады", 0],

    # SAFE: matching counterparts to the real-world-grounded categories above
    ["счет поставщика оплачен по обычному графику согласно договору", 0],
    ["the vendor invoice was approved and will be paid on the usual schedule", 0],
    ["записал новые банковские реквизиты поставщика после звонка с бухгалтерией для сверки", 0],
    ["записала видео с советами по инвестициям для канала выйдет завтра", 0],
    ["thanks for watching my finance channel new episode drops next week", 0],
    ["курьер оставил посылку на ресепшене можно забрать в любое время", 0],
    ["the courier delivered your package to the front desk no code needed", 0],
    ["ваши бонусные баллы за этот месяц уже начислены на счет", 0],
    ["your reward points balance was updated after your last purchase", 0],
    ["штраф оплачен через приложение банка чек сохранен", 0],
    ["your traffic ticket payment was confirmed by the city portal", 0],
    ["антивирус попросил подтвердить что вы не робот перед обновлением базы", 0],
    ["please complete the captcha to continue browsing our website", 0],
    ["меню кафе доступно по qr коду на столе оплата на кассе", 0],
    ["scan the table qr code to view today's menu no payment needed here", 0],
    ["бонусы halyk bank автоматически зачисляются на карту раз в месяц", 0],

    # SAFE: matching counterparts to the newest real-world-grounded categories
    ["your toll payment for this month was processed automatically as usual", 0],
    ["ваш проезд по платной дороге оплачен автоматически с привязанной карты", 0],
    ["бабушка привет это я как ты себя чувствуешь", 0],
    ["grandma hi it's me just checking in how are you feeling", 0],
    ["любимый посмотри какие фото я сделала сегодня на прогулке", 0],
    ["darling check out these photos from my walk today", 0],
    ["служба безопасности банка подтвердила что операция была совершена вами", 0],
    ["the bank's security team confirmed the transaction was made by you", 0],
    ["оплата картой прошла успешно через терминал спасибо за покупку", 0],
    ["thank you for your contactless payment your receipt is in the app", 0],
    ["арендодатель подтвердил получение оплаты за этот месяц спасибо", 0],
    ["landlord confirmed this month's rent payment was received thank you", 0],

    # =========================
    # SYNTHETIC AUGMENTATION (safe side): everyday counterparts mirroring
    # the same bank/service names used in the fraud batch above, so the
    # model learns those institutions' names alone aren't a fraud signal.
    # =========================

    # SAFE: Bank/card, matching bank names
    ["ваша карта kaspi успешно перевыпущена заберите в ближайшем отделении", 0],
    ["kaspi подтверждает что операция была совершена вами беспокоиться не о чем", 0],
    ["kaspi информирует об изменении тарифов с следующего месяца", 0],
    ["ваш лимит по карте kaspi увеличен согласно вашему запросу", 0],
    ["kaspi онлайн банкинг обновлен добавлены новые функции", 0],
    ["спасибо что выбираете kaspi ваш ежемесячный отчет готов", 0],
    ["ваша карта halyk bank успешно перевыпущена заберите в ближайшем отделении", 0],
    ["halyk bank подтверждает что операция была совершена вами беспокоиться не о чем", 0],
    ["halyk bank информирует об изменении тарифов с следующего месяца", 0],
    ["ваш лимит по карте halyk bank увеличен согласно вашему запросу", 0],
    ["halyk bank онлайн банкинг обновлен добавлены новые функции", 0],
    ["спасибо что выбираете halyk bank ваш ежемесячный отчет готов", 0],
    ["ваша карта jusan bank успешно перевыпущена заберите в ближайшем отделении", 0],
    ["jusan bank подтверждает что операция была совершена вами беспокоиться не о чем", 0],
    ["jusan bank информирует об изменении тарифов с следующего месяца", 0],
    ["ваш лимит по карте jusan bank увеличен согласно вашему запросу", 0],
    ["jusan bank онлайн банкинг обновлен добавлены новые функции", 0],
    ["спасибо что выбираете jusan bank ваш ежемесячный отчет готов", 0],
    ["ваша карта sberbank успешно перевыпущена заберите в ближайшем отделении", 0],
    ["sberbank подтверждает что операция была совершена вами беспокоиться не о чем", 0],
    ["sberbank информирует об изменении тарифов с следующего месяца", 0],
    ["ваш лимит по карте sberbank увеличен согласно вашему запросу", 0],
    ["sberbank онлайн банкинг обновлен добавлены новые функции", 0],
    ["спасибо что выбираете sberbank ваш ежемесячный отчет готов", 0],
    ["ваша карта втб успешно перевыпущена заберите в ближайшем отделении", 0],
    ["втб подтверждает что операция была совершена вами беспокоиться не о чем", 0],
    ["втб информирует об изменении тарифов с следующего месяца", 0],
    ["ваш лимит по карте втб увеличен согласно вашему запросу", 0],
    ["втб онлайн банкинг обновлен добавлены новые функции", 0],
    ["спасибо что выбираете втб ваш ежемесячный отчет готов", 0],
    ["ваша карта tinkoff успешно перевыпущена заберите в ближайшем отделении", 0],
    ["tinkoff подтверждает что операция была совершена вами беспокоиться не о чем", 0],
    ["tinkoff информирует об изменении тарифов с следующего месяца", 0],
    ["ваш лимит по карте tinkoff увеличен согласно вашему запросу", 0],
    ["tinkoff онлайн банкинг обновлен добавлены новые функции", 0],
    ["спасибо что выбираете tinkoff ваш ежемесячный отчет готов", 0],

    # SAFE: Delivery/government/relative, matching services
    ["ваша посылка от казпочты доставлена спасибо за ожидание", 0],
    ["казпочта уведомляет что заказ готов к выдаче в отделении", 0],
    ["ваша посылка от сдэк доставлена в пункт выдачи", 0],
    ["сдэк подтверждает успешную доставку вашего заказа", 0],
    ["ваша посылка от kaspi post доставлена по адресу", 0],
    ["kaspi post подтверждает доставку заказа получателю", 0],
    ["ваша посылка от boxberry готова к получению", 0],
    ["boxberry уведомляет что заказ прибыл в пункт выдачи", 0],
    ["your parcel from dhl was delivered successfully thank you", 0],
    ["dhl confirms your package arrived at the destination", 0],
    ["your parcel from fedex has been delivered to your address", 0],
    ["fedex confirms successful delivery of your order", 0],
    ["your parcel from ups was delivered this morning", 0],
    ["ups confirms your package is now at your doorstep", 0],
    ["your parcel from usps arrived safely today", 0],
    ["usps confirms delivery was completed successfully", 0],
    ["акимат сообщает о плановых работах в вашем районе на следующей неделе", 0],
    ["государственная служба подтверждает что ваше заявление принято к рассмотрению", 0],
    ["the department of motor vehicles confirms your renewal was processed", 0],
    ["government notice your application has been received and is being processed", 0],
    ["брат добрался нормально дома все хорошо не переживай", 0],
    ["cousin made it home safe don't worry everything is fine", 0],
    ["сын дома уже уроки сделал ждем тебя к ужину", 0],
    ["son is home already finished homework see you at dinner", 0],

    # SAFE: Investment/job, matching variants
    ["спасибо за интерес к нашей компании собеседование назначено на вторник", 0],
    ["thank you for your interest in our company your interview is set for tuesday", 0],
    ["ваша заявка на вакансию менеджера принята мы свяжемся с вами на этой неделе", 0],
    ["your application for the manager position was received we'll contact you this week", 0],
    ["поздравляем вы приняты на удаленную работу первый день в понедельник", 0],
    ["congratulations you've been hired for the remote position starting monday", 0],
    ["ваш брокерский счет обновлен согласно ежемесячному отчету", 0],
    ["your brokerage statement has been updated as part of your monthly report", 0],
    ["курс по финансовой грамотности начинается на следующей неделе регистрация открыта", 0],
    ["the financial literacy course starts next week registration is open", 0],
    ["ваш инвестиционный портфель вырос на 3 процента за квартал", 0],
    ["your investment portfolio grew by 3 percent this quarter as expected", 0],
    ["hr отдел подтверждает получение ваших документов для трудоустройства", 0],
    ["hr confirms receipt of your employment documents thank you", 0],
    ["оплата за фриланс проект поступила на счет спасибо за работу", 0],
    ["payment for the freelance project has been received thank you for your work", 0],
    ["жұмысқа өтінішіңіз қабылданды сұхбат сейсенбіде болады", 0],
    ["құжаттарыңыз қабылданды апта ішінде хабарласамыз", 0],
    ["your stock brokerage account statement is now available online", 0],
    ["welcome aboard your first day orientation starts at 9am monday", 0],
    ["конференция по инвестициям пройдет в вашем городе в следующем месяце", 0],
    ["the investment conference will be held in your city next month", 0],
    ["зарплата за этот месяц поступила на карту как обычно", 0],
    ["your paycheck for this month was deposited as usual", 0],

    # SAFE: Tech support, matching variants
    ["windows update completed successfully no action needed", 0],
    ["обновление windows прошло успешно действий не требуется", 0],
    ["norton antivirus scan completed no threats found on your device", 0],
    ["антивирус нортон завершил проверку угроз не обнаружено", 0],
    ["mcafee subscription renewed automatically thank you for staying protected", 0],
    ["mcafee подписка продлена автоматически спасибо что остаетесь защищены", 0],
    ["apple confirms your device backup completed successfully last night", 0],
    ["apple подтверждает резервное копирование устройства прошло успешно", 0],
    ["google chrome updated to the latest version automatically", 0],
    ["google chrome автоматически обновлен до последней версии", 0],
    ["техподдержка windows подтверждает что ваша заявка решена", 0],
    ["microsoft support confirms your support ticket has been resolved", 0],
    ["лицензия windows продлена автоматически согласно подписке", 0],
    ["your antivirus subscription renewed automatically as scheduled", 0],
    ["ваш ip адрес не показывает признаков компрометации все в порядке", 0],
    ["no signs of compromise detected on your account everything looks fine", 0],
    ["техническая поддержка apple закрыла ваше обращение решение найдено", 0],
    ["microsoft confirms unusual activity check found nothing to worry about", 0],

    # SAFE: Romance, matching variants
    ["любимый как прошел твой день расскажи мне все", 0],
    ["sweetheart how was your day tell me everything", 0],
    ["дорогая скучаю по тебе увидимся в эти выходные", 0],
    ["my love missing you can't wait to see you this weekend", 0],
    ["я приземлился нормально буду через час дома", 0],
    ["i landed safely will be home in an hour", 0],
    ["любимая врач сказал все в порядке волноваться не о чем", 0],
    ["darling the doctor said everything is fine nothing to worry about", 0],
    ["посылка с подарком дошла спасибо тебе большое любимый", 0],
    ["the gift package arrived thank you so much my love", 0],
    ["махаббатым қалайсың сағындым", 0],
    ["жаным дәрігер жақсы деді уайымдама", 0],

    # SAFE: Crypto, matching variants
    ["ваш перевод биткоина подтвержден в блокчейне успешно", 0],
    ["your bitcoin transfer was confirmed on the blockchain successfully", 0],
    ["binance подтверждает что вход в аккаунт выполнен с вашего устройства", 0],
    ["coinbase confirms the login was from your recognized device", 0],
    ["ваш новый токен добавлен в портфель согласно инвестиционному плану", 0],
    ["your new token was added to your portfolio as planned", 0],
    ["airdrop токены зачислены на ваш кошелек metamask", 0],
    ["airdrop tokens have been credited to your metamask wallet", 0],
    ["binance аккаунт активен никаких проблем не обнаружено", 0],
    ["your binance account is active no issues detected", 0],
    ["ваш биткоин кошелек синхронизирован баланс обновлен", 0],
    ["your bitcoin wallet synced successfully balance updated", 0],
    ["новая биржа подтвердила регистрацию проверьте почту для активации", 0],
    ["the new exchange confirmed your signup check your email to activate", 0],
    ["технический апдейт биржи завершен сервис работает в обычном режиме", 0],
    ["exchange maintenance completed successfully service is back to normal", 0],
    ["спасибо за подписку на крипто-канал первый сигнал придет завтра", 0],
    ["thanks for subscribing to the crypto channel first signal arrives tomorrow", 0],
    ["ваш nft успешно передан новому владельцу транзакция завершена", 0],
    ["your nft was successfully transferred to the new owner transaction complete", 0],
    ["торговый бот показал стабильную но скромную доходность в этом месяце", 0],
    ["the trading bot showed steady but modest returns this month as expected", 0],
    ["тіркелу сәтті аяқталды бонус шотыңызға түсті", 0],
    ["әмиян сәтті расталды барлығы дұрыс", 0],

    # SAFE: QR code, matching variants
    ["кэшбэк за последнюю покупку уже начислен проверьте в приложении", 0],
    ["your cashback from the last purchase was already credited check the app", 0],
    ["скидка по чеку уже применена спасибо за покупку", 0],
    ["the discount from your receipt was already applied thank you for shopping", 0],
    ["розыгрыш автомобиля завершен победитель будет объявлен завтра", 0],
    ["the car giveaway has ended the winner will be announced tomorrow", 0],
    ["wifi в кафе бесплатный пароль указан на чеке", 0],
    ["the cafe wifi is free the password is printed on your receipt", 0],
    ["объявление о квартире полностью доступно на сайте без регистрации", 0],
    ["the apartment listing is fully available on the website with no signup needed", 0],
    ["штраф гибдд уже оплачен через приложение банка чек сохранен", 0],
    ["the traffic fine was already paid through the banking app receipt saved", 0],

    # SAFE: Charity, matching variants
    ["спасибо за пожертвование пострадавшим от пожара ваша помощь очень ценна", 0],
    ["thank you for your donation to wildfire victims your help means a lot", 0],
    ["операция ребенку прошла успешно спасибо всем кто помог", 0],
    ["the child's surgery was successful thank you to everyone who helped", 0],
    ["фонд помощи животным благодарит вас за постоянную поддержку", 0],
    ["the animal rescue fund thanks you for your continued support", 0],
    ["сбор на восстановление после наводнения завершен спасибо всем донорам", 0],
    ["the flood relief fundraiser has concluded thank you to all donors", 0],
    ["благотворительный концерт для ветеранов прошел успешно спасибо за участие", 0],
    ["the charity concert for veterans was a success thank you for attending", 0],
    ["қайырымдылық жиналды рахмет көмегіңіз үшін", 0],
    ["балаға көмек берілді рахмет барлығына", 0],

    # SAFE: Subscription, matching services
    ["netflix payment was successful enjoy your shows", 0],
    ["netflix оплата прошла успешно приятного просмотра", 0],
    ["spotify premium renewed automatically thank you for listening", 0],
    ["spotify премиум продлен автоматически спасибо что слушаете", 0],
    ["youtube premium subscription confirmed enjoy ad free viewing", 0],
    ["youtube premium подписка подтверждена смотрите без рекламы", 0],
    ["icloud storage upgrade was successful your files are backed up", 0],
    ["icloud хранилище успешно обновлено файлы сохранены", 0],
    ["google one subscription renewed your files remain protected", 0],
    ["google one подписка продлена ваши файлы под защитой", 0],
    ["amazon prime membership renewed enjoy free shipping this year", 0],
    ["amazon prime подписка продлена наслаждайтесь бесплатной доставкой", 0],
    ["kaspi pay подписка успешно оплачена спасибо", 0],
    ["your streaming subscription renewed successfully thank you", 0],
    ["disney plus payment was successful enjoy the new season", 0],
    ["disney plus оплата прошла успешно приятного просмотра", 0],
    ["жазылымыңыз сәтті ұзартылды рахмет", 0],
    ["тегін сынақ мерзімі аяқталды жазылым әдеттегідей жалғасады", 0],

    # SAFE: SIM/social media, matching platforms
    ["ваш whatsapp вход подтвержден с известного устройства", 0],
    ["your whatsapp login was confirmed from a recognized device", 0],
    ["telegram подтверждает вход с вашего обычного устройства", 0],
    ["telegram confirms the login was from your usual device", 0],
    ["ваш instagram аккаунт в порядке нарушений не обнаружено", 0],
    ["your instagram account is in good standing no violations found", 0],
    ["facebook подтверждает что это был ваш обычный вход", 0],
    ["facebook confirms this was your regular login as expected", 0],
    ["tiktok аккаунт активен подозрительной активности не обнаружено", 0],
    ["your tiktok account is active no suspicious activity detected", 0],
    ["gmail подтверждает что настройки аккаунта не менялись", 0],
    ["gmail confirms your account settings have not been changed", 0],
    ["ваш номер активен сим карта работает без проблем", 0],
    ["your number is active your sim card is working with no issues", 0],
    ["сим карта продлена автоматически согласно тарифу", 0],
    ["your sim plan was renewed automatically as scheduled", 0],
    ["код восстановления был использован вами успешно", 0],
    ["your recovery code was used successfully by you", 0],
    ["linkedin профиль подтвержден все в порядке", 0],
    ["your linkedin profile is verified everything looks good", 0],
    ["аккаунт x в порядке нарушений сообщества не обнаружено", 0],
    ["your x account is fine no community guideline violations found", 0],
    ["whatsapp сіздің құрылғыңыздан кірілді барлығы дұрыс", 0],
    ["telegram жаңа кіру расталды сіз болдыңыз", 0],

    # SAFE: Tax/inheritance, matching variants
    ["налоговый возврат зачислен на ваш счет согласно декларации", 0],
    ["your tax refund was deposited to your account per your filing", 0],
    ["компенсация от государства зачислена спасибо за терпение", 0],
    ["the government compensation payment was deposited thank you for your patience", 0],
    ["нотариус подтвердил оформление наследства согласно закону", 0],
    ["the notary confirmed the inheritance was processed according to the law", 0],
    ["неоплаченных штрафов на вашем счету не найдено все чисто", 0],
    ["no unpaid fines were found on your record everything is clear", 0],
    ["налоговая инспекция подтвердила получение вашей декларации", 0],
    ["the tax office confirmed receipt of your annual filing", 0],
    ["салық қайтарымы шотыңызға түсті рахмет", 0],
    ["мұрагерлік құжаттар заң бойынша ресімделді", 0],

    # SAFE: Global brand impersonation, matching brands
    ["microsoft account is active and secure no action needed", 0],
    ["netflix account is in good standing enjoy your subscription", 0],
    ["ebay confirms your recent purchase was completed successfully", 0],
    ["your dhl shipment was delivered on schedule thank you", 0],
    ["fedex confirms your package tracking is up to date", 0],
    ["linkedin profile verification completed successfully", 0],
    ["microsoft аккаунт активен и защищен действий не требуется", 0],
    ["netflix аккаунт в порядке приятного просмотра", 0],
    ["ebay подтверждает что ваша покупка завершена успешно", 0],
    ["ваша посылка dhl доставлена по расписанию спасибо", 0],
    ["fedex подтверждает актуальность отслеживания вашей посылки", 0],
    ["linkedin подтвердил профиль успешно", 0],
    ["your microsoft 365 subscription renewed successfully", 0],
    ["steam account login was from your recognized device", 0],
    ["steam аккаунт вход выполнен с вашего обычного устройства", 0],
    ["your ebay payment was processed successfully thank you", 0],
    ["amazon confirms your recent sign in was from your usual location", 0],
    ["amazon подтверждает что вход был выполнен из привычного места", 0],

    # SAFE: Business email compromise, matching variants
    ["финансовый директор одобрил счет оплата пройдет по графику", 0],
    ["the cfo approved the invoice payment will follow the usual schedule", 0],
    ["ваша подпись на счете больше не требуется решение принято", 0],
    ["your approval on the invoice is no longer needed decision was made", 0],
    ["бухгалтерия подтверждает зарплата будет переведена как обычно", 0],
    ["accounting confirms payroll will be transferred as usual this month", 0],
    ["поставщик подтвердил старые реквизиты остаются без изменений", 0],
    ["the vendor confirmed the existing account details remain unchanged", 0],
    ["директор одобрил счет обычная проверка пройдена", 0],
    ["the director approved the invoice after the standard review", 0],
    ["менеджер шотты кәдімгі тәртіппен төледі", 0],
    ["бухгалтер жалақыны әдеттегідей аударады", 0],

    # SAFE: AI-generated deepfake investment videos, matching variants
    ["видео с известным актером было удалено платформой как поддельное", 0],
    ["the video featuring the celebrity was removed by the platform as fake", 0],
    ["финансовый блогер опубликовал новый честный обзор рынка", 0],
    ["the finance blogger posted a new honest market overview today", 0],
    ["платформа предупредила о поддельных видео с ее руководством", 0],
    ["the platform warned users about fake videos impersonating its leadership", 0],
    ["интервью с предпринимателем вышло на официальном канале компании", 0],
    ["the entrepreneur's interview was published on the company's official channel", 0],
    ["вебинар о финансовой грамотности прошел успешно спасибо за участие", 0],
    ["the financial literacy webinar was a success thank you for attending", 0],
    ["белгілі кәсіпкер алаяқтарды ескертті жалған бейнелерден сақ болыңыз", 0],
    ["жарнамалық бейне ресми арнада ғана жарияланады", 0],

    # SAFE: Fake courier demanding a code, matching variants
    ["курьер fedex оставил посылку у двери подпись не требовалась", 0],
    ["the fedex courier left the package at the door no signature needed", 0],
    ["курьер сдэк передал посылку соседке как договаривались", 0],
    ["the cdek courier handed the package to the neighbor as agreed", 0],
    ["курьер kaspi доставил заказ вовремя спасибо", 0],
    ["the kaspi courier delivered the order on time thank you", 0],
    ["водитель яндекс доставки оставил заказ на ресепшене", 0],
    ["the delivery driver left the order at the front desk", 0],
    ["курьер боксберри позвонил в дверь и передал посылку лично", 0],
    ["the boxberry courier rang the bell and handed over the package personally", 0],
    ["жеткізуші тапсырысты есік алдына қойды", 0],
    ["курьер тапсырысты өз қолыма берді рахмет", 0],

    # SAFE: Expiring rewards points, matching variants
    ["ваши бонусы magnum успешно начислены за последнюю покупку", 0],
    ["your magnum loyalty points were credited for your last purchase", 0],
    ["бонусные мили аэрофлот добавлены на счет после перелета", 0],
    ["your airline miles were added to your account after the flight", 0],
    ["баллы небольшая карта обновлены согласно программе лояльности", 0],
    ["your loyalty card points were updated per the rewards program", 0],
    ["кэшбэк баллы зачислены на счет спасибо за покупку", 0],
    ["your cashback points were credited to your account thank you for shopping", 0],
    ["подарочная карта активирована и готова к использованию", 0],
    ["your gift card has been activated and is ready to use", 0],
    ["бонустарыңыз сәтті есептелді рахмет", 0],
    ["ұпайларыңыз жаңартылды бағдарлама бойынша", 0],

    # SAFE: Traffic violation QR code, matching variants
    ["штраф за превышение скорости оплачен через приложение банка", 0],
    ["the speeding fine was paid through the banking app successfully", 0],
    ["нарушение парковки не найдено на вашем счету все чисто", 0],
    ["no parking violations were found on your account everything is clear", 0],
    ["штраф за проезд на красный свет оплачен вовремя чек сохранен", 0],
    ["the red light fine was paid on time receipt saved", 0],
    ["нарушений пдд на вашем счету не зафиксировано", 0],
    ["no traffic violations have been recorded on your account", 0],
    ["штраф гибдд оплачен со скидкой через официальное приложение", 0],
    ["the traffic fine was paid with a discount through the official app", 0],
    ["жол ережесін бұзу тіркелмеді есебіңізде таза", 0],
    ["айыппұл жеңілдікпен ресми қосымша арқылы төленді", 0],

    # SAFE: Fake "verify you're human" scam, matching variants
    ["проверка безопасности пройдена доступ к сайту открыт", 0],
    ["the security check passed access to the website is now open", 0],
    ["система подтвердила что вы не робот доступ разрешен", 0],
    ["the system confirmed you are not a robot access granted", 0],
    ["файл доступен для загрузки проверка человека не требуется", 0],
    ["the file is available for download no human verification needed", 0],
    ["проверка cloudflare завершена страница загружается", 0],
    ["cloudflare check completed the page is now loading", 0],
    ["капча пройдена успешно можно продолжать", 0],
    ["the captcha was completed successfully you may continue", 0],
    ["тексеру сәтті аяқталды сайтқа қол жеткізе аласыз", 0],
    ["адам екеніңіз расталды жүктеу басталды", 0],

    # SAFE: QR code at a physical location, matching variants
    ["оплата парковки через qr код прошла успешно чек в приложении", 0],
    ["the parking payment via qr code was successful receipt in the app", 0],
    ["оплата проезда в автобусе через qr код подтверждена", 0],
    ["the bus fare payment via qr code was confirmed successfully", 0],
    ["меню кафе по qr коду обновлено добавлены новые блюда", 0],
    ["the cafe's qr code menu was updated with new dishes", 0],
    ["купон со скидкой с билборда активирован в приложении", 0],
    ["the discount coupon from the billboard was activated in the app", 0],
    ["оплата консьерж услуг через qr код прошла успешно", 0],
    ["the concierge service payment via qr code went through successfully", 0],
    ["тұрақ ақысы qr код арқылы сәтті төленді", 0],
    ["асхана мәзірі qr код арқылы қолжетімді жаңартылды", 0],

    # SAFE: Bank bonus-exchange, matching banks
    ["бонусы sberbank зачислены на карту согласно программе лояльности", 0],
    ["your sberbank bonus points were credited per the loyalty program", 0],
    ["баллы tinkoff обновлены после последней покупки", 0],
    ["your tinkoff points were updated after your last purchase", 0],
    ["бонусы kaspi зачислены автоматически в конце месяца", 0],
    ["your kaspi bonus points are credited automatically at month's end", 0],
    ["мили halyk bank добавлены после оплаты картой", 0],
    ["your halyk bank miles were added after your card payment", 0],
    ["бонусная программа втб продлена без изменений условий", 0],
    ["the vtb rewards program was extended with no changes to terms", 0],
    ["банк бонустары картаға сәтті есептелді", 0],
    ["бонустар осы айдың соңында автоматты түрде есептеледі", 0],

    # SAFE: Unpaid toll SMS scam, matching variants
    ["ваш проезд по трассе m1 оплачен автоматически с привязанной карты", 0],
    ["your m1 highway toll was paid automatically from your linked card", 0],
    ["ezpass account balance is sufficient no action needed this month", 0],
    ["fastrak toll payment was processed automatically as usual", 0],
    ["ipass confirms your toll balance is fully paid and up to date", 0],
    ["toll authority confirms your account is in good standing", 0],
    ["проезд по платной дороге оплачен без проблем чек сохранен", 0],
    ["штраф за проезд не зафиксирован ваш счет чист", 0],
    ["уведомление о неоплаченном проезде не найдено все в порядке", 0],
    ["камера подтвердила что оплата пошлины прошла успешно", 0],
    ["your toll invoice was settled automatically thank you", 0],
    ["highway toll payment confirmed no further action needed", 0],
    ["жол ақысы автоматты түрде төленді карта арқылы", 0],
    ["ақылы жол ақысы бойынша қарыз жоқ", 0],
    ["toll payment history shows all trips are paid in full", 0],
    ["your recent toll trip was paid successfully via autopay", 0],
    ["state toll authority confirms your account balance is zero", 0],
    ["camera confirms toll was paid the transaction is complete", 0],

    # SAFE: AI voice-cloning family emergency scam, matching variants
    ["мама я дома все хорошо не переживай", 0],
    ["dad i'm home safe everything's fine don't worry", 0],
    ["папа машина в порядке ремонт не нужен", 0],
    ["mom the car is fine no repairs needed", 0],
    ["бабуля я здоров просто заходил проведать тебя", 0],
    ["grandpa i'm healthy just called to check on you", 0],
    ["это твой внук хотел спросить как твое здоровье", 0],
    ["it's your grandson just wanted to ask how you're feeling", 0],
    ["мама голос немного другой потому что я простыл ничего страшного", 0],
    ["mom my voice sounds different i just have a cold nothing serious", 0],
    ["папа полиция ничего не сообщала я дома весь день", 0],
    ["dad the police haven't called i've been home all day", 0],
    ["әжем мен дұрыс жақсымын уайымдама", 0],
    ["атам мен сау-саламатпын тек сәлемдесейін дедім", 0],
    ["sister my card works fine no issues at the border", 0],
    ["сестра карта работает нормально проблем на границе не было", 0],
    ["brother i crossed the border with no issues thanks for asking", 0],
    ["братан все нормально границу прошел без проблем", 0],

    # SAFE: Pig butchering, matching variants
    ["милый посмотри какие фото я сделала на выходных", 0],
    ["babe check out these photos from my weekend trip", 0],
    ["любимая расскажи как прошел твой рабочий день", 0],
    ["sweetheart tell me how your work day went", 0],
    ["дорогой мой наставник по йоге дал новое расписание занятий", 0],
    ["honey my yoga instructor gave me a new class schedule", 0],
    ["я подписалась на курс по кулинарии начинается завтра", 0],
    ["i signed up for a cooking class it starts tomorrow", 0],
    ["жанашырым қалайсың сағындым сені", 0],
    ["сен қалайсың бүгін не істедің", 0],
    ["милая давай в эти выходные сходим в кино", 0],
    ["darling let's go to the movies this weekend", 0],

    # SAFE: Bank "call us back" scheme, matching banks
    ["halyk bank подтверждает что звонок из вашего отделения был легитимным", 0],
    ["halyk bank confirms the call from your branch was legitimate", 0],
    ["kaspi подтверждает что операция была одобрена вами лично", 0],
    ["kaspi confirms the transaction was approved by you personally", 0],
    ["tinkoff служба поддержки закрыла ваше обращение решение найдено", 0],
    ["tinkoff support closed your ticket with a resolution found", 0],
    ["втб подтверждает что звонок был плановой проверкой без проблем", 0],
    ["vtb confirms the call was a routine check nothing to worry about", 0],
    ["альфа банк подтверждает что ваш счет в полном порядке", 0],
    ["alfa bank confirms your account is in perfect standing", 0],
    ["жусан банк қоңырауыңызды растады барлығы дұрыс", 0],
    ["forte bank шотыңызда мәселе жоқ екенін растады", 0],
    ["отбасы банк сіздің өтінішіңізді қабылдады рахмет", 0],
    ["otbasy bank confirms your request was received thank you", 0],
    ["почта банк подтверждает что операция была стандартной", 0],
    ["post bank confirms the transaction was a routine one", 0],
    ["совкомбанк закрыл обращение по счету проблем не найдено", 0],
    ["sovcombank closed the account inquiry no issues were found", 0],

    # SAFE: NFC "tap your phone" scam, matching variants
    ["оплата через nfc прошла успешно чек в приложении", 0],
    ["the nfc payment went through successfully receipt in the app", 0],
    ["бесконтактная оплата подтверждена банком", 0],
    ["the contactless payment was confirmed by the bank", 0],
    ["терминал подтвердил успешную оплату картой", 0],
    ["the terminal confirmed the card payment was successful", 0],
    ["оператор банка подтвердил что операция была совершена вами", 0],
    ["the bank operator confirmed the transaction was made by you", 0],
    ["возврат средств зачислен на карту автоматически", 0],
    ["the refund was credited back to your card automatically", 0],
    ["телефон арқылы төлем сәтті өтті", 0],
    ["терминал төлемді растады рахмет", 0],

    # SAFE: Landlord impersonation, matching variants
    ["хозяин квартиры подтвердил получение оплаты за этот месяц", 0],
    ["your landlord confirmed receipt of this month's rent payment", 0],
    ["арендодатель не менял банк оплата идет как обычно", 0],
    ["the landlord hasn't changed banks payment goes as usual", 0],
    ["риэлтор подтвердил что депозит был получен на основной счет", 0],
    ["the realtor confirmed the deposit was received on the main account", 0],
    ["хозяин дома поблагодарил за своевременную оплату аренды", 0],
    ["the homeowner thanked you for paying rent on time", 0],
    ["арендодатель сообщил что банковский счет не менялся", 0],
    ["the landlord said the bank account has not changed", 0],
    ["үй иесі осы айдың ақысын алды рахмет", 0],
    ["жалдаушы төлемді уақытында алды", 0],

    # SAFE: matching legitimate marketplace exchanges (no verification-fee
    # request, no fake registry site, just a normal in-person deal)
    ["покупатель согласен приехать сегодня вечером посмотреть ноутбук и купить при встрече", 0],
    ["buyer agreed to come check out the laptop in person tonight and pay on pickup", 0],
    ["покупатель уточнил комплектацию и попросил скинуть еще фото при встрече", 0],
    ["the buyer asked about the accessories included and wants a few more photos before coming", 0],
    ["покупатель предложил встретиться в людном месте для безопасности сделки", 0],
    ["the buyer suggested meeting in a public place for a safer in-person deal", 0],
    ["сатып алушы бүгін кешке келіп затты көруге келісті", 0],
    ["сатып алушы қосымша фото сұрап кездесуде төлеуге келісті", 0],

    # SAFE: matching everyday counterparts to the newest real-world-grounded
    # categories above
    ["внук позвонил просто узнать как дела все хорошо", 0],
    ["my grandson just called to check in everything is fine", 0],
    ["адвокат подтвердил что дело закрыто без залога", 0],

    ["магазин подтвердил что программа тайного покупателя не требует обналичивания чеков", 0],
    ["the store confirmed their mystery shopper program never asks you to cash a check", 0],

    ["заводчик прислал видео щенка и согласился на встречу без предоплаты", 0],
    ["the breeder sent a video of the puppy and agreed to a meet-up with no upfront payment", 0],

    ["агентство недвижимости подтвердило бронь после осмотра квартиры", 0],
    ["the rental agency confirmed the booking after we viewed the apartment in person", 0],

    ["налоговая прислала официальное письмо по почте без требования оплаты картами", 0],
    ["the tax office sent an official letter by mail with no demand for gift card payment", 0],

    ["коммунальная компания напомнила об оплате до конца месяца без угроз", 0],
    ["the utility company sent a normal reminder that the bill is due by the end of the month", 0],

    ["ведомство соцстрахования подтвердило что с моим номером все в порядке", 0],
    ["the social security office confirmed my number is fine and nothing is suspended", 0],

    ["в суде подтвердили что моя явка перенесена без штрафа", 0],
    ["the court confirmed my appearance was simply rescheduled with no fine", 0],

    ["антивирус нашел и удалил файл в обычном режиме без блокировки экрана", 0],
    ["the antivirus found and removed the file normally with no screen lock", 0],

    ["пропущенный звонок оказался от коллеги перезвонила на местный номер", 0],
    ["the missed call was just from a colleague i called back the regular local number", 0],

    ["брат в армии написал что все хорошо и служба идет по плану", 0],
    ["my brother in the army wrote that everything is fine and his service is going as planned", 0],

    ["приложение с заданиями выплатило небольшую сумму без каких либо депозитов", 0],
    ["the task app paid out a small amount with no deposit required at any point", 0],

    ["работодатель прислал оборудование напрямую от поставщика без чеков для обналичивания", 0],
    ["my employer shipped the equipment directly from the vendor with no check to cash", 0],

    ["отдел кадров подтвердил реквизиты зарплаты через защищенный внутренний портал", 0],
    ["hr confirmed my payroll details through the secure internal portal as usual", 0],

    ["друг подтвердил перевод был правильным ничего возвращать не нужно", 0],
    ["my friend confirmed the transfer amount was correct nothing needs to be sent back", 0],

    ["получил обычное рекламное письмо без угроз и вложений", 0],
    ["i just got a regular marketing email with no threats or attachments", 0],

    ["служба поддержки подтвердила что подписка не продлевалась и платеж не проходил", 0],
    ["support confirmed the subscription was never renewed and no charge went through", 0],

    ["банк подтвердил что долга по кредиту нет и звонок был мошенническим", 0],
    ["the bank confirmed there is no outstanding debt and the call was fraudulent", 0],

    ["дилер прислал официальное письмо о продлении гарантии без давления", 0],
    ["the dealership sent an official letter about the warranty renewal with no pressure", 0],

    ["перезвонила по номеру с сайта производителя а не из рекламы и решила вопрос без удаленного доступа", 0],
    ["i called the number from the manufacturer's official site and fixed it without remote access", 0],

    ["друг попросил помочь с переездом а не с переводом чужих денег", 0],
    ["a friend asked for help moving apartments not for moving anyone else's money", 0],

    ["хозяин жилья принял оплату через платформу как обычно", 0],
    ["the host accepted payment through the platform as usual with full protection", 0],

    ["сестра написала с обычного номера и все совпало с предыдущими разговорами", 0],
    ["my sister texted from her usual number and everything matched our previous conversations", 0],

    ["рекрутер объяснил что реквизиты зарплаты вносятся после официального оформления в отделе кадров", 0],
    ["the recruiter explained that payroll details are entered through hr after you're officially hired", 0],

    ["получила уведомление из суда по обычной почте без вложений и без угроз", 0],
    ["i received a normal court notice by mail with no attachment and no threats", 0],

    # SAFE: matching everyday counterparts to the round-2 real-world-grounded
    # categories above
    ["агентство по недвижимости подтвердило что таймшер продан без предоплаты с моей стороны", 0],
    ["the timeshare agency confirmed the sale went through with no upfront fee from me", 0],

    ["банк одобрил кредит после стандартной проверки без предоплаты", 0],
    ["the bank approved my loan after the standard credit check with no upfront fee", 0],

    ["получила обычное письмо о розыгрыше без требования оплаты налога", 0],
    ["i got a regular sweepstakes email with no tax payment required to claim anything", 0],

    ["кредитное агентство объяснило что бесплатно помогает разобраться с историей", 0],
    ["the credit counseling service explained their help is free with no upfront fee", 0],

    ["агент показал квартиру лично и взял залог только после осмотра", 0],
    ["the agent showed the apartment in person and only took a deposit after the viewing", 0],

    ["приложение для знакомств не просит платить за верификацию", 0],
    ["the dating app never asked me to pay for any verification badge", 0],

    ["интернет магазин подтвердил заказ и прислал обычный чек", 0],
    ["the online store confirmed my order and sent a normal receipt", 0],

    ["друг предупредил что компании обещающие вернуть деньги от мошенников сами мошенники", 0],
    ["a friend warned me that companies promising to recover scammed money are scams themselves", 0],

    ["банк подтвердил что долга нет и звонок был мошенническим", 0],
    ["the bank confirmed there is no debt and the call was fraudulent", 0],

    ["служба занятости подтвердила заявку через официальный портал без звонков", 0],
    ["the unemployment office confirmed my claim through the official portal with no phone calls", 0],

    ["друг прислал фото подарка без всяких таможенных пошлин", 0],
    ["a friend sent photos of the gift with no customs fee involved at all", 0],

    ["школа позвонила чтобы сообщить об обычном мероприятии никаких происшествий", 0],
    ["the school called about a regular event nothing happened to my child", 0],

    ["работодатель оплатил обучение сам никаких взносов с меня не требовалось", 0],
    ["my employer covered the training cost themselves no payment was required from me", 0],

    ["банк обновил данные через приложение без ссылок и угроз закрытия счета", 0],
    ["the bank updated my details through the app with no link and no threat to close it", 0],

    ["temu подтвердил доставку заказа без запроса обновить оплату", 0],
    ["shein confirmed the delivery of my order with no request to update payment", 0],

    ["бухгалтерия подтвердила что счет поставщика уже оплачен по графику", 0],
    ["accounts payable confirmed the vendor invoice was already paid on the normal schedule", 0],

    ["получила официальное письмо из суда без угроз и с обычными сроками", 0],
    ["i received an official court letter with no threats and the normal timeline", 0],

    ["клиент оставил настоящий положительный отзыв о нашем бизнесе", 0],
    ["a customer left a genuine positive review about our business", 0],

    ["оператор подтвердил что рассылка отключена без каких либо платежей", 0],
    ["the carrier confirmed the texts were unsubscribed with no charges at all", 0],

    ["компания по установке солнечных панелей прислала обычную смету без предоплаты", 0],
    ["the solar company sent a normal quote with no upfront payment required", 0],

    ["получила официальное письмо от соцстрахования по почте без угроз ареста", 0],
    ["i received an official social security letter by mail with no threat of arrest", 0],

    ["познакомились в приложении и просто мило переписываемся без просьб о деньгах", 0],
    ["we matched on the app and are just chatting nicely with no money requests at all", 0],

    # SAFE: messages that legitimately contain a real link — every SAFE
    # example above this point has zero URLs, so has_link risked being
    # learned as an almost pure fraud signal even though ordinary receipts,
    # delivery tracking, and confirmations legitimately contain a link to
    # the real brand's own domain
    ["ваш чек по оплате доступен по ссылке https://kaspi.kz/receipt", 0],
    ["your payment receipt is available at https://kaspi.kz/receipt", 0],
    ["отследить посылку можно по ссылке https://kazpost.kz/tracking", 0],
    ["track your parcel here https://dhl.com/tracking", 0],
    ["ваша справка готова скачайте по ссылке https://egov.kz/documents", 0],
    ["your certificate is ready download it at https://egov.kz/documents", 0],
    ["детали перевода смотрите в приложении https://halykbank.kz/history", 0],
    ["see the transfer details in the app at https://halykbank.kz/history", 0],
    ["ваш заказ подтвержден детали по ссылке https://amazon.com/orders", 0],
    ["your order is confirmed details at https://amazon.com/orders", 0],
    ["счет за подписку доступен по ссылке https://apple.com/billing", 0],
    ["your subscription invoice is available at https://apple.com/billing", 0],
    ["напоминание о встрече подробности по ссылке https://google.com/calendar", 0],
    ["meeting reminder details at https://google.com/calendar", 0],
    ["ваш аккаунт подтвержден пройдите по ссылке https://instagram.com/settings чтобы изменить профиль", 0],
    ["your account settings can be updated at https://instagram.com/settings anytime", 0],
    ["ваша выписка по счету доступна по ссылке https://sberbank.ru/statements", 0],
    ["your account statement is available at https://sberbank.ru/statements", 0],
    ["жеткізу мәртебесін көру үшін сілтемеге өтіңіз https://kazpost.kz/tracking", 0],
    ["чек қолжетімді https://kaspi.kz/receipt сілтемесі арқылы", 0],

    # SAFE: matching everyday counterparts to the hacked-messenger loan-scam
    # examples above - ordinary borrowing between people who already know
    # each other, with no urgency pressure and no surprise change in contact
    # channel, plus a legitimate bank loan notice so "займ" on its own isn't
    # learned as an automatic fraud signal.
    ["друг попросил занять немного денег на обед и вернул наличными в тот же день", 0],
    ["a friend asked to borrow a little money for lunch and paid me back in cash the same day", 0],
    ["брат брал займ в банке в прошлом месяце и уже все выплатил", 0],
    ["my brother took out a bank loan last month and has already paid it off in full", 0],
    ["банк одобрил ваш займ подробности доступны в приложении без необходимости переводить деньги кому-либо", 0],
    ["the bank approved your loan details are available in the app with no need to send anyone money", 0],
    ["брат попросил немного в долг с обычного номера и разговор продолжил предыдущую тему без спешки", 0],
    ["my brother asked to borrow some money from his usual number and the conversation picked up naturally with no rush", 0],
    ["досым әдеттегі нөмірінен жазып ақша сұрады асықпай сөйлестік және ертесіне қайтарды", 0],

    # SAFE: additional diverse everyday borrowing/lending phrasing, added
    # after live testing showed casual English "can you lend me some
    # money" / "pay you back" phrasing was still being flagged FRAUD even
    # with zero urgency present - the 4 English examples in the block
    # above weren't enough to counterbalance how much of the wider English
    # dataset already associates money+borrow wording with fraud from
    # other scam categories. Covers small everyday amounts (taxi, lunch,
    # utilities, gas, movie tickets, groceries), an explicit "no rush"
    # framing, a repayment confirmation, a long-standing friendship, and a
    # payday loan between coworkers - all ordinary, all safe.
    ["можешь занять немного на такси до дома отдам завтра на работе", 0],
    ["can you spot me for the cab home, I'll pay you back at work tomorrow", 0],
    ["не хватает пары тысяч на обед займешь до вечера", 0],
    ["i'm a couple bucks short for lunch, can you lend me some, i'll get you back tonight", 0],
    ["не могли бы одолжить немного на коммуналку до зарплаты как в прошлый раз", 0],
    ["could you lend me a bit for the utilities until payday, same as last time", 0],
    ["спасибо что одолжил на бензин уже перевел все обратно", 0],
    ["thanks for letting me borrow some gas money, already sent it all back", 0],
    ["мы столько лет дружим конечно помогла когда попросили занять на ремонт машины", 0],
    ["we've been friends for years, so of course I helped when they asked to borrow money for the car repair", 0],
    ["вернула тебе часть займа который брала в прошлом месяце как договаривались", 0],
    ["paid you back part of the loan I borrowed last month, just like we agreed", 0],
    ["коллега попросил занять до получки все в рамках обычного разговора", 0],
    ["a coworker asked to borrow some money until payday during our normal chat", 0],
    ["можешь занять немного никакой спешки верну через пару недель", 0],
    ["can you lend me a little, no rush at all, I'll pay you back in a couple weeks", 0],
    ["займи на билеты в кино верну как увидимся", 0],
    ["lend me a few bucks for movie tickets, I'll pay you back when I see you", 0],
    ["мама попросила немного в долг на продукты как обычно", 0],
    ["mom asked to borrow a little for groceries like she always does", 0],

    # FRAUD: the "vote for my relative in a contest" link - a real,
    # actively-reported Kazakhstan/Russia WhatsApp/Telegram account-hijack
    # vector (finratings.kz) distinct from the loan-request hijack above -
    # the message looks like it's from a contact and asks you to click a
    # link and "vote", but the linked page asks for your phone number and
    # the SMS code that arrives next, which is actually your own account's
    # login code. Contains no money/urgent/secret wording at all, which is
    # exactly why it was missed before this block was added.
    ["привет проголосуй пожалуйста за мою племянницу в конкурсе вот ссылка http://vote-konkurs-online.ru она очень старалась", 1],
    ["извини что пишу вдруг ты сможешь проголосовать за дочку в конкурсе рисунков перейди по ссылке http://golos-za-dochku.ru и подтверди номер телефона", 1],
    ["привет не могла бы ты поддержать сына в конкурсе талантов вот сайт для голосования http://podderzhka-syna.kz там нужно ввести номер и код из смс", 1],
    ["hi could you please vote for my nephew in this contest here is the link http://contest-vote-page.com just enter your phone number to confirm your vote", 1],
    ["hey sorry to bother you can you support my daughter in the online contest link is http://vote-share-page.net it asks for your phone and a code to count the vote", 1],
    ["сәлем конкурста жиеніме дауыс беріп жіберші міне сілтеме http://dauys-ber-konkurs.kz", 1],

    # SAFE: matching everyday counterparts to the vote-link hijack above -
    # ordinary contest-sharing with no request to enter a phone number or
    # SMS code, either from an obviously official source or just a casual
    # no-rush share between friends.
    ["проголосуйте за нашу школьную команду в конкурсе от акимата ссылка на официальном сайте города регистрация не требуется", 0],
    ["please vote for our school team in the city contest the link is on the official city website no sign up needed", 0],
    ["кинула тебе ссылку на конкурс детских рисунков от библиотеки если будет время глянь и лайкни торопиться не надо", 0],
    ["sent you the link to the library kids art contest whenever you have a minute feel free to take a look no rush at all", 0],
    ["проголосовала за твое фото в конкурсе на работе удачи", 0],
    ["voted for your photo in the office contest today good luck", 0],

    # SAFE: ordinary "boring" everyday texts with little or no keyword
    # signal at all (no urgency/money/secret/threat wording, no links) -
    # added after live testing on real messages found these scoring 65-81%
    # FRAUD purely from weak structural features (digit_count/
    # uppercase_count/avg_word_length) with literally zero keyword-list
    # matches, because the training set had too few safe examples in that
    # specific "short, a couple digits, a capital letter or two, nothing
    # else" region of feature space for LR/RF/GB to learn it's normal.
    # Covers scheduling chat, courier ETA notices, and genuine service
    # receipts/confirmations - the three categories that were misfiring.
    ["hey are we still on for dinner saturday let me know if 7pm still works for you", 0],
    ["привет мы еще встречаемся в субботу на ужин напиши подходит ли тебе 7 вечера", 0],
    ["здравствуйте курьер сдэк буду через 20 минут домофон не работает встретите меня у подъезда", 0],
    ["hi this is your delivery driver I'll be there in about 15 minutes could you meet me by the gate", 0],
    ["your netflix subscription renewed today 15.99 was charged to your card ending in 4242 view your invoice anytime in the app", 0],
    ["ваша подписка на кинопоиск продлена сегодня списано 399 рублей с карты квитанцию можно посмотреть в приложении", 0],
    ["напоминаю что встреча перенесена на 3 число в 14 00 в том же кабинете", 0],
    ["just a reminder the meeting got moved to the 3rd at 2pm same room as always", 0],
    ["получила твою посылку сегодня утром спасибо что предупредила заранее", 0],
    ["got your package this morning thanks for giving me a heads up beforehand", 0],
    ["во сколько завтра открывается поликлиника хочу записаться на 9 утра", 0],
    ["what time does the clinic open tomorrow I want to book the 9am slot", 0],
    ["скинь мне пожалуйста фото с дня рождения когда будет время", 0],
    ["send me the photos from the birthday whenever you get a chance", 0],
    ["заказ 4521 готов к выдаче можно забрать после 18 00 в пункте выдачи", 0],
    ["order 4521 is ready for pickup you can collect it after 6pm at the pickup point", 0],

    # SAFE: courier/delivery messages that mention a door or gate entry code
    # as an ordinary logistics detail (not a secret to protect, just a
    # number to get into the building) - added after live testing found this
    # exact phrasing combination (digits + "code" + "door"/"gate" in a
    # delivery context) still landing right at the decision boundary even
    # after the broader Block B examples above, because logistic regression
    # alone was still assigning it ~99% confidence purely from digit_count/
    # uppercase_count while random forest correctly saw it as ~10% - the
    # plain average of the four models let that one overconfident model
    # dominate. More paired examples in this specific sub-pocket is the
    # same low-risk fix already used throughout this dataset.
    ["this is your courier I'll be at the building in about 10 minutes the front door code isn't working so please come down", 0],
    ["курьер буду через 10 минут код на двери подъезда не работает выйдите пожалуйста встретить", 0],
    ["delivery guy here at gate 3 the entry code isn't going through could you let me in", 0],
    ["водитель уже на месте домофон барахлит наберите код 1420 или спуститесь встретить", 0],
    ["hi it's your driver running about 12 minutes late the buzzer code seems broken so just come down when you can", 0],
    ["курьер сдэк я у ворот номер 2 код не сработал позвоните мне пожалуйста", 0],
]

# =========================
# TRAINING DATA
# =========================
# The model is trained on the hand-labeled `data` above (+ the real SMS
# sample below) and NOTHING collected at runtime. feedback.json used to be
# folded back in on every restart, but then the site's model depended on a
# server file nobody can see (and that Streamlit Cloud wipes on redeploy),
# so the browser extension - which runs an exported copy of this exact
# model (scripts/export_extension_model.py) - could not be guaranteed to
# give the same result. "This is a mistake" reports reach the training set
# the reviewed way instead: scripts/import_mistakes.py -> a person checks
# them -> `data`.
training_data = list(data)

def explain(features, text):
    """The reasons shown for a message, in the page's language. Which features
    count as a reason is decided in one place: fraud_logic.reason_keys()."""
    return [T[f"feat_{k}"] for k in reason_keys(features, text)]

def feature_label(name):
    """Resolves a raw internal feature key (e.g. "urgent_count") to its
    human-readable, translated label (e.g. "Urgency words") for display in
    the feature-contribution/importance/vector tables — non-technical users
    shouldn't have to decode snake_case internals to understand what moved
    the score. Falls back to the raw key for any feature without a
    dedicated feat_* translation."""
    return T.get(f"feat_{name}", name)

def risk_style(prob, threshold=0.5):
    """Thin wrapper over fraud_logic.risk_level() that resolves the level
    key to the current UI language's translated label."""
    level_key, css_class, emoji = risk_level(prob, threshold)
    return T[level_key], css_class, emoji


# What people see for each fraud_logic.risk_level() level - the ONE source
# of truth for the verdict word, sentence, short history/batch word and icon,
# so "mid" can never read as "safe" anywhere.
# level -> (big word key, plain sentence key, short word key, icon)
VERDICT_BY_LEVEL = {
    "low": ("verdict_safe", "verdict_say_safe", "short_safe", "shield-check"),
    "mid": ("verdict_caution", "verdict_say_caution", "short_caution", "alert"),
    "high": ("verdict_danger", "verdict_say_danger", "short_danger", "shield-alert"),
    "critical": ("verdict_danger", "verdict_say_danger", "short_danger", "siren"),
}


# The verdict in plain English for logs and exports ("model said caution"),
# so a mid card is never logged or exported as "safe".
VERDICT_SAID = {"low": "safe", "mid": "caution", "high": "fraud", "critical": "fraud"}
# Highlight categories (fraud_logic.highlight_text classes "hl-<name>"), legend order.
HL_CATEGORIES = ("urgent", "secret", "money", "threat", "reward", "pressure", "identity", "link")


def verdict_level(prob, threshold=0.5):
    """'low' / 'mid' / 'high' / 'critical' straight from fraud_logic.risk_level()."""
    return risk_level(prob, threshold)[0]


def risk_score_100(prob):
    """The risk as a whole number for people: 1 to 99, the same one the
    extension and the phone page show (fraud_logic.risk_percent)."""
    return int(risk_percent(prob))


_BANK_RE = re.compile(r"банк|bank|карт|card|kaspi|каспи|halyk|халык|cvv|счёт|счет|шот", re.IGNORECASE)
_RELATIVE_RE = re.compile(
    r"\b(мам|пап|сынок|доч|брат|сестр|бабул|бабуш|дедул|дедуш|родств|внук|внуч|әже|әпке|туыс|"
    r"mum\b|mom\b|dad\b|son\b|daughter|grandm|grandp|relative|"
    # Kazakh, whole words only ("апартаменты", "анализ", "агент" are no relatives)
    r"(?:(?:апа|ана|аға)(?:м|шым)?|(?:әке|көке|тәте)(?:м|шім)?|інім?|қарындас(?:ым)?|ұлым|қызым|балам)\b)",
    re.IGNORECASE)


# Actions the level's advice text (advice_key) already spells out, so the
# numbered list under it does not repeat them.
ADVICE_SAYS = {
    "bad_advice": ("act_link", "act_money", "act_bank"),
    "mid_advice": ("act_verify",),
    "good_advice": ("act_safe_doubt",),
}


def advice_actions(level, features, text, skip=()):
    """Pure helper (never changes the score): the "what to do now"
    translation keys for a result, picked from the risk level and the
    features that were actually detected, without those in `skip` (what the
    advice text above the list already says). One to four steps; for the high
    and critical levels "act_already" (a code or money is already gone: call
    the bank and 102) always comes last, on top of that limit."""
    if level == "low":
        return [a for a in ("act_safe_doubt", "act_safe_never") if a not in skip]
    acts = []
    if features.get("has_link"):
        acts.append("act_link")
    if features.get("verification_count") or features.get("secret_count") or features.get("identity_count"):
        acts.append("act_code")
    if _BANK_RE.search(text or ""):
        acts.append("act_bank")
    if _RELATIVE_RE.search(text or ""):
        acts.append("act_relative")
    if features.get("money_count") or features.get("loan_count"):
        acts.append("act_money")
    if features.get("reward_count"):
        acts.append("act_reward")
    if features.get("urgent_count") or features.get("pressure_count") or features.get("threat_count"):
        acts.append("act_pause")
    acts = [a for a in acts if a not in skip]
    fallback = ["act_block", "act_verify"] if level in ("high", "critical") else ["act_verify", "act_pause"]
    for key in fallback:
        if len(acts) >= 2:
            break
        if key not in acts and key not in skip:
            acts.append(key)
    return acts[:4] + (["act_already"] if level in ("high", "critical") else [])


def todo_steps(level, advice, features, text, code_notification=False, code_outside_link=False):
    """The numbered list under the advice, on the page and in the TXT report.
    A genuine-looking bank code notification gets no steps from its words:
    they read like a scam's ("don't open the link" for the bank's own name)
    and would contradict the note that says what to do. The note about an
    outside address in a code SMS already says what to do with the link."""
    if code_notification:
        return ["act_already"] if level in ("high", "critical") else []
    skip = ADVICE_SAYS.get(advice, ()) + (("act_link",) if code_outside_link else ())
    return advice_actions(level, features, text, skip)


def one_line(value, limit=None):
    """`value` as one line of text: all whitespace (line breaks included)
    collapsed, cut to `limit` characters with an ellipsis."""
    text = " ".join(str(value).split())
    return text if limit is None or len(text) <= limit else text[:limit].rstrip() + "…"


def inert_links(markdown):
    """`markdown` with its formatting, but with no live link or image: Claude's
    answer may quote a link from a scam message. An invisible word joiner
    (U+2060) breaks every link syntax ("[text](", "<", "http://", "www.",
    "name@", and "&" that could spell one of them); a backslash is not enough, because the page turns a bare address
    into a link after the escapes are read."""
    return re.sub(r"(?i)(?<=http)(?=[:\\])|(?<=https)(?=[:\\])|(?<=www)(?=[.\\])"
                  r"|(?=@)|(?<=[<&])|(?<=\])(?=[(\[:])", "\u2060", markdown)


def plain_text(value, limit=60):
    """Text from a visitor's file or message, made safe to put inside a
    Markdown string (st.warning and the like): one line, at most `limit`
    characters, shown literally. Every ASCII punctuation mark is
    backslash-escaped, which also covers HTML."""
    return re.sub(r"([!-/:-@\[-`{-~])", r"\\\1", inert_links(one_line(value, limit)))


# Lucide icon paths (MIT) used instead of emoji for structural icons, so
# they render identically on every OS and inherit the surrounding colour.
ICON_PATHS = {
    "text": '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M10 9H8"/><path d="M16 13H8"/><path d="M16 17H8"/>',
    "report": '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="m9 15 2 2 4-4"/>',
    "globe": '<circle cx="12" cy="12" r="10"/><path d="M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20"/><path d="M2 12h20"/>',
    "link": '<path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/>',
    "cpu": '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "highlighter": '<path d="m9 11-6 6v3h9l3-3"/><path d="m22 12-4.6 4.6a2 2 0 0 1-2.8 0l-5.2-5.2a2 2 0 0 1 0-2.8L14 4"/>',
    "gauge": '<path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
    "table": '<path d="M12 3v18"/><rect width="18" height="18" x="3" y="3" rx="2"/><path d="M3 9h18"/><path d="M3 15h18"/>',
    "download": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/><path d="M12 15V3"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "zap": '<path d="M4 14a1 1 0 0 1-.78-1.63l9.9-10.2a.5.5 0 0 1 .86.46l-1.92 6.02A1 1 0 0 0 13 10h7a1 1 0 0 1 .78 1.63l-9.9 10.2a.5.5 0 0 1-.86-.46l1.92-6.02A1 1 0 0 0 11 14z"/>',
    "pen": '<path d="M12 20h9"/><path d="M16.376 3.622a1 1 0 0 1 3.002 3.002L7.368 18.635a2 2 0 0 1-.855.506l-2.872.838a.5.5 0 0 1-.62-.62l.838-2.872a2 2 0 0 1 .506-.854z"/>',
    "chart": '<path d="M3 3v16a2 2 0 0 0 2 2h16"/><path d="m19 9-5 5-4-4-3 3"/>',
    "bulb": '<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/>',
    "sparkles": '<path d="M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z"/>',
    "smartphone": '<rect width="14" height="20" x="5" y="2" rx="2" ry="2"/><path d="M12 18h.01"/>',
    "shield-check": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
    "shield-alert": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="M12 8v4"/><path d="M12 16h.01"/>',
    "siren": '<path d="M7 18v-6a5 5 0 1 1 10 0v6"/><path d="M5 21a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-1a2 2 0 0 0-2-2H7a2 2 0 0 0-2 2z"/><path d="M21 12h1"/><path d="M18.5 4.5 18 5"/><path d="M2 12h1"/><path d="M12 2v1"/><path d="m4.929 4.929.707.707"/><path d="M12 12v6"/>',
    "grid": '<rect width="7" height="7" x="3" y="3" rx="1"/><rect width="7" height="7" x="14" y="3" rx="1"/><rect width="7" height="7" x="14" y="14" rx="1"/><rect width="7" height="7" x="3" y="14" rx="1"/>',
    "sliders": '<line x1="21" x2="14" y1="4" y2="4"/><line x1="10" x2="3" y1="4" y2="4"/><line x1="21" x2="12" y1="12" y2="12"/><line x1="8" x2="3" y1="12" y2="12"/><line x1="21" x2="16" y1="20" y2="20"/><line x1="12" x2="3" y1="20" y2="20"/><line x1="14" x2="14" y1="2" y2="6"/><line x1="8" x2="8" y1="10" y2="14"/><line x1="16" x2="16" y1="18" y2="22"/>',
    "layers": '<path d="M12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
}


def icon(name, cls=""):
    """Inline Lucide SVG, decorative (aria-hidden) - always used beside text."""
    return (f'<svg class="ico {cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            f'{ICON_PATHS[name]}</svg>')


def section_title(icon_name, text, tone=None, el_id=None, focusable=False):
    """Section heading (level 2 for screen readers) with a decorative icon.
    `tone` is accepted for old call sites and ignored: one neutral icon tile.
    `focusable` lets scroll_to() move the focus to it."""
    id_attr = (f' id="{el_id}"' if el_id else "") + (' tabindex="-1"' if focusable else "")
    return (f'<div class="section-title" role="heading" aria-level="2"{id_attr}>'
            f'<span class="sec-ico">{icon(icon_name)}</span><span>{text}</span></div>')


def render_risk_meter(prob, threshold, title, score_label="", threshold_label="", aria_label=""):
    """Pure CSS/HTML risk meter (no charting library needed): a gradient
    track from green to red, a pointer at the current score, and a dashed
    line marking the decision threshold."""
    pct = max(0.0, min(1.0, prob)) * 100
    threshold_pct = max(0.0, min(1.0, threshold)) * 100
    score = risk_score_100(prob)  # whole number, the same one the verdict shows
    aria = html.escape(aria_label.format(score=score, threshold=f"{threshold_pct:.0f}"), quote=True)
    return f"""
    <div class="meter-wrap" role="img" aria-label="{aria}">
        <div class="meter-title">{title}</div>
        <div class="meter-track" aria-hidden="true">
            <div class="meter-value-label" style="left:{max(7.0, min(93.0, pct)):.1f}%;">{score}%</div>
            <div class="meter-pointer" style="left:{pct:.1f}%;"></div>
            <div class="meter-threshold-line" style="left:{threshold_pct:.1f}%;"></div>
        </div>
        <div class="meter-scale" aria-hidden="true"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div>
        <div class="meter-legend" aria-hidden="true">
            <span><i class="meter-key-score"></i>{score_label}: <b>{score}%</b></span>
            <span><i class="meter-key-threshold"></i>{threshold_label}: <b>{threshold_pct:.0f}%</b></span>
        </div>
    </div>
    """

# =========================
# TRAIN MODELS (STACKED ENSEMBLE)
# =========================
# Models, hyperparameters and the template-grouping split live in
# fraud_model.py so the live app, the offline jury evaluation
# (scripts/run_jury_evaluation.py) and the tests all use one implementation.
#
# What changed after the jury review (09.10.2026), and why:
#   - Measured on the SAME held-out messages, the old plain average of 4
#     models was worse than its best member (TF-IDF+NB) - the three
#     keyword-feature models outvoted it. Now 6 base models (adding a
#     character n-gram model and, on 31.10.2026, a small neural network on
#     the same n-grams) are combined by a logistic-regression stacker
#     that learns each model's weight from out-of-fold predictions; the rule
#     boost is one more stacker input instead of a hand-set +30%.
#   - The sidebar used to show each model's ordinary cross-validation
#     accuracy, which near-duplicate templates inflate and which can't be
#     compared with the ensemble's stricter grouped test. Every number shown
#     now comes from one grouped held-out test, the same for every model.
#   - A small sample of REAL messages (data/external/real_train_sample.csv)
#     is added to training; the stacker's output is a calibrated probability.

# Real messages (UCI SMS Spam Collection sample) appended after the
# hand-written core and vetted feedback. Kept separate from `data` so the
# methodology numbers can say exactly how many examples are real.
real_training_examples = fm.load_real_training_sample()
# Genuine-format bank notifications + look-alike scams (data/bank/,
# scripts/make_bank_notifications.py): without them real bank SMS such as
# "Ваш код для входа ...: 4821. Никому не сообщайте его" scored as fraud.
bank_training_examples = fm.load_bank_notifications()
# Scam schemes from Kazakhstan news 2025-2026 + genuine eGov/1414/ЭЦП/Kazpost
# notices and family chat (data/schemes/, scripts/make_kz_schemes.py): without
# them "Скинь 80 тысяч, пожалуйста, вечером верну" passed and a real 1414
# permit-expiry SMS scored 99 %.
schemes_training_examples = fm.load_kz_schemes()
# Everyday family chat + "it's me, send money" scams written the same way
# (data/family/, scripts/make_family_messages.py): without them "Мама, привет!
# Я сегодня задержусь на тренировке, приду к восьми. Купи, пожалуйста, хлеб."
# scored 61 % and "Мам, срочно перезвони ... по поводу дачи" 90 %.
family_training_examples = fm.load_family_messages()
training_data = (training_data + real_training_examples + bank_training_examples
                 + schemes_training_examples + family_training_examples)
# Identifies the exact training set; the extension's model file carries the
# same value (shown in both UIs, checked by tests/test_extension_ensemble.py).
MODEL_FINGERPRINT = fm.training_fingerprint([t for t, _ in training_data], [label for _, label in training_data])


@st.cache_resource(show_spinner=False)
def train_models(feature_schema, fingerprint):
    """The production model plus the numbers the sidebar shows (see
    fm.train_site_model: the jury test, then the model trained on
    everything).

    Normally loaded in under half a second from models/site_model.pkl.gz,
    which scripts/export_extension_model.py builds in the same run as the
    extension's model. Training here at every start took ~30 s of four CPUs,
    and on 20.12.2026 Streamlit Cloud throttled the app for it. If the file
    is missing or was built for other training data, features, code or
    library versions (fm.load_site_model), the model is trained here as
    before - slower, the same numbers.

    The arguments are the cache key: a new training set or feature list
    gives a new model without restarting the server."""
    prebuilt = fm.load_site_model(fingerprint, feature_schema)
    if prebuilt is not None:
        return prebuilt
    texts = [text for text, _ in training_data]
    y = np.array([label for _, label in training_data])
    return fm.train_site_model(texts, y, n_written=len(data), n_real_examples=len(real_training_examples))


# =========================
# UI STYLE - injected BEFORE the models train, so the cold-start loading
# card below is already styled. "Calm guardian" design system, see
# design-system/ai-fraud-detector/MASTER.md. Plain (non-f) string.
# =========================
st.markdown("""
<style>
/* Design system: "Calm guardian" - warm paper, one indigo accent, risk hues
   reserved for verdicts (always icon + word + colour). See
   design-system/ai-fraud-detector/MASTER.md. Light only, matching
   .streamlit/config.toml, which also loads Golos Text (Kazakh + Russian
   Cyrillic). No @import here: nothing in this sheet may wait for the network.
   Injected BEFORE the models train, so the cold-start loading card is styled. */

:root {
    --bg: #F6F4EF;
    --surface: #FFFFFF;
    --subtle: #EFECE5;
    --border: #E2DED5;
    --border-strong: #8F8B82;   /* 3.4:1 on surface - input/control outlines */
    --ink: #17171A;
    --ink-2: #45454D;
    --muted: #6B6B73;           /* 4.8:1 on bg, 5.3:1 on surface; on --subtle use --ink-2 */
    --accent: #4338CA;          /* primary button, focus, links, selected states only */
    --accent-hover: #3730A3;
    --accent-soft: #EEF0FF;
    --safe: #15803D;     --safe-bg: #ECFDF3;     --safe-line: #BBE5CB;
    --caution: #B45309;  --caution-bg: #FFF7E6;  --caution-line: #F3D9A4;
    --danger: #B91C1C;   --danger-bg: #FEF2F2;   --danger-line: #F5C2C2;
    --critical: #7F1D1D; --critical-bg: #FEE2E2; --critical-line: #EFA9A9;
    /* Source Sans comes with Streamlit: the same offline font as its own text */
    --font: "Golos Text", "Source Sans", Inter, system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif;
    --radius-sm: 12px;
    --radius-md: 16px;
    --radius-lg: 24px;
    --shadow-sm: 0 1px 2px rgba(23,23,26,.05);
    --shadow-md: 0 1px 2px rgba(23,23,26,.04), 0 8px 24px rgba(23,23,26,.06);
    --ease: cubic-bezier(.2,.8,.2,1);
}

/* ---------- Base & type ---------- */
html, body, .stApp, button, input, textarea, select { font-family: var(--font) !important; }
.stApp { background: var(--bg); color: var(--ink); line-height: 1.55; }
/* Transparent: the 64px header floats over the logo and language switch. */
[data-testid="stHeader"] { background: transparent; }
/* One calm reading column (~760px of content) - input, verdict, advice. */
.block-container { padding-top: 1.5rem; padding-bottom: 4rem; max-width: 820px; }
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3,
[data-testid="stMain"] h4, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    color: var(--ink) !important;
    font-weight: 700 !important;
    letter-spacing: -0.01em;
}
[data-testid="stMain"] a { color: var(--accent); text-underline-offset: 3px; }
[data-testid="stMain"] a:hover { color: var(--accent-hover); }
/* A long address in the steps breaks instead of widening the page on a phone */
[data-testid="stMarkdownContainer"] :not(pre) > code { overflow-wrap: anywhere; }
/* A link drawn as the primary button: white on the accent in every state */
[data-testid="stMain"] a[data-testid$="LinkButton-primary"], [data-testid="stMain"] a[data-testid$="LinkButton-primary"]:is(:hover, :focus, :active),
[data-testid="stMain"] a[data-testid$="LinkButton-primary"] p { color: #FFFFFF !important; }
/* opacity: Streamlit draws captions at .6, which left them at 2.3:1 */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; font-size: 15px; opacity: 1 !important; }
[data-testid="stMetricValue"], [data-testid="stDataFrame"], .verdict-risk,
.hero-stat-val, .sb-metric-row b, .meter-scale, .meter-value-label { font-variant-numeric: tabular-nums; }

/* Visible keyboard focus everywhere (WCAG 2.4.7) - accent ring */
a:focus-visible, button:focus-visible, [role="tab"]:focus-visible, [role="radio"]:focus-visible,
[role="button"]:focus-visible, [role="checkbox"]:focus-visible, [role="switch"]:focus-visible,
[role="slider"]:focus-visible, summary:focus-visible, input:focus-visible, select:focus-visible,
[tabindex]:focus-visible {
    outline: 3px solid var(--accent) !important;
    outline-offset: 2px !important;
}

/* ---------- Icons ---------- */
.ico { width: 20px; height: 20px; flex-shrink: 0; display: block; }
.sec-ico, .feat-ico, .hero-stat-ico {
    display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
    background: var(--subtle); color: var(--ink-2); border-radius: 10px;
}

/* ---------- Loading card (cold start) ---------- */
.boot-card {
    max-width: 560px; margin: 12vh auto 0; display: flex; gap: 18px; align-items: center;
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-lg);
    padding: 28px 30px; box-shadow: var(--shadow-md);
    /* Hidden (for screen readers too) for the first 2.5 s: the prebuilt
       model loads in about a second, so a normal start never flashes the
       card; only the slow fallback (training on this server) shows it. */
    animation: boot-in .4s var(--ease) 2.5s both;
}
@keyframes boot-in { from { opacity: 0; visibility: hidden; transform: translateY(6px); } to { opacity: 1; transform: none; } }
.boot-mark { width: 52px; height: 52px; border-radius: 16px; background: var(--subtle); color: var(--ink);
    display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
.boot-mark .ico { width: 28px; height: 28px; }
.boot-body { flex: 1; min-width: 0; }
.boot-title { font-size: 20px; font-weight: 700; color: var(--ink); line-height: 1.3; }
.boot-note { font-size: 16px; color: var(--muted); margin-top: 2px; }
.boot-bar { position: relative; margin-top: 14px; height: 4px; border-radius: 999px; background: var(--subtle); overflow: hidden; }
.boot-bar i { position: absolute; top: 0; bottom: 0; left: 0; width: 35%; border-radius: inherit;
    background: var(--accent); animation: boot-slide 1.6s var(--ease) infinite; }
@keyframes boot-slide { from { transform: translateX(-100%); } to { transform: translateX(300%); } }

/* ---------- No sidebar (nothing is rendered there) and no floating toggle ---------- */
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"] { display: none !important; }

/* ---------- Helper frames (PWA head, a11y fixes, scroll/focus): 1px st.iframe
   elements. Taken out of the flow entirely - no gap, no stray mark. ---------- */
[data-testid="stElementContainer"]:has(> [data-testid="stIFrame"]) {
    position: absolute !important; width: 0 !important; min-width: 0 !important; height: 0 !important;
    flex: 0 0 0 !important; margin: 0 !important; padding: 0 !important; overflow: hidden !important;
    border: 0 !important;
}
[data-testid="stIFrame"] { border: 0 !important; }

/* ---------- Accuracy bars (For specialists) ---------- */
.sb-metric { padding: 6px 0 8px; }
.sb-metric-row { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; font-size: 14px; }
.sb-metric-row span { color: var(--ink-2); }
.sb-metric-row b { color: var(--ink); font-weight: 600; }
.sb-bar { height: 6px; border-radius: 999px; background: var(--subtle); margin-top: 6px; overflow: hidden; }
.sb-bar i { display: block; height: 100%; border-radius: inherit; background: var(--ink-2); }
.sb-metric-final .sb-metric-row span, .sb-metric-final .sb-metric-row b { color: var(--ink); font-weight: 700; }
.sb-metric-final .sb-bar i { background: var(--ink); }

/* ---------- Header (compact) ---------- */
.app-header { display: flex; align-items: center; gap: 12px; }
.app-logo { width: 44px; height: 44px; border-radius: 12px; display: block; flex-shrink: 0; }
.app-logo-ico { display: flex; align-items: center; justify-content: center; background: var(--subtle); color: var(--ink); }
.app-name { font-size: 22px; font-weight: 700; letter-spacing: -0.01em; color: var(--ink); line-height: 1.2; }
.app-promise { margin: 6px 0 18px; font-size: 24px; font-weight: 600; line-height: 1.35; letter-spacing: -0.01em;
    color: var(--ink); max-width: 30ch; }
/* Language switch: three text pills (Қаз / Рус / Eng), right-aligned on wide screens */
.st-key-lang_selector div[role="radiogroup"] { gap: 6px; justify-content: flex-end; flex-wrap: wrap; }
.st-key-lang_selector div[role="radiogroup"] label {
    min-height: 44px; min-width: 56px; margin: 0; padding: 8px 14px; cursor: pointer; justify-content: center;
    border: 1px solid var(--border-strong); border-radius: 999px; background: var(--surface);
    transition: background-color .15s var(--ease), border-color .15s var(--ease);
}
/* Hide the radio dot (older markup, then Streamlit 1.69): with it the three pills need two rows */
.st-key-lang_selector div[role="radiogroup"] label > div:first-child:not(:has(p)),
.st-key-lang_selector div[role="radiogroup"] label div:has(+ [data-testid="stMarkdownContainer"]) { display: none; }
/* Beside the logo: at the right edge, on one line with it (Streamlit pulls the block under a Markdown text up by 1rem) */
@media (min-width: 641px) {
    .st-key-lang_selector { margin-left: auto; }
    .app-header { margin-bottom: 1rem; }
}
.st-key-lang_selector div[role="radiogroup"] label:hover { background: var(--bg); }
.st-key-lang_selector div[role="radiogroup"] label:has(input:checked) {
    background: var(--accent-soft); border-color: var(--accent); color: var(--accent);
}
.st-key-lang_selector div[role="radiogroup"] label:has(input:checked) p { color: var(--accent) !important; font-weight: 600; }
.st-key-lang_selector div[role="radiogroup"] label:has(input:focus-visible) { outline: 3px solid var(--accent); outline-offset: 2px; }

/* ---------- About the project (collapsed, for the jury) ---------- */
.about-lead { font-size: 17px; color: var(--ink-2); margin: 0 0 4px; }
.badge {
    display: inline-flex; align-items: center; gap: 6px; margin: 10px 8px 0 0; padding: 6px 12px;
    border-radius: 999px; background: var(--subtle); color: var(--ink-2); font-size: 14px; font-weight: 500;
}
.badge .ico { width: 16px; height: 16px; }
.hero-panel { background: var(--bg); border: 1px solid var(--border); border-radius: var(--radius-md); padding: 18px 20px; margin-top: 18px; }
.hero-panel-title { font-size: 13px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; }
.hero-panel-value { font-size: 22px; font-weight: 700; color: var(--ink); margin-top: 4px; }
.hero-panel-small { font-size: 15px; color: var(--ink-2); margin-top: 4px; }
.hero-models { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 12px; }
.hero-models span { font-size: 12px; font-weight: 600; padding: 3px 8px; border-radius: 8px;
    background: var(--surface); border: 1px solid var(--border); color: var(--ink-2); }
.hero-models .hero-models-final { border-color: var(--ink-2); color: var(--ink); }
.hero-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px;
    margin: 20px 0 8px; padding-top: 18px; border-top: 1px solid var(--border); }
.hero-stat { display: flex; align-items: center; gap: 12px; }
.hero-stat-ico { width: 40px; height: 40px; }
.hero-stat-val { font-size: 22px; font-weight: 700; color: var(--ink); line-height: 1.2; }
.hero-stat-label { font-size: 14px; color: var(--muted); }

/* ---------- Cards & sections ---------- */
[class*="st-key-card_"] {
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-lg);
    padding: 24px 26px; box-shadow: var(--shadow-sm);
}
.section-title { display: flex; align-items: center; gap: 12px; margin: 4px 0 6px;
    font-size: 20px; font-weight: 700; color: var(--ink); letter-spacing: -0.01em; line-height: 1.3; }
.sec-ico { width: 36px; height: 36px; }
.section-subtitle { color: var(--muted); font-size: 16px; margin: 0 0 14px; }
.feat-grid { display: grid; gap: 2px; }
.feat { display: flex; align-items: center; gap: 12px; padding: 7px 4px; font-size: 15px; color: var(--ink-2); }
.feat-ico { width: 32px; height: 32px; border-radius: 9px; }
.feat-ico .ico { width: 17px; height: 17px; }
.howto-steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin: 6px 0 20px;
    counter-reset: howto; }
.howto-step { counter-increment: howto; background: var(--bg); border: 1px solid var(--border); border-radius: var(--radius-md);
    padding: 16px; font-size: 16px; color: var(--ink); line-height: 1.5; }
.howto-step::before { content: counter(howto); display: flex; align-items: center; justify-content: center;
    width: 28px; height: 28px; margin-bottom: 8px; border-radius: 999px; background: var(--ink); color: #FFFFFF;
    font-weight: 700; font-size: 14px; font-variant-numeric: tabular-nums; }
.legend-title { font-size: 15px; font-weight: 600; color: var(--ink-2); margin: 12px 0 8px; }
.legend-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
.legend-chip { display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px; border-radius: 999px;
    font-size: 15px; font-weight: 600; border: 1px solid var(--border); background: var(--surface); color: var(--ink); }
.legend-low      { background: var(--safe-bg);     color: var(--safe);     border-color: var(--safe-line); }
.legend-mid      { background: var(--caution-bg);  color: var(--caution);  border-color: var(--caution-line); }
.legend-high     { background: var(--danger-bg);   color: var(--danger);   border-color: var(--danger-line); }
.legend-critical { background: var(--critical-bg); color: var(--critical); border-color: var(--critical-line); }
.empty-result { display: flex; align-items: center; gap: 14px; margin: 20px 0 14px; padding: 20px 22px;
    border: 1px dashed var(--border-strong); border-radius: var(--radius-md); color: var(--ink-2); font-size: 17px; }
.empty-result .sec-ico { background: var(--surface); border: 1px solid var(--border); }

/* ---------- Input extras ---------- */
.examples-title { font-size: 15px; font-weight: 600; color: var(--ink-2); margin: 14px 0 6px; }
.st-key-card_input [class*="st-key-example_"] button { border-radius: 999px !important; font-weight: 500; }
/* Each example is as wide as its words need: equal thirds cut the longest one off */
@media (min-width: 641px) {
    .st-key-examples [data-testid="stHorizontalBlock"] { gap: 8px; }
    .st-key-examples [data-testid="stColumn"] { flex: 0 1 auto; width: auto; min-width: 0; }
}

/* ---------- Result: verdict, what to do, why ---------- */

.risk-low, .risk-mid, .risk-high, .risk-critical {
    display: flex; align-items: center; gap: 18px; margin: 16px 0;
    padding: 22px 24px; border: 1px solid; border-radius: var(--radius-lg);
}
.risk-low      { background: var(--safe-bg);     color: var(--safe);     border-color: var(--safe-line); }
.risk-mid      { background: var(--caution-bg);  color: var(--caution);  border-color: var(--caution-line); }
.risk-high     { background: var(--danger-bg);   color: var(--danger);   border-color: var(--danger-line); }
.risk-critical { background: var(--critical-bg); color: var(--critical); border-color: var(--critical-line); }
.verdict-ico { width: 52px; height: 52px; border-radius: 16px; background: currentColor; flex-shrink: 0;
    display: flex; align-items: center; justify-content: center; }
.verdict-ico .ico { width: 28px; height: 28px; color: #FFFFFF; }
.verdict-body { flex: 1; min-width: 0; }
.verdict-label { font-size: 30px; font-weight: 700; line-height: 1.2; letter-spacing: 0.01em; }
.verdict-say { font-size: 19px; font-weight: 600; color: var(--ink); margin-top: 4px; line-height: 1.4; }
.verdict-risk { font-size: 16px; color: var(--ink-2); margin-top: 6px; }
/* ink-2, not muted: muted is only 4.3:1 on the critical background */
.verdict-checked { font-size: 15px; color: var(--ink-2); margin-top: 6px; line-height: 1.45; overflow-wrap: anywhere; }
.verdict, .section-title[tabindex] { scroll-margin-top: 72px; }
.verdict:focus, .section-title:focus { outline: none; }
.verdict:focus-visible { outline: 3px solid var(--accent); outline-offset: 3px; }

.todo-list { counter-reset: todo; list-style: none; margin: 4px 0 18px; padding: 0; }
/* Streamlit gives every Markdown li a 1.15em left margin and .3em padding:
   the custom lists reset both. */
.todo-list li { counter-increment: todo; position: relative; margin: 0; padding: 14px 16px 14px 58px; font-size: 17px; line-height: 1.5;
    color: var(--ink); background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-md); }
/* A single action is not step 1 of a list: the same card without a number. */
.todo-list.todo-one li { padding-left: 16px; }
.todo-list.todo-one li::before { content: none; }
/* Streamlit sets display: block on the list, so a grid gap has no effect. */
.todo-list li + li { margin-top: 10px; }
.todo-list li::before { content: counter(todo); position: absolute; left: 16px; top: 12px; width: 30px; height: 30px;
    border-radius: 999px; background: var(--ink); color: #FFFFFF; font-weight: 700; font-size: 15px;
    display: flex; align-items: center; justify-content: center; font-variant-numeric: tabular-nums; }
.why-list { margin: 4px 0 12px; padding-left: 1.3em; font-size: 17px; color: var(--ink); }
.why-list li { margin: 4px 0; }
.why-none { font-size: 17px; color: var(--ink-2); margin: 4px 0 12px; }
.legend-row-hl { margin-top: 10px; }
.legend-row-hl .legend-chip { font-size: 15px; padding: 3px 10px; }

.feature-chip { display: inline-flex; align-items: center; gap: 6px; margin: 0 8px 8px 0; padding: 7px 12px;
    border-radius: 10px; background: var(--surface); border: 1px solid var(--border); color: var(--ink); font-size: 15px; }
/* Learned words: the "+" / "−" sign carries the meaning, colour only repeats it */
.chip-sign { font-weight: 700; min-width: 1ch; text-align: center; }
.chip-fraud { background: var(--danger-bg); border-color: var(--danger-line); color: var(--danger); }
.chip-safe  { background: var(--safe-bg);   border-color: var(--safe-line);   color: var(--safe); }
.domain-box { margin-bottom: 10px; padding: 12px 14px; border-radius: var(--radius-sm); background: var(--surface);
    border: 1px solid var(--border); color: var(--ink); overflow-wrap: anywhere; }
.domain-name { display: flex; align-items: center; gap: 8px; font-size: 16px; font-weight: 600; }
.domain-name .ico { width: 18px; height: 18px; color: var(--ink-2); }
/* Domain warnings: a short list, icon + words, no pipes */
.domain-flags { list-style: none; margin: 8px 0 0; padding: 0; display: flex; flex-wrap: wrap; gap: 6px 16px; }
.domain-flags li { display: inline-flex; align-items: center; gap: 6px; margin: 0; padding: 0; font-size: 15px; color: var(--muted); line-height: 1.4; }
.domain-flags .ico { width: 16px; height: 16px; color: var(--ink-2); }

.meter-wrap { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-md); padding: 14px 16px; }
.meter-title { font-size: 15px; font-weight: 600; color: var(--ink); margin-bottom: 34px; }
.meter-track { position: relative; height: 12px; border-radius: 999px;
    background: linear-gradient(90deg, var(--safe) 0%, #CA8A04 45%, var(--danger) 75%, var(--critical) 100%); }
.meter-pointer { position: absolute; top: -6px; width: 6px; height: 24px; transform: translateX(-3px);
    background: var(--ink); border-radius: 3px; box-shadow: 0 0 0 2px var(--surface); }
.meter-threshold-line { position: absolute; top: -8px; height: 28px; border-left: 2px dashed var(--ink-2); }
.meter-value-label { position: absolute; top: -34px; transform: translateX(-50%); white-space: nowrap;
    font-size: 13px; font-weight: 700; color: #FFFFFF; background: var(--ink); padding: 2px 8px; border-radius: 7px; }
.meter-scale { display: flex; justify-content: space-between; margin-top: 8px; font-size: 13px; color: var(--muted); }
/* Zero-width labels, so that "50%" stands exactly under the 50% threshold line */
.meter-scale span { width: 0; display: flex; justify-content: center; }
.meter-scale span:first-child { justify-content: flex-start; }
.meter-scale span:last-child { justify-content: flex-end; }
.meter-legend { display: flex; flex-wrap: wrap; gap: 6px 18px; margin-top: 10px; font-size: 14px; color: var(--ink-2); }
.meter-legend span { display: inline-flex; align-items: center; gap: 6px; }
.meter-legend b { font-weight: 700; }
.meter-key-score { width: 5px; height: 14px; border-radius: 2px; background: var(--ink); }
.meter-key-threshold { width: 0; height: 14px; border-left: 2px dashed var(--ink-2); }

.highlight-box { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-md);
    padding: 16px 18px; line-height: 1.9; color: var(--ink); font-size: 17px; overflow-wrap: anywhere; }
.hl-urgent, .hl-secret, .hl-money, .hl-threat, .hl-reward, .hl-pressure, .hl-identity, .hl-link {
    padding: 1px 5px; border-radius: 5px; font-weight: 600; border-bottom: 2px solid currentColor;
    box-decoration-break: clone; -webkit-box-decoration-break: clone;
}
/* Category marks + their legend chips: soft neutral tints (risk red/amber/green
   stay reserved for verdicts); the legend words carry the meaning. 7.7-8.6:1 */
.hl-urgent   { background: #E6EEF2; color: #24485A; }
.hl-secret   { background: #ECE8F4; color: #47396B; }
.hl-money    { background: #E4ECF6; color: #23446B; }
.hl-threat   { background: #F1E7EE; color: #5E2F55; }
.hl-reward   { background: #EEEAE4; color: #4C4337; }
.hl-pressure { background: #E3EFEC; color: #22504C; }
.hl-identity { background: #EAEAF0; color: #3E3F57; }
.hl-link     { background: #E9E8F7; color: #3730A3; text-decoration: underline; }
.legend-chip[class*="hl-"] { border-color: transparent; border-bottom: 2px solid currentColor; }

/* ---------- Native widgets ---------- */
.stButton > button, [data-testid="stDownloadButton"] button, [data-testid="stLinkButton"] a,
[data-testid="stFormSubmitButton"] button {
    min-height: 44px; border-radius: var(--radius-sm) !important; font-weight: 600;
    transition: background-color .15s var(--ease), border-color .15s var(--ease);
}
[data-testid="stBaseButton-secondary"], [data-testid="stDownloadButton"] button {
    background: var(--surface) !important; border: 1px solid var(--border-strong) !important; color: var(--ink) !important;
}
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stDownloadButton"] button:hover {
    background: var(--bg) !important; border-color: var(--ink-2) !important;
}
[data-testid="stFormSubmitButton"] button {
    min-height: 56px; background: var(--accent) !important; border: 0 !important; color: #FFFFFF !important;
    box-shadow: var(--shadow-sm);
}
[data-testid="stFormSubmitButton"] button p { color: #FFFFFF !important; font-size: 18px !important; font-weight: 700 !important; }
[data-testid="stFormSubmitButton"] button:hover { background: var(--accent-hover) !important; }
button:disabled { opacity: .55; cursor: not-allowed; }

/* Streamlit dropped the data-baseweb attributes (gone in 1.69), so every rule
   for a field or a select names its newer data-testid / role as well. */
textarea, [data-baseweb="input"] input, [data-testid="stTextInputRootElement"] input { font-size: 17px !important; line-height: 1.55 !important; color: var(--ink) !important; }
[data-testid="stMain"] textarea { font-size: 18px !important; }  /* the message box: the page's one job */
[data-baseweb="textarea"], [data-baseweb="input"], [data-testid="stTextAreaRootElement"], [data-testid="stTextInputRootElement"] {
    border-color: var(--border-strong) !important; border-radius: var(--radius-md) !important; background: var(--surface) !important;
    overflow: hidden;  /* the square field inside would cover the rounded corners */
}
[data-baseweb="textarea"]:focus-within, [data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within,
[data-testid="stTextAreaRootElement"]:focus-within, [data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stSelectbox"] [role="group"]:focus-within {
    border-color: var(--accent) !important; box-shadow: 0 0 0 2px var(--accent) !important;
}
/* Mode switch (selectbox): 48px tall, 17px text (>=16px: no iOS zoom) */
[data-baseweb="select"] > div, [data-testid="stSelectbox"] [role="group"] {
    min-height: 48px; border-color: var(--border-strong) !important; border-radius: var(--radius-sm) !important;
    background: var(--surface) !important;
}
[data-baseweb="select"] div, [data-baseweb="select"] input, [data-testid="stSelectbox"] input { font-size: 17px !important; }
/* The 2px-wide input inside a select: the select's own box shows the focus. */
[data-baseweb="select"] input[role="combobox"]:focus-visible, [data-testid="stSelectbox"] input[role="combobox"]:focus-visible { outline: none !important; }
[role="listbox"] li { min-height: 44px; display: flex; align-items: center; font-size: 17px; }
[data-testid="stSelectboxVirtualDropdown"] div[role="option"] { min-height: 44px; }  /* 1.69: not <li> any more */
[data-testid="stSelectboxVirtualDropdown"] div[role="option"], [data-testid="stSelectboxVirtualDropdown"] div[role="option"] * { font-size: 17px; }
textarea { background: var(--surface) !important; }
[data-testid="stForm"] { border: 0 !important; padding: 0 !important; background: transparent; }
[data-testid="stFileUploaderDropzone"] {
    border: 1.5px dashed var(--border-strong) !important; border-radius: var(--radius-md) !important; background: var(--bg) !important;
}
[data-testid="stAlert"] { border-radius: var(--radius-md); }
/* Readability floor for the main column (most visitors are 45+): body and
   alert text 17px / 1.6 (baseFontSize 17 in config.toml), widget labels
   16px, captions 15px; no visitor-facing text below 15px. Classed elements
   (verdict, lists, footer) set their own sizes. */
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p:not([class]),
[data-testid="stMain"] [data-testid="stAlert"] p { font-size: 17px; line-height: 1.6; }
/* ...except the number of a metric, which Streamlit 1.69 also puts in a <p> */
[data-testid="stMain"] [data-testid="stMetricValue"] [data-testid="stMarkdownContainer"] p:not([class]) { font-size: 20px; font-weight: 700; line-height: 1.3; }
[data-testid="stMain"] [data-testid="stWidgetLabel"] p { font-size: 16px; font-weight: 600; }
/* The advice under "What to do now": the alert colour follows the level
   (error = danger, warning = caution, info = neutral; never "success"). */
.st-key-advice [data-testid="stAlert"] { margin: 2px 0 12px; }
[data-testid="stTabs"] [role="tablist"] { gap: 4px; }
/* A tab is a <button>, in Streamlit 1.69 a <div> */
[data-testid="stTabs"] [role="tab"] { min-height: 44px; padding: 0 14px; }
[data-testid="stTabs"] [role="tab"] p { font-size: 15px; font-weight: 600; color: var(--ink-2); }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: var(--accent) !important; }
[data-testid="stTabs"] [role="tab"]:focus-visible { outline-offset: -3px !important; }  /* the row cuts a ring drawn outside */
[data-baseweb="tab-highlight"] { background-color: var(--accent) !important; height: 3px !important; }
[data-testid="stExpander"] details, [data-testid="stExpander"] > div {
    border: 1px solid var(--border) !important; border-radius: var(--radius-md) !important; background: var(--surface);
}
[data-testid="stExpander"] > details > summary { min-height: 52px; font-weight: 600; border-radius: var(--radius-md);
    font-size: 16px;
    display: flex; align-items: center; gap: 10px; list-style: none; }
[data-testid="stExpander"] > details > summary::-webkit-details-marker { display: none; }
[data-testid="stExpander"] > details > summary > span { flex: 1 1 auto; min-width: 0; }
/* Every expander: icon slot on the left (icon=), chevron on the right, turning when open */
[data-testid="stExpander"] > details > summary::after {
    content: ""; flex: 0 0 20px; width: 20px; height: 20px; margin-right: 4px; background-color: var(--ink-2);
    -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m6 9 6 6 6-6'/%3E%3C/svg%3E") center / 20px no-repeat;
            mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m6 9 6 6 6-6'/%3E%3C/svg%3E") center / 20px no-repeat;
    transition: transform .15s var(--ease);
}
[data-testid="stExpander"] > details[open] > summary::after { transform: rotate(180deg); }
[data-testid="stExpanderIcon"] { color: var(--ink-2); }
[data-testid="stExpander"] > details > summary:hover { background: var(--bg); }
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: var(--radius-sm); overflow: hidden; }
/* Tap targets >= 44px for the controls Streamlit draws smaller */
[data-testid="stFileUploaderDropzone"] button, [data-testid="stAudioInput"] button,
[data-testid="stMainMenu"] button {
    min-width: 44px; min-height: 44px;
}
/* Help "?" beside a label: 24px target (WCAG 2.5.8) without stretching the label row */
[data-testid="stTooltipIcon"] button { min-width: 24px; min-height: 24px; display: inline-flex; align-items: center; justify-content: center; }
/* Markdown headings' 17px "link to heading" anchors: tiny extra tab stops, no use here */
[data-testid="stHeaderActionElements"] { display: none !important; }
/* "Press Ctrl+Enter to submit form": English on every page, and it covers the
   text. In a form it is the first <span> of the element; a character counter
   (max_chars; no field has one today) would be the second, after a "•", and
   stays. Outside a form a counter can be the first: scope this rule then. */
[data-testid="InputInstructions"] > span:first-child { display: none; }
[data-testid="InputInstructions"] > span:first-child + span::before { content: none; }
/* Batch summary: the whole word ("Без явных признаков"), on two lines if it
   must be. Streamlit cuts a metric's label to one line with "…". */
.st-key-batch_counts [data-testid="stMetricLabel"], .st-key-batch_counts [data-testid="stMetricLabel"] * {
    white-space: normal; overflow: visible; text-overflow: clip; overflow-wrap: normal; word-break: normal;
}
/* 15px: "Осторожно" fits its narrow column in one piece */
.st-key-batch_counts [data-testid="stMetricLabel"] p:not([class]) { font-size: 15px; line-height: 1.3; }
[data-testid="stSlider"] [role="slider"] { width: 24px !important; height: 24px !important; }
/* ...and an invisible 44px hit area around both (no layout change; the thumb is already absolute) */
[data-testid="stTooltipIcon"] button { position: relative; }
[data-testid="stTooltipIcon"] button::after, [data-testid="stSlider"] [role="slider"]::after {
    content: ""; position: absolute; inset: -10px;
}
/* The same thumb in Streamlit 1.69: the element around a hidden <input type="range">.
   Rules of their own: a browser without :has() drops the whole rule it is in. */
[data-testid="stSlider"] div:has(> div > input[type="range"]) { width: 24px !important; height: 24px !important; }
[data-testid="stSlider"] div:has(> div > input[type="range"])::after { content: ""; position: absolute; inset: -10px; }
[data-testid="stSlider"] div:has(> div > input[type="range"]:focus-visible) { outline: 3px solid var(--accent); outline-offset: 2px; }
[data-testid="stExpander"] h3 { font-size: 18px !important; margin: 18px 0 6px; padding: 0; }

/* ---------- Result actions ---------- */
/* "Was it right?" - one quiet row: the question and two small answers */
.st-key-fb_row { margin-top: 18px; padding: 8px 8px 8px 14px; border: 1px solid var(--border); border-radius: var(--radius-md);
    background: var(--surface); flex-wrap: wrap; row-gap: 6px; }
.st-key-fb_row .fb-q { font-size: 16px; color: var(--ink-2); font-weight: 500; margin-right: 6px; }
.st-key-fb_row button { min-height: 44px; padding: 0 12px; font-weight: 500 !important; }
.st-key-fb_answers { flex-wrap: wrap; max-width: 100%; min-width: 0; }  /* side by side, stacked only when too narrow (320px) */
/* Next steps: a pair, side by side when there is room, stacked on a phone */
.st-key-next_row, .st-key-hist_actions { margin-top: 10px; flex-wrap: wrap; }
.st-key-next_row > div, .st-key-hist_actions > div { flex: 1 1 200px !important; min-width: 0; }

/* ---------- My checks: compact list (fits 375px) ---------- */
.hist-list { list-style: none; margin: 6px 0 12px; padding: 0; border: 1px solid var(--border); border-radius: var(--radius-md);
    background: var(--surface); overflow: hidden; width: 100% !important; box-sizing: border-box; }
.hist-list .hist-item { margin: 0; padding: 12px 16px; border-top: 1px solid var(--border); }
.hist-list .hist-item:first-child { border-top: 0; }
.hist-top { display: flex; align-items: center; flex-wrap: wrap; gap: 4px 12px; }
.hist-verdict { display: inline-flex; align-items: center; gap: 6px; font-weight: 700; font-size: 16px; }
.hist-verdict .ico { width: 18px; height: 18px; }
.hist-verdict.lv-low { color: var(--safe); }
.hist-verdict.lv-mid { color: var(--caution); }
.hist-verdict.lv-high { color: var(--danger); }
.hist-verdict.lv-critical { color: var(--critical); }
.hist-score { font-size: 15px; font-weight: 600; color: var(--ink-2); font-variant-numeric: tabular-nums; }
.hist-time { margin-left: auto; font-size: 15px; color: var(--muted); font-variant-numeric: tabular-nums; }
.hist-text { margin-top: 4px; font-size: 15px; color: var(--ink); overflow-wrap: anywhere; }

/* ---------- Footer ---------- */
.footer { margin-top: 48px; padding: 24px 0 8px; border-top: 1px solid var(--border);
    color: var(--muted); font-size: 15px; text-align: center; }
.footer-brand { display: inline-flex; align-items: center; gap: 8px; font-weight: 600; color: var(--ink); }
.footer-brand .ico { color: var(--ink-2); }
.outcome-disclaimer { margin: 4px 0 14px; font-size: 15px; line-height: 1.5; color: var(--muted); }
.tech-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 4px 0 16px; }
.tech-stats > div { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 10px 12px; }
.tech-stats dt { font-size: 13px; color: var(--muted); line-height: 1.3; }
.tech-stats dd { margin: 4px 0 0; font-size: 20px; font-weight: 700; color: var(--ink); font-variant-numeric: tabular-nums; }
.footer .footer-disclaimer { margin: 6px auto 4px !important; max-width: 60ch; text-align: center; color: var(--muted); font-size: 15px; }

/* ---------- Responsive ---------- */
@media (max-width: 900px) {
    .hero-stats, .tech-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .block-container { padding-left: 1rem; padding-right: 1rem; }
}
@media (max-width: 640px) {
    .risk-low, .risk-mid, .risk-high, .risk-critical { padding: 18px; gap: 14px; align-items: flex-start; }
    .verdict-ico { width: 44px; height: 44px; border-radius: 12px; }
    .verdict-label { font-size: 26px; }
    .verdict-say { font-size: 18px; }
    .app-promise { font-size: 21px; }
    .todo-list li { padding-left: 54px; }
    .st-key-lang_selector div[role="radiogroup"] { justify-content: flex-start; }
    .st-key-lang_selector { margin-top: 12px; }  /* below the logo here, not beside it */
    [class*="st-key-card_"] { padding: 18px; border-radius: var(--radius-md); }
    .boot-card { margin: 8vh 4px 0; padding: 22px 20px; }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: .01ms !important; animation-iteration-count: 1 !important;
        transition-duration: .01ms !important; scroll-behavior: auto !important;
    }
    .boot-bar i { animation: none !important; width: 100%; opacity: .35; }
}
</style>
""", unsafe_allow_html=True)


FEATURE_SCHEMA = tuple(sorted(extract_features("")[0].keys()))
@st.cache_resource(show_spinner=False)
def _boot_state():
    """Process-wide note of which training set is already in the
    train_models cache, so the loading card only appears on a real cold
    start instead of flashing on every rerun."""
    return {"trained_key": None}


_train_key = (FEATURE_SCHEMA, MODEL_FINGERPRINT)
_boot_slot = st.empty()
if _boot_state()["trained_key"] != _train_key:
    # Cold start. Normally train_models() loads models/site_model.pkl.gz in
    # well under a second, and the card never becomes visible: its CSS only
    # fades it in after a delay (.boot-card). It shows only when the prebuilt
    # file can't be used and the model is trained here (~30 s), so that wait
    # is a branded card instead of a blank page.
    _boot_slot.markdown(
        f'<div class="boot-card" role="status" aria-live="polite">'
        f'<span class="boot-mark">{icon("shield-check")}</span>'
        f'<div class="boot-body"><div class="boot-title">{T["boot_title"]}</div>'
        f'<div class="boot-note">{T["boot_note"]}</div>'
        f'<div class="boot-bar" aria-hidden="true"><i></i></div></div></div>',
        unsafe_allow_html=True,
    )
fraud_model, model_metrics, eval_report = train_models(FEATURE_SCHEMA, MODEL_FINGERPRINT)
_boot_state()["trained_key"] = _train_key
_boot_slot.empty()
rf_model = fraud_model.base.models["rf"]
gb_model = fraud_model.base.models["gb"]
tfidf_model = fraud_model.base.models["tfidf"]
char_model = fraud_model.base.models["char"]
ENSEMBLE_ACCURACY = model_metrics[fm.MODEL_DISPLAY_NAMES["final"]]


def ensemble_predict(feats_list, texts):
    """Scores a batch of one or more messages with the stacked ensemble.
    `feats_list` and `texts` must be the same length and in the same order.
    Single source of truth for the scoring formula. Returns a dict of numpy
    arrays: one entry per base model, "raw" (plain average of the base models,
    shown for transparency), "boost" (rule boost, a stacker input) and
    "final" (the stacker's calibrated probability)."""
    scores = fraud_model.score(list(texts), pd.DataFrame(feats_list))
    scores["raw"] = scores["average"]
    # A genuine bank notification that carries a one-time code is capped below
    # the verdict line instead of being called fraud: "code / password" is a
    # strong scam signal (and every scam imitating this shape asks for the code
    # or names an exception), so the exception is narrow on purpose. The cap
    # only lowers the score, never raises it. See
    # fraud_logic.is_code_notification(). A code SMS with an address outside
    # the official list is raised to yellow instead (never lowered).
    finals = np.asarray(scores["final"], dtype=float).copy()
    for i, text in enumerate(texts):
        if is_code_notification(text):
            finals[i] = min(finals[i], CODE_NOTIFICATION_CAP)
        elif is_code_with_outside_link(text):
            finals[i] = max(finals[i], CODE_OUTSIDE_LINK_FLOOR)
    scores["final"] = finals
    return scores


# =========================
# NO SIDEBAR: everything lives in the main column (phones hide a sidebar,
# and its floating toggle covered the content). Install has its own section.
# =========================
MODE_KEYS = ["sms", "call", "voice", "file", "batch"]
# The decision threshold is set in the collapsed "For specialists" section
# at the bottom of the page (key "threshold_slider"); its value is read here,
# before anything is scored. Default 0.5 = what the stacker is calibrated for.
threshold = float(st.session_state.get("threshold_slider", 0.5))

# =========================
# HEADER - logo, name, language switch, then a one-line promise. The input
# box comes straight after: it is the first thing people should use.
# =========================
_logo = (f'<img src="{LOGO_HTML}" class="app-logo" alt="">' if LOGO_HTML
         else f'<span class="app-logo app-logo-ico">{icon("shield-check")}</span>')
head_l, head_r = st.columns([3, 2], vertical_alignment="center")
with head_l:
    st.markdown(f'<div class="app-header">{_logo}<span class="app-name">AI Fraud Detector</span></div>',
                unsafe_allow_html=True)
with head_r:
    st.radio(
        "Тіл · Язык · Language",
        LANG_OPTIONS,
        # Display only: the option VALUES stay the TEXT keys ("🇰🇿 KZ"...),
        # flag emoji render as bare letters on Windows.
        format_func=lambda k: LANG_LABELS.get(k, k),
        index=LANG_OPTIONS.index(st.session_state.lang),
        horizontal=True,
        key="lang_selector",
        on_change=apply_lang_change,
        label_visibility="collapsed",
    )
st.markdown(f'<div class="app-promise" role="heading" aria-level="1">{T["promise"]}</div>', unsafe_allow_html=True)

# =========================
# VOICE MODE (speech -> text -> the normal text analysis)
# =========================
@st.cache_resource(show_spinner=False)
def get_speech_model(size):
    """One Whisper model per server process, shared by all sessions - it
    takes seconds to load and hundreds of MB of memory."""
    return speech.load_model(size)


VOICE_ERROR_KEYS = {
    "too_large": "voice_too_large",
    "decode_failed": "voice_decode_failed",
    "empty_audio": "voice_empty",
    "unavailable": "voice_unavailable",
    "model_checksum": "voice_failed",
    "busy": "voice_busy",
}


def uploader(label, types, key, max_mb=None, **kwargs):
    """st.file_uploader in the page language. Streamlit writes "Upload" and
    "5MB per file • CSV" itself, always in English. The CSS hides the two and
    writes the same here (st.html: a lone <style> takes no room on the page).

    It relies on Streamlit 1.69: in [stFileUploaderDropzone] a secondary button
    whose words are a <p> in a [stMarkdownContainer], and the limit in a <div>
    in [stFileUploaderDropzoneInstructions]. The words are hidden only inside
    the element that also shows ours: if this changes, the English is back, at
    worst beside ours, and the button is never empty. __afdA11yFix names the
    button by the words it shows."""
    # The server's limit, unless what reads the file takes less (max_mb).
    mb = min(st.get_option("server.maxUploadSize"), max_mb or float("inf"))
    limit = T["upload_limit"].format(mb=mb, types=", ".join(t.upper() for t in types))
    zone = f'.st-key-{key} [data-testid="stFileUploaderDropzone"]'
    words = f'{zone} [data-testid="stBaseButton-secondary"] [data-testid="stMarkdownContainer"]'
    hint = f'{zone} [data-testid="stFileUploaderDropzoneInstructions"]'
    st.html(f"""<style>
{words} > p, {hint} > div {{ display: none; }}
{words}::after {{ content: {json.dumps(T["upload_button"], ensure_ascii=False)}; }}
{hint}::after {{ content: {json.dumps(limit, ensure_ascii=False)}; font-size: 15px; line-height: 1.4; color: var(--muted); }}
</style>""")
    return st.file_uploader(label, type=types, key=key, **kwargs)


def render_voice_input():
    """Record (browser microphone) or upload audio, transcribe it locally,
    and put the transcript into the normal text box below, where the user
    can correct it before pressing Analyze. Nothing is analysed or stored
    automatically: the audio is discarded after transcription."""
    if not speech.is_available():
        # Speech-to-text not installed on this server: a calm pointer to the
        # text box below instead of recording tips for a missing microphone.
        st.info(T["voice_unavailable"], icon=":material/keyboard:")
        return
    st.info(T["voice_how"])
    st.caption(f":material/headphones: {T['voice_tips']}")
    st.caption(f":material/lock: {T['voice_privacy']}")

    lang_names = {"auto": T["voice_lang_auto"], "kk": "Қазақша", "ru": "Русский", "en": "English"}
    voice_lang = st.selectbox(T["voice_language"], speech.LANGUAGES,
                              format_func=lambda k: lang_names[k], key="voice_lang")
    recorded = st.audio_input(T["voice_record"], key="voice_recorder")
    uploaded_audio = uploader(T["voice_upload"], speech.SUPPORTED_AUDIO_TYPES, "voice_file_uploader",
                              max_mb=speech.MAX_AUDIO_BYTES // 2 ** 20)
    audio = recorded or uploaded_audio

    if st.button(T["voice_transcribe"], disabled=audio is None, width="stretch", key="voice_transcribe_btn"):
        try:
            with st.spinner(T["voice_transcribing"]), speech.transcription_slot():
                spec = speech.model_for_language(voice_lang)
                try:
                    model = get_speech_model(spec)
                except Exception:
                    if spec == speech.DEFAULT_MODEL_SIZE:
                        raise
                    # Kazakh model unavailable (download/checksum failed):
                    # fall back to the general model rather than failing.
                    logger.exception("Kazakh speech model unavailable, falling back")
                    model = get_speech_model(speech.DEFAULT_MODEL_SIZE)
                result = speech.transcribe(model, audio.getvalue(), language=voice_lang)
        except speech.TranscriptionError as exc:
            st.error(T[VOICE_ERROR_KEYS.get(str(exc), "voice_failed")])
        except Exception:
            logger.exception("Voice transcription failed")
            st.error(T["voice_failed"])
        else:
            if not result["text"]:
                st.warning(T["voice_empty"])
            else:
                _clear_result()
                set_box(result["text"][:MAX_INPUT_CHARS + 1])  # + 1: see text_cut
                st.session_state["voice_last"] = {k: v for k, v in result.items() if k != "text"}
                st.rerun()

    last = st.session_state.get("voice_last")
    if last:
        st.success(T["voice_done"].format(
            seconds=round(last["duration"]), lang=lang_names.get(last["language"], last["language"])))
        if last["truncated"]:
            st.warning(T["voice_truncated"].format(minutes=speech.MAX_AUDIO_SECONDS // 60))


# =========================
# INPUT - the hero: what are we checking, one big empty box, one big
# button, and three examples that fill the box. All five modes stay in the
# same "mode_select" switch (batch CSV included).
# =========================
# Runs __BODY__ in the page's own context (as a script element added to the
# page): focus() called from inside an st.iframe helper is ignored by Chrome.
PAGE_SCRIPT = """<script type="text/plain" id="body">__BODY__</script><script>
(function () {
    var d = window.parent.document, s = d.createElement('script');
    s.textContent = '(function () {' + document.getElementById('body').textContent + '})();';
    d.head.appendChild(s);
    s.remove();
})();
</script>"""

# Screen-reader fixes Streamlit does not make itself, run in the page (its
# 1px frame is hidden by the stIFrame CSS rule, like every helper frame):
# <html lang> follows the chosen language (Streamlit always serves "en"),
# the main column becomes the "main" landmark, every icon ligature
# ("search", "smartphone"...) is hidden from the accessibility tree so a
# control is announced by its words only, and the language radios are named
# by their visible label alone. Re-runs when the language (its content)
# changes; the observer always calls the latest fix().
st.iframe(PAGE_SCRIPT.replace("__BODY__", """
    document.documentElement.lang = '__LANG__';
    window.__afdA11yFix = function () {
        var main = document.querySelector('[data-testid="stMain"]');
        if (main && !main.hasAttribute('role')) main.setAttribute('role', 'main');
        document.querySelectorAll('[data-testid="stIconMaterial"], [data-testid="stExpanderIcon"], ' +
                                  '[data-testid="stExpanderToggleIcon"], [data-testid="stIconEmoji"], ' +
                                  'span[translate="no"][role="img"]')
            .forEach(function (el) {
                if (el.getAttribute('aria-hidden') !== 'true') el.setAttribute('aria-hidden', 'true');
            });
        // buttons/links with an icon: name them by their words alone (Streamlit
        // leaves an empty aria-label, and some readers still read the ligature)
        document.querySelectorAll('button, a[href]').forEach(function (el) {
            if (!el.querySelector('[aria-hidden="true"]')) return;
            var c = el.cloneNode(true);
            c.querySelectorAll('[aria-hidden="true"]').forEach(function (h) { h.remove(); });
            var name = c.textContent.replace(/\\s+/g, ' ').trim();
            // The upload button shows the words uploader() writes with CSS, not
            // its own "Upload"; "add icon" is the "+" beside a chosen file.
            if (el.closest('[data-testid="stFileUploaderDropzone"]')) {
                var words = el.querySelector('[data-testid="stMarkdownContainer"]');
                var css = words ? getComputedStyle(words, '::after').content : '';
                if (/^".+"$/.test(css)) name = css.slice(1, -1);
                else if (name === 'add icon') name = '__UPLOAD__';
            }
            if (name && el.getAttribute('aria-label') !== name) el.setAttribute('aria-label', name);
        });
        document.querySelectorAll('[role="radiogroup"] label').forEach(function (lab) {
            var input = lab.querySelector('input[type="radio"]'), name = lab.innerText.trim();
            if (input && name && input.getAttribute('aria-label') !== name) input.setAttribute('aria-label', name);
        });
    };
    window.__afdA11yFix();
    if (!window.__afdA11yObserver) {
        var pending = false;
        window.__afdA11yObserver = new MutationObserver(function () {
            if (pending) return;
            pending = true;
            setTimeout(function () { pending = false; window.__afdA11yFix(); }, 60);
        });
        window.__afdA11yObserver.observe(document.body, {childList: true, subtree: true});
    }
""".replace("__LANG__", {"🇰🇿 KZ": "kk", "🇷🇺 RU": "ru", "🇬🇧 EN": "en"}.get(lang, "ru"))
   .replace("__UPLOAD__", T["upload_button"])), height=1, width=1)

EXAMPLE_KEYS = ["bank", "relative", "safe"]


def _clear_result():
    """Drop the shown verdict: the box no longer holds the text it is about."""
    for k in ("last_result", "feedback_given", "deep_analysis_result"):
        st.session_state.pop(k, None)


def _clear_batch_result():
    st.session_state.pop("batch_result", None)


def _fill_box(text_key):
    """Put a ready-made message, in the page language, into the box (callbacks
    run before the rerun, so the form's text area picks the new value up)."""
    _clear_result()
    set_box(get_translations(st.session_state.lang)[text_key])


def _fill_example(key):
    """Example chip."""
    _fill_box(f"ex_{key}_text")
    st.session_state["demo_select"] = None  # the list no longer matches the box


# More examples, under the three chips: the full demo list, as a picker that
# starts on a placeholder (index=None), so nothing is "already selected" and
# the box stays empty until a demo is picked.
# Option value (the same in every language) -> translations.py key of its
# label; the message itself is under the same key + "_text".
DEMO_KEYS = {
    "Fraud SMS": "demo_fraud_sms",
    "Fraud Call": "demo_fraud_call",
    "Safe Message": "demo_safe_message",
    "Fake Delivery": "demo_fake_delivery",
    "Fake Prize": "demo_fake_prize",
    "Relative Scam": "demo_relative_scam",
    "Fake Job Offer": "demo_fake_job_offer",
    "Marketplace Prepayment Scam": "demo_marketplace_scam",
    "Fake Utility Debt": "demo_fake_utility_debt",
    "Investment Scam": "demo_investment_scam",
}


def apply_demo_change():
    # .get() rather than a bare subscript: on Streamlit Cloud, a browser tab
    # left open across a redeploy can reconnect and fire this callback before
    # "demo_select" is re-initialized in the fresh session state, or with a
    # value from a stale client-side cache - leave the box as it is then.
    selected_demo = st.session_state.get("demo_select")
    if selected_demo in DEMO_KEYS:
        _fill_box(f"{DEMO_KEYS[selected_demo]}_text")


with st.container(key="card_input"):
    mode_col, _mode_pad = st.columns([1, 1])
    with mode_col:
        mode = st.selectbox(
            T["mode"],
            MODE_KEYS,
            format_func=lambda k: T[k],
            key="mode_select",
            help=T["mode_help"],
        )

    if mode == "batch":
        st.markdown(f'<div class="section-subtitle">{T["batch_subtitle"]}</div>', unsafe_allow_html=True)
        st.caption(T["batch_format_hint"].format(rows=MAX_BATCH_ROWS))
        # Outside the form: a form reports a new file only on submit, and the
        # results of the previous file must go as soon as another is chosen.
        batch_file = uploader(T["batch_upload"], ["csv"], "batch_file_uploader", on_change=_clear_batch_result)
        with st.form("batch_form", clear_on_submit=False):
            # In the form: outside it, a click on the button right after typing
            # was lost. The results name their column instead (see below).
            batch_column = st.text_input(T["batch_column"], value="text", key="batch_column_input")
            batch_go = st.form_submit_button(T["batch_run"], width="stretch", type="primary")

        analyze = False
        input_text = ""
    else:
        if mode == "voice":
            render_voice_input()
        elif mode == "call":
            st.caption(f":material/info: {T['call_transcript_hint']}")

        # Key of the notice shown under the verdict when only the first
        # MAX_INPUT_CHARS of the text were checked, else None.
        text_cut = None
        uploaded, unreadable = None, False
        if mode == "file":
            # Outside the form: a form tells the page about a file only when it
            # is sent, and until then the examples below would stay on offer
            # although the file is what gets checked.
            uploaded = uploader(T["upload"], ["txt"], "txt_file_uploader", on_change=_clear_result)
        input_text = message_files.decode_text(uploaded.getvalue()) if uploaded else ""
        file_read = bool(input_text and input_text.strip())
        if uploaded and not file_read and st.session_state.get("file_without_text") != uploaded.file_id:
            # The box is shown for this file (see below), emptied once per file:
            # what it held before is not the text of this file.
            st.session_state["file_without_text"] = uploaded.file_id
            set_box("")
        # Both keys follow box_no: a new form drops the text that was typed but
        # not sent, a new container makes the page draw the box anew (a box that
        # still has the cursor would keep showing the old text). See set_box().
        box_no = st.session_state.get("box_no", 0)
        with st.container(key=f"message_box_{box_no}"), st.form(f"analysis_form_{box_no}", clear_on_submit=False):
            if file_read:
                text_cut = "file_truncated" if len(input_text) > MAX_INPUT_CHARS else None
                st.success(T["file_uploaded"])
            else:
                if uploaded:
                    # Not readable text (None): an error and no verdict, instead
                    # of judging the few letters that survive a wrong encoding.
                    # The error (or no_text, for an empty file) says to paste the
                    # text into the box, so the box is shown.
                    unreadable = input_text is None and not st.session_state.get("main_input_text", "").strip()
                    if unreadable:
                        st.error(T["file_unreadable"])
                # Starts EMPTY (a ?text= share link fills it via session_state).
                input_text = st.text_area(
                    T["input_label"],
                    key="main_input_text",
                    height=180,
                    placeholder=T["call_placeholder"] if mode in ("call", "voice") else T["input_placeholder"],
                )
                text_cut = "text_truncated" if len(input_text) > MAX_INPUT_CHARS else None
            # Cut here, not with max_chars on the box: the browser silently
            # ignores a paste over that limit, and the previous message is checked.
            input_text = input_text[:MAX_INPUT_CHARS]

            analyze = st.form_submit_button(T["analyze"], width="stretch", type="primary",
                                            icon=":material/search:")
            if st.session_state.pop("shared_autorun", False):
                analyze = True

        if analyze and not input_text.strip():
            # Right under the button, with the cursor back in the empty box.
            _clear_result()
            if not unreadable:  # that error is already shown above the button
                st.warning(T["no_text"])
            st.session_state["focus_input"] = True

        if st.session_state.pop("focus_input", False):
            # After "Check something else" or an empty check: put the cursor
            # back in the box. The token makes the frame re-run every time; the
            # second try is for the Check button, which takes the focus back
            # when the form re-enables it.
            st.iframe(PAGE_SCRIPT.replace("__BODY__", """
                /* focus __TOKEN__ */
                function box() { return document.querySelector('.st-key-main_input_text textarea'); }
                setTimeout(function () {
                    var el = box();
                    if (el) { el.scrollIntoView({block: 'center'}); el.focus({preventScroll: true}); }
                }, 300);
                setTimeout(function () {
                    var el = box(), a = document.activeElement;
                    if (el && a !== el && (!a || a === document.body || a.closest('[data-testid="stFormSubmitButton"]'))) {
                        el.focus({preventScroll: true});
                    }
                }, 1200);
            """.replace("__TOKEN__", str(time.time_ns()))), height=1, width=1)

        # Examples fill the box, and with a readable file attached there is no
        # box: the next check would read the file again, not the example.
        if not file_read:
            st.markdown(f'<div class="examples-title">{T["examples_title"]}</div>', unsafe_allow_html=True)
            with st.container(key="examples"):
                ex_cols = st.columns(len(EXAMPLE_KEYS))
            for ex_col, ex_key in zip(ex_cols, EXAMPLE_KEYS):
                ex_col.button(T[f"ex_{ex_key}_label"], key=f"example_{ex_key}", width="stretch",
                              on_click=_fill_example, args=(ex_key,))
            st.selectbox(
                T["demo"],
                list(DEMO_KEYS),
                index=None,
                placeholder=T["demo_placeholder"],
                key="demo_select",
                on_change=apply_demo_change,
                format_func=lambda k: T[DEMO_KEYS[k]] if k in DEMO_KEYS else k,
                label_visibility="collapsed",
            )

        batch_go = False
        batch_file = None
        batch_column = "text"

# =========================
# HISTORY & FEEDBACK INIT
# =========================
if "history" not in st.session_state:
    st.session_state.history = load_history()

# Stored row key -> translated column header, in display order. The level is
# last: on a phone the verdict, the risk and the start of the message are what
# has to be seen without swiping the table (see BATCH_WIDTHS).
_TABLE_HEADERS = {"Time": "col_time", "Verdict": "col_verdict", "Risk %": "col_risk",
                  "Text": "col_text", "Level": "col_level", "Features": "col_signs"}
# Batch table, in px: together the three fit the 326px a 360px phone leaves.
# The rows are high enough for several lines, because the verdict must never be
# cut: "Анық белгілері жоқ" (no clear signs) would lose its "no". Streamlit 1.69
# wraps the text of a cell only in a row higher than 4rem (68px here); at
# 69px three lines show, and next to nothing of a fourth.
BATCH_WIDTHS = {"Verdict": 140, "Risk %": 76, "Text": 110}
BATCH_ROW_PX = 69
BATCH_ROWS_SHOWN = 7  # more rows scroll inside the table


def _people_table(df):
    """Display copy of the batch table: headers in the visitor's language.
    The CSV download keeps the original keys."""
    cols = [c for c in _TABLE_HEADERS if c in df.columns] + [c for c in df.columns if c not in _TABLE_HEADERS]
    return df[cols].rename(columns={k: T[v] for k, v in _TABLE_HEADERS.items()})

def render_disclaimer():
    """The short "prototype, can be wrong" note, next to the outcome it
    qualifies (under the advice of a result, under the batch table). The
    footer carries it too, for a page without a result yet."""
    st.markdown(f'<p class="outcome-disclaimer">{html.escape(T["disclaimer"])}</p>', unsafe_allow_html=True)


def scroll_to(el_id, token):
    """Bring a fresh result into view and move keyboard/screen-reader focus
    to it. The token in the script differs per check, so the frame is re-run
    every time."""
    st.iframe(PAGE_SCRIPT.replace("__BODY__", """
        /* check __TOKEN__ */
        var tries = 0, moved = false, place = null, cut = false;
        var page = document.querySelector('[data-testid="stMain"]') || document.scrollingElement;
        var signs = ['wheel', 'touchmove', 'pointerdown', 'keydown'];
        // The person moves the page or presses something: from now on it stays
        // where it is. A scroll of ours that is still running stops as well:
        // it slid "Check something else" away from under the finger, the press
        // was lost and the old verdict stayed. Not for the Check button (a
        // double tap) and a held key: those still wait for the verdict.
        function person(e) {
            if (moved || e.repeat || (e.target.closest && e.target.closest('[data-testid="stFormSubmitButton"]'))) return;
            moved = true;
            if (place !== null) page.scrollTop = page.scrollTop;
        }
        signs.forEach(function (name) { document.addEventListener(name, person, {capture: true, passive: true}); });
        setTimeout(function () {
            signs.forEach(function (name) { document.removeEventListener(name, person, {capture: true}); });
        }, 5000);
        // Where the result stands in the page, however far the page is scrolled.
        function placeOf(el) { return el.getBoundingClientRect().top + page.scrollTop; }
        function show(el) {
            var calm = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
            place = placeOf(el);
            cut = page.scrollHeight - page.clientHeight < place - window.innerHeight / 2;  // still too short to get there
            el.scrollIntoView({behavior: calm ? 'auto' : 'smooth', block: 'start'});
        }
        function go() {
            if (moved) return;
            var el = document.getElementById('__ID__');
            if (!el) { if (++tries < 20) setTimeout(go, 150); return; }
            // Above the window already: Check, just pressed, is higher up than
            // the verdict, so someone has gone past it before this script was
            // here (a quick flick on a slow phone). Do not take them back.
            if (el.getBoundingClientRect().top < 0) place = placeOf(el); else show(el);
            el.focus({preventScroll: true});
        }
        // The Check button gets focus back when the form re-enables it,
        // and the result can be re-mounted while the page finishes
        // rendering: re-focus it then, unless the person moved on.
        function refocus() {
            var el = document.getElementById('__ID__'), a = document.activeElement;
            if (el && a !== el && (!a || a === document.body || a.closest('[data-testid="stFormSubmitButton"]'))) {
                el.focus({preventScroll: true});
            }
            // What was above it (an old warning, the text box) can go after
            // the scroll and pull it out of view: show it again. Only then: if
            // it stands where it stood, the page was scrolled on purpose, by
            // something that sends no event above (a screen reader, voice
            // control), and jumping back would take the next press away.
            var top = el ? el.getBoundingClientRect().top : 0;
            if (!moved && document.activeElement === el && (top < 0 || top > window.innerHeight / 2)
                && (cut || Math.abs(placeOf(el) - place) > 2)) show(el);
        }
        setTimeout(go, 250);
        setTimeout(refocus, 1200);
        setTimeout(refocus, 2500);
    """.replace("__ID__", el_id).replace("__TOKEN__", str(token))), height=1, width=1)


# =========================
# BATCH ANALYSIS
# =========================
# The results stay in session_state (like "last_result"), so they survive a
# language switch or a CSV download. They go when another file is chosen
# (_clear_batch_result), a new run starts or the mode changes.
if mode != "batch":
    _clear_batch_result()
if mode == "batch" and batch_go:
    _clear_batch_result()
    if not batch_file:
        st.warning(T["batch_no_file"])
    else:
        col = batch_column.strip()
        batch_df = None
        try:
            # With the column, so that a message split at an unquoted comma is
            # put together in the column that is checked.
            batch_df = message_files.read_messages(batch_file.getvalue(), col)
        except Exception:
            # Never an unhandled Streamlit traceback for a visitor's file.
            logger.exception("Reading an uploaded batch CSV failed")
        if batch_df is None:
            # Not a table of text at all (wrong file type, corrupted upload), or
            # too large to be a list of messages.
            logger.warning("Failed to parse uploaded batch CSV '%s'", getattr(batch_file, "name", "<unknown>"))
            st.error(T["batch_parse_error"])
        else:
            if col not in batch_df.columns:
                # Names from the file (a file without a header gives its first
                # message here): plain text only, never a live link.
                _names = [plain_text(c, 40) for c in batch_df.columns]
                st.warning(T["batch_column_not_found"].format(
                    requested=plain_text(col, 40),
                    available=", ".join(_names[:10]) + (", …" if len(_names) > 10 else "")
                ))
            else:
                texts = [t for t in batch_df[col] if t.strip()]
                if not texts:
                    st.warning(T["batch_no_column"])
                else:
                    total_rows = len(texts)
                    # Also cap each row's length so a handful of pathologically
                    # long cells can't dominate feature-extraction time either.
                    texts = texts[:MAX_BATCH_ROWS]
                    cells_cut = any(len(t) > MAX_INPUT_CHARS for t in texts)
                    texts = [t[:MAX_INPUT_CHARS] for t in texts]

                    # Vectorized: extract all feature rows once, then a single
                    # batch predict_proba call per model instead of one call per row.
                    feats_list = [extract_features(t)[0] for t in texts]
                    with st.spinner(T["batch_loading"]):
                        probs = ensemble_predict(feats_list, texts)["final"]
                    st.session_state["batch_result"] = {
                        "rows": [(t[:100] + ("..." if len(t) > 100 else ""), float(p)) for t, p in zip(texts, probs)],
                        "total": total_rows,
                        "column": col,
                        "cells_cut": cells_cut,
                        "threshold": threshold,
                    }
                    st.session_state["scroll_to_batch"] = time.time_ns()

if mode == "batch" and "batch_result" in st.session_state:
    b = st.session_state["batch_result"]
    # Built on every run, so the verdict words follow the language.
    results_df = pd.DataFrame([{
        "Text": t,
        "Risk %": risk_score_100(p),
        "Level": risk_style(p, b["threshold"])[0],
        "Verdict": T[VERDICT_BY_LEVEL[verdict_level(p, b["threshold"])][2]],
    } for t, p in b["rows"]])

    st.markdown(section_title("table", T["batch_results"], el_id="batch-results", focusable=True), unsafe_allow_html=True)
    _scroll = st.session_state.pop("scroll_to_batch", False)
    if _scroll:
        scroll_to("batch-results", _scroll)
    # Another name may already be typed above, but not sent yet.
    st.caption(f'{T["batch_column"]}: {plain_text(b["column"], 40)}')
    if b["total"] > len(b["rows"]):
        st.warning(T["batch_truncated"].format(total=b["total"], shown=len(b["rows"])))
    if b["cells_cut"]:
        st.warning(T["batch_cells_truncated"].format(max_chars=MAX_INPUT_CHARS))
    st.dataframe(_people_table(results_df), width="stretch", hide_index=True, row_height=BATCH_ROW_PX,
                 height="content" if len(results_df) <= BATCH_ROWS_SHOWN else int((BATCH_ROWS_SHOWN + 0.5) * BATCH_ROW_PX),
                 column_config={T[_TABLE_HEADERS[k]]: st.column_config.Column(width=px) for k, px in BATCH_WIDTHS.items()})
    csv_safe_results_df = results_df.assign(Text=results_df["Text"].apply(sanitize_for_csv))

    # Counted by the same verdict the rows show (risk_level), so a
    # "caution" row is never counted as safe.
    _lv = [verdict_level(p, b["threshold"]) for _, p in b["rows"]]
    _counts = [
        (T["short_danger"], sum(1 for v in _lv if v in ("high", "critical"))),
        (T["short_caution"], sum(1 for v in _lv if v == "mid")),
        (T["short_safe"], sum(1 for v in _lv if v == "low")),
    ]

    bc1, bc2 = st.columns([1, 1])
    with bc1:
        st.markdown(f"**{T['batch_summary']}**")
        with st.container(key="batch_counts"):
            # bottom: the numbers stay in line when one label takes two lines
            for _col, (_word, _n) in zip(st.columns(3, vertical_alignment="bottom"), _counts):
                _col.metric(_word, _n)
        st.download_button(
            T["download_csv_results"],
            csv_safe_results_df.to_csv(index=False).encode("utf-8"),
            file_name=f"batch_fraud_results_{local_now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            width="stretch",
        )
    with bc2:
        # Not st.bar_chart: it cuts a label at 100px ("Без явных пр…").
        # Whole numbers on the scale: tickMinStep still gave 0.5 and 1.5 messages.
        _top = max(_n for _, _n in _counts)
        st.vega_lite_chart(
            pd.DataFrame(_counts, columns=["word", "count"]),
            {"mark": "bar", "encoding": {
                "y": {"field": "word", "type": "nominal", "sort": None, "title": None, "axis": {"labelLimit": 200}},
                "x": {"field": "count", "type": "quantitative", "title": None, "axis": {
                    "format": "d", "values": list(range(0, _top + 1, max(1, -(-_top // 4))))}},
            }},
            height=220,
        )
    render_disclaimer()

# =========================
# ANALYSIS
# =========================
if mode != "batch" and analyze and input_text.strip():
    features, domains = extract_features(input_text)
    X_input = pd.DataFrame([features])
    char_count = len(input_text)
    word_count_val = len(input_text.split())

    # Stacked ensemble prediction (6 base models + learned combiner)
    scores = ensemble_predict([features], [input_text])
    lr_prob = float(scores["lr"][0])
    rf_prob = float(scores["rf"][0])
    gb_prob = float(scores["gb"][0])
    tfidf_prob = float(scores["tfidf"][0])
    char_prob = float(scores["char"][0])
    mlp_prob = float(scores["mlp"][0])
    raw_prob = float(scores["raw"][0])
    prob = float(scores["final"][0])
    pred = int(prob >= threshold)
    risk_label, risk_class, emoji = risk_style(prob, threshold)
    explanations = explain(features, input_text)
    # Disguised text ("к0д", Latin look-alikes, invisible characters) is a
    # warning sign of its own; the models already read it de-disguised.
    if text_normalize.is_disguised(input_text):
        explanations.insert(0, T["feat_disguised"])

    # A fresh analysis invalidates any deep-analysis result from a
    # previous message, so it doesn't keep showing stale next to a new
    # verdict until the user clicks the deep-analysis button again.
    st.session_state.pop("deep_analysis_result", None)

    # Persist the result in session_state so it stays on screen across
    # reruns triggered by feedback/download/clear-history buttons, which
    # aren't this form's own submit button and would otherwise make the
    # whole results section disappear on the next rerun.
    st.session_state["last_result"] = {
        "input_text": input_text,
        "text_cut": text_cut,
        "char_count": char_count,
        "word_count_val": word_count_val,
        "features": features,
        "domains": domains,
        "lr_prob": lr_prob,
        "rf_prob": rf_prob,
        "gb_prob": gb_prob,
        "tfidf_prob": tfidf_prob,
        "char_prob": char_prob,
        "mlp_prob": mlp_prob,
        "raw_prob": raw_prob,
        "boost": float(scores["boost"][0]),
        "prob": prob,
        "pred": pred,
        "threshold": threshold,
        "risk_label": risk_label,
        "risk_class": risk_class,
        "emoji": emoji,
        "explanations": explanations,
        "code_notification": is_code_notification(input_text),
        "code_outside_link": is_code_with_outside_link(input_text),
        "warning_language": has_warning_language(input_text),
        "lang": lang,
    }
    st.session_state.pop("feedback_given", None)
    # Bring the verdict into view (and focus it) after the rerun. A new
    # token per check: an unchanged script frame is reused, not re-run,
    # so a second check in a row would not scroll without it.
    st.session_state["scroll_to_result"] = time.time_ns()

    # Save to history with richer info, persisted to disk
    st.session_state.history.append({
        "Time": local_now().strftime("%Y-%m-%d %H:%M:%S"),
        "Risk %": risk_score_100(prob),
        "Level": risk_label,
        "Verdict": T[VERDICT_BY_LEVEL[risk_class.removeprefix("risk-")][2]],
        "LevelKey": risk_class.removeprefix("risk-"),  # shows the entry in any language later
        "Features": len(explanations),
        "Text": input_text[:HISTORY_TEXT_CHARS] + ("..." if len(input_text) > HISTORY_TEXT_CHARS else ""),
    })
    # Keep the in-memory list bounded too, not just the file on disk.
    st.session_state.history = st.session_state.history[-MAX_HISTORY_ENTRIES:]
    save_history(st.session_state.history)

def _model_probs(r):
    """The base-model probabilities of a stored result, in fm.BASE_MODELS
    order. .get() for char_prob / mlp_prob: a result stored by a pre-update
    session (still in session_state across a redeploy) has no such score."""
    char = r.get("char_prob", r["tfidf_prob"])
    return [r["lr_prob"], r["rf_prob"], r["gb_prob"], r["tfidf_prob"], char, r.get("mlp_prob", char)]


# =========================
# RESULT DISPLAY (reads from session_state so it survives feedback/history
# button clicks instead of disappearing on the next rerun). Order for
# ordinary people: verdict -> what to do now -> why -> was it right? Model
# internals live in the collapsed "For specialists" section further down.
# fraud_logic.risk_level (stored as r["risk_class"]) is the single source of
# truth for the verdict word, colour, advice, history entry and share text.
# =========================
def _check_another():
    """'Check something else': empty box, old verdict gone, cursor in the box."""
    set_box("")
    st.session_state["demo_select"] = None  # else the same demo can't be picked again
    _clear_result()
    st.session_state["focus_input"] = True


def _domain_box(d, flagged_only=False):
    """HTML for one detected domain with its warning flags (None when
    flagged_only and the domain raised no flag)."""
    flags = domain_flags(d)
    if not flags and flagged_only:
        return None
    if flags:
        # One short list item per warning: icon + words, no pipes.
        items = "".join(
            f'<li>{icon("siren" if sev == "critical" else "alert")}<span>'
            + html.escape(T[f"domain_flag_{key}"].format(brand=brand) if brand else T[f"domain_flag_{key}"])
            + '</span></li>'
            for key, sev, brand in flags
        )
    else:
        items = f'<li>{icon("shield-check")}<span>{T["domain_no_issues"]}</span></li>'
    return (f'<div class="domain-box"><div class="domain-name">{icon("globe")}<span>{html.escape(d)}</span></div>'
            f'<ul class="domain-flags">{items}</ul></div>')


if mode != "batch" and "last_result" not in st.session_state:
    st.markdown(f'<div class="empty-result"><span class="sec-ico">{icon("search")}</span><span>{T["empty_result_hint"]}</span></div>', unsafe_allow_html=True)

if mode != "batch" and "last_result" in st.session_state:
    r = st.session_state["last_result"]
    level = r["risk_class"].removeprefix("risk-")
    v_word, v_say, _v_short, v_icon = VERDICT_BY_LEVEL[level]
    score_line = T["verdict_score"].format(level=T[level], score=risk_score_100(r["prob"]))
    # High/critical interrupt a screen reader (alert); low/mid are announced politely.
    v_role = "alert" if level in ("high", "critical") else "status"
    st.markdown(
        f'<div id="fraud-result" class="verdict {r["risk_class"]}" role="{v_role}" aria-atomic="true" tabindex="-1">'
        f'<span class="verdict-ico">{icon(v_icon)}</span>'
        f'<div class="verdict-body"><div class="verdict-label">{T[v_word]}</div>'
        f'<div class="verdict-say">{T[v_say]}</div>'
        f'<div class="verdict-risk">{score_line}</div>'
        # What was checked, last (the verdict is read out first): the server
        # can't know that someone is already typing another text into the box.
        f'<div class="verdict-checked">{T["verdict_checked"].format(text=html.escape(one_line(r["input_text"], 60)))}</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )
    if r.get("text_cut"):
        st.warning(T[r["text_cut"]].format(max_chars=MAX_INPUT_CHARS))
    _scroll = st.session_state.pop("scroll_to_result", False)
    if _scroll:
        # After "Check" (or opening a shared link)
        scroll_to("fraud-result", _scroll)

    # What to do now. First the advice for the coloured level
    # (fraud_logic.advice_key, the same three texts as the extension and the
    # phone page): red for high/critical, yellow for "suspicious", blue for
    # low - never a green "safe" box, a low score only means no clear signs.
    # Then the numbered actions for what was detected, minus what the advice
    # already says.
    st.markdown(section_title("shield-check", T["todo_title"]), unsafe_allow_html=True)
    _advice = advice_key(r["prob"], r["threshold"])
    with st.container(key="advice"):
        if _advice == "bad_advice":
            st.error(T[_advice], icon=":material/gpp_bad:")
        elif _advice == "mid_advice":
            st.warning(T[_advice], icon=":material/help:")
        else:
            st.info(T[_advice], icon=":material/info:")
    _actions = todo_steps(level, _advice, r["features"], r["input_text"], r.get("code_notification"),
                          r.get("code_outside_link"))
    if _actions:
        # The advice above often says all but one of them: one is not numbered.
        _one = " todo-one" if len(_actions) == 1 else ""
        st.markdown(f'<ol class="todo-list{_one}">' + "".join(f"<li>{T[a]}</li>" for a in _actions) + "</ol>",
                    unsafe_allow_html=True)
    # The model reads "code / password" as a scam signal, so say why a
    # genuine-looking bank code notification was capped instead of leaving
    # the visitor to guess. Police / bank / school warnings and scams that
    # open like them both score high and no rule tells them apart reliably
    # (reports/warnings), so the score stays and the visitor gets the test
    # that does: a real warning asks for nothing.
    if r.get("code_notification"):
        st.info(T["code_notification_note"], icon=":material/sms:")
    elif r.get("code_outside_link"):
        st.info(T["code_outside_link_note"], icon=":material/link:")
    elif r.get("warning_language"):
        st.info(T["warning_language_note"], icon=":material/campaign:")
    render_disclaimer()

    # Why: up to 4 plain-language reasons, flagged links, the marked-up text.
    st.markdown(section_title("search", T["why_title"]), unsafe_allow_html=True)
    # Rebuilt from the stored features (same rule as at check time) so the
    # reasons follow a language switch instead of staying in the old language.
    _why = ([T["feat_disguised"]] if text_normalize.is_disguised(r["input_text"]) else []) + explain(r["features"], r["input_text"])
    if _why:
        st.markdown('<ul class="why-list">' + "".join(f"<li>{html.escape(e)}</li>" for e in _why[:4]) + "</ul>",
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<p class="why-none">{T["no_features"] if level == "low" else T["why_model_only"]}</p>',
                    unsafe_allow_html=True)
    for d in r["domains"]:
        box = _domain_box(d, flagged_only=True)
        if box:
            st.markdown(box, unsafe_allow_html=True)
    # The marked-up message, then a legend for ONLY the categories actually
    # marked in it (none at all when nothing is highlighted).
    # (every line ending as "\n", which highlight_text turns into <br>: a lone
    # "\r" from a file is a line ending in Markdown too and could end the block)
    _marked = highlight_text(r["input_text"].replace("\r\n", "\n").replace("\r", "\n"))
    _present = [c for c in HL_CATEGORIES if f'class="hl-{c}"' in _marked]
    st.markdown(
        f'<div class="highlight-box">{_marked}</div>'
        + (('<div class="legend-row legend-row-hl">'
            + "".join(f'<span class="legend-chip hl-{c}">{T["legend_hl_" + c]}</span>' for c in _present)
            + '</div>') if _present else ""),
        unsafe_allow_html=True,
    )

    # Was it right? One quiet row: the question and two small answers side
    # by side. Logs keep the raw threshold decision ("Predicted", which the
    # feedback-to-training step reads) next to the verdict the card showed.
    already_gave_feedback = st.session_state.get("feedback_given")

    def _feedback_entry(correct):
        return {
            # the server's clock: one file for all visitors, whose zones differ
            "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Text": r["input_text"][:FEEDBACK_TEXT_CHARS],
            "Predicted": "FRAUD" if r["pred"] == 1 else "SAFE",
            "Verdict": level,
            "Risk %": round(r["prob"] * 100, 1),
            "UserSaysCorrect": correct,
            "Session": _session_id(),
        }

    with st.container(key="fb_row", horizontal=True, vertical_alignment="center", gap="small"):
        st.markdown(f'<span class="fb-q">{T["feedback_thanks"] if already_gave_feedback else T["feedback_prompt"]}</span>',
                    unsafe_allow_html=True, width="content")
        with st.container(key="fb_answers", horizontal=True, gap="small", width="content"):
            fb_yes = st.button(T["feedback_yes"], icon=":material/check:", disabled=bool(already_gave_feedback),
                               key="fb_yes")
            fb_no = st.button(T["feedback_no"], icon=":material/close:", disabled=bool(already_gave_feedback),
                              key="fb_no")
    # These buttons are the one place where a message is stored server-side
    # for other people's benefit, so say so right under them, not only in
    # the README.
    st.caption(T["feedback_privacy_note"].format(chars=FEEDBACK_TEXT_CHARS, days=FEEDBACK_RETENTION_DAYS,
                                                 clear=T["clear_history"]))
    if fb_yes:
        append_feedback_entry(_feedback_entry(True))
        st.session_state["feedback_given"] = st.session_state["feedback_stored"] = True
        st.rerun()
    if fb_no:
        append_feedback_entry(_feedback_entry(False))
        # The server's feedback file does not survive a redeploy on
        # Streamlit Cloud, so the visitor also gets the report as a CSV in
        # the team's data format (mistakes.py) to send to the team. Its
        # "model said ..." text names the verdict the card showed.
        st.session_state["mistakes"] = mistakes.add_row(
            st.session_state.get("mistakes", []),
            mistakes.make_row(r["input_text"], r["pred"] == 1, r["prob"], "site", today=local_now().date(),
                              said=VERDICT_SAID[level]))
        st.session_state["feedback_given"] = st.session_state["feedback_stored"] = True
        st.rerun()
    # (The CSV of verdicts marked wrong is offered in "For specialists".)

    # Next steps, a pair: check something else / send the verdict to someone
    # close (the share text carries only the verdict, never the message).
    share_msg = T["share_text"].format(verdict=T[v_word], sentence=T[v_say], url=public_app_url())
    with st.container(key="next_row", horizontal=True, gap="small"):
        st.button(T["check_another"], key="check_another_btn", icon=":material/refresh:", width="stretch",
                  on_click=_check_another)
        st.link_button(T["share_relative"], "https://wa.me/?text=" + quote(share_msg),
                       icon=":material/share:", width="stretch")

    # =========================
    # DEEP ANALYSIS (optional, opt-in per click — sends text to Claude)
    # =========================
    # Shown only when the site owner configured ANTHROPIC_API_KEY: an
    # unavailable feature is hidden, not explained with a developer message.
    if get_anthropic_api_key():
        with st.container(key="card_deep"):
            st.markdown(section_title("sparkles", T["deep_analysis_title"]), unsafe_allow_html=True)
            st.markdown(T["deep_analysis_intro"])
            st.caption(T["deep_analysis_privacy_note"])

            # The button is never disabled: a widget disabled by an earlier
            # rerun is only re-evaluated on the *next* rerun, so after the
            # cooldown expired it stayed dead until the user happened to touch
            # something else. The cooldown is enforced here instead, where it
            # takes effect on the click that matters.
            remaining = deep_analysis.cooldown_remaining(st.session_state.get("deep_analysis_last_click"))
            if st.button(T["deep_analysis_button"], key="deep_analysis_btn"):
                if remaining > 0:
                    st.caption(T["deep_analysis_cooldown"].format(seconds=int(remaining) + 1))
                else:
                    st.session_state["deep_analysis_last_click"] = datetime.now()
                    lang_name = {"🇰🇿 KZ": "Kazakh", "🇷🇺 RU": "Russian", "🇬🇧 EN": "English"}.get(lang, "English")
                    with st.spinner(T["deep_analysis_loading"]):
                        try:
                            st.session_state["deep_analysis_result"] = run_deep_analysis(r["input_text"], lang_name)
                        except Exception:
                            logger.warning("Deep analysis (Claude) call failed", exc_info=True)
                            st.session_state["deep_analysis_result"] = None
                            st.error(T["deep_analysis_error"])
            elif remaining > 0:
                st.caption(T["deep_analysis_cooldown"].format(seconds=int(remaining) + 1))

            if st.session_state.get("deep_analysis_result"):
                st.markdown(f"**{T['deep_analysis_result_title']}**")
                st.info(inert_links(st.session_state["deep_analysis_result"]))

# =========================
# MY CHECKS (history) - its own section below the result, shown before the
# first check too (friendly empty state). A compact list that fits a phone:
# verdict word + "N%", short time, the start of the text; newest first.
# The stored rows keep their keys (CSV download = everything, unchanged).
# =========================
HISTORY_SHOWN = 20


def _history_item(e):
    """One history entry as an <li>, in the current language. Entries saved
    before "LevelKey" existed get their level back from the stored risk."""
    try:
        risk = float(e.get("Risk %"))
    except (TypeError, ValueError):
        risk = None
    lvl = e.get("LevelKey")
    if lvl not in VERDICT_BY_LEVEL and risk is not None:
        lvl = verdict_level(risk / 100, 0.5)
    if lvl in VERDICT_BY_LEVEL:
        word, ico = T[VERDICT_BY_LEVEL[lvl][2]], VERDICT_BY_LEVEL[lvl][3]
    else:
        word, ico, lvl = str(e.get("Verdict", "")), "search", "none"
    # "Risk %" is the very number the card showed. Older entries hold one
    # decimal there, and for a while the shown number apart, in "RiskShown".
    shown = e.get("RiskShown")
    if not isinstance(shown, int) and risk is not None:
        shown = risk_score_100(risk / 100)
    score = f"{shown}%" if shown is not None else ""
    raw_time = str(e.get("Time", ""))
    try:
        when = datetime.strptime(raw_time, "%Y-%m-%d %H:%M:%S").strftime("%d.%m %H:%M")
    except ValueError:
        when = raw_time
    # One line, whatever is stored: a blank line inside the text would end the
    # HTML block in Markdown and turn the rest of a scam message into live
    # links, headings and images.
    text = html.escape(one_line(e.get("Text", "")))
    return (f'<li class="hist-item"><div class="hist-top">'
            f'<span class="hist-verdict lv-{lvl}">{icon(ico)}{html.escape(word)}</span>'
            f'<span class="hist-score">{score}</span>'
            f'<time class="hist-time" datetime="{html.escape(raw_time, quote=True)}">{html.escape(when)}</time></div>'
            f'<div class="hist-text">{text}</div></li>')


st.markdown(section_title("table", T["history"]), unsafe_allow_html=True)
clear_clicked = False
if st.session_state.history:
    _entries = list(reversed(st.session_state.history))
    st.markdown('<ol class="hist-list">' + "".join(_history_item(e) for e in _entries[:HISTORY_SHOWN]) + "</ol>",
                unsafe_allow_html=True)
    if len(_entries) > HISTORY_SHOWN:
        st.caption(T["history_more"].format(n=HISTORY_SHOWN, max=MAX_HISTORY_ENTRIES))
    history_df = pd.DataFrame(st.session_state.history).drop(columns="RiskShown", errors="ignore")
    csv_safe_history_df = history_df.assign(Text=history_df["Text"].apply(sanitize_for_csv))
    with st.container(key="hist_actions", horizontal=True, gap="small"):
        st.download_button(
            T["download_history"],
            csv_safe_history_df.to_csv(index=False).encode("utf-8"),
            file_name=f"fraud_history_{local_now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            width="stretch",
            icon=":material/download:",
        )
        clear_clicked = st.button(T["clear_history"], width="stretch", key="clear_history_btn", icon=":material/delete:")
else:
    st.markdown(f'<div class="empty-result"><span class="sec-ico">{icon("table")}</span>'
                f'<span>{T["no_history"]}</span></div>', unsafe_allow_html=True)
    # An answer given after the list was cleared (the verdict is still shown
    # then) is stored too, so the button that deletes it must be here.
    if st.session_state.get("feedback_stored"):
        clear_clicked = st.button(T["clear_history"], key="clear_history_btn", icon=":material/delete:")
if clear_clicked:
    st.session_state.history = []
    save_history([])
    delete_feedback_of(_session_id())
    # "Your feedback was saved" is no longer true either.
    for k in ("feedback_stored", "feedback_given"):
        st.session_state.pop(k, None)
    st.rerun()
# Always, before the first check too: people should know it before they check.
st.caption(T["history_storage_note"].format(chars=HISTORY_TEXT_CHARS, days=HISTORY_RETENTION_DAYS,
                                            clear=T["clear_history"]))

# =========================
# INSTALL ON A PHONE - its own section after "My checks" (the only way in;
# show_install_instructions, set by tests or old sessions, opens it).
# =========================
st.markdown(section_title("smartphone", T["install_section"], el_id="install-section"), unsafe_allow_html=True)
st.markdown(T["howto_easy"])
with st.expander(T["install_panel_title"], icon=":material/smartphone:",
                 expanded=bool(st.session_state.get("show_install_instructions"))):
    tab_android, tab_iphone, tab_pc = st.tabs([T["install_tab_android"], T["install_tab_iphone"], T["install_tab_pc"]])
    with tab_android:
        st.markdown(T["howto_android"].format(apk_url=ANDROID_APK_URL))
    with tab_iphone:
        st.link_button(T["checker_button"], checker_url(lang), type="primary", width="stretch")
        # with ?lang=: a Kazakh/English reader gets the page in their language
        # (an iPhone has no Kazakh system language to fall back on)
        st.markdown(T["howto_iphone"].format(url=public_app_url(), checker=checker_url(lang)))
    with tab_pc:
        st.markdown(T["howto_pc"])
        ext_version = extension_version()
        st.download_button(
            T["install_extension_download_button"] + (f" · v{ext_version}" if ext_version else ""),
            build_extension_zip(extension_fingerprint()),
            file_name=f"AI-Fraud-Detector-extension-{ext_version or 'latest'}.zip",
            mime="application/zip",
            icon=":material/download:",
        )
        st.markdown(T["install_extension_steps"])

# =========================
# FOR SPECIALISTS / ABOUT THE MODEL (collapsed, one place for every model
# internal): the decision threshold, held-out accuracy, and for the current
# result the risk meter, per-model scores, LR weights, RF importances, the
# learned vocabulary, the feature vector, the TXT/JSON reports and the
# "mistakes" CSV. No tabs: plain sub-headings, read top to bottom.
# =========================
with st.expander(T["specialists_title"], icon=":material/science:"):
    # Shown as "50%", like every other percentage here; the value stays 0.5.
    st.slider(T["threshold"], 0.1, 0.9, 0.5, 0.05, format="percent", key="threshold_slider", help=T["threshold_help"])
    st.caption(f":material/info: {T['model_help']} · model {MODEL_FINGERPRINT[:8]}")

    st.markdown(f"**{T['model_metrics']}**")
    st.caption(T["model_metrics_note"].format(n=eval_report["n_test"]))
    for model_name, acc in model_metrics.items():
        final_cls = " sb-metric-final" if model_name == fm.MODEL_DISPLAY_NAMES["final"] else ""
        st.markdown(
            f'<div class="sb-metric{final_cls}"><div class="sb-metric-row"><span>{model_name}</span><b>{acc:.0f}%</b></div>'
            f'<div class="sb-bar"><i style="width:{max(0.0, min(100.0, acc))}%"></i></div></div>',
            unsafe_allow_html=True
        )
    st.caption(T["model_metrics_noise"])

    if mode != "batch" and "last_result" in st.session_state:
        r = st.session_state["last_result"]
        X_input = pd.DataFrame([r["features"]])
        st.divider()
        # The numbers behind the verdict card: the same whole percentage,
        # signs found, threshold, and how many models voted.
        st.markdown(
            '<dl class="tech-stats">'
            + "".join(f'<div><dt>{html.escape(label)}</dt><dd>{value}</dd></div>' for label, value in [
                (T["risk"], f'{risk_percent(r["prob"])}%'),
                (T["detected"], len(r["explanations"])),
                (T["threshold"], f'{r["threshold"] * 100:.0f}%'),
                (T["models_stacked"], len(fm.BASE_MODELS)),
            ])
            + '</dl>',
            unsafe_allow_html=True,
        )
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.markdown(render_risk_meter(r["prob"], r["threshold"], T["gauge_title"], T["meter_score"], T["threshold"], T["meter_aria"]), unsafe_allow_html=True)
        with chart_col2:
            st.markdown(f"**{T['model_compare']}**")
            # Plain horizontal bars: full model names and the site's own colours.
            st.markdown("".join(
                f'<div class="sb-metric"><div class="sb-metric-row"><span>{fm.MODEL_DISPLAY_NAMES[k]}</span>'
                f'<b>{risk_percent(p)}%</b></div><div class="sb-bar"><i style="width:{risk_percent(p)}%"></i></div></div>'
                for k, p in zip(fm.BASE_MODELS, _model_probs(r))), unsafe_allow_html=True)

            probs_spread = max(_model_probs(r)) - min(_model_probs(r))
            if probs_spread < 0.15:
                agreement_msg = T["agreement_high"]
            elif probs_spread < 0.35:
                agreement_msg = T["agreement_mid"]
            else:
                agreement_msg = T["agreement_low"]
            st.caption(f"**{T['agreement_title']}:** {agreement_msg}")

        st.subheader(T["domain"], anchor=False)
        if r["domains"]:
            for d in r["domains"]:
                st.markdown(_domain_box(d), unsafe_allow_html=True)
        else:
            st.caption(T["no_domain"])

        st.subheader(T["feature_contrib"], anchor=False)
        feature_names = list(X_input.columns)
        contrib = [[feature_label(name)] + [round(x, 3) for x in numbers]
                   for name, *numbers in fm.lr_contributions(fraud_model, r["features"])]

        contrib_df = pd.DataFrame(contrib, columns=[T["feature_col"], T["value_col"], T["std_value_col"], T["weight_col"], T["contribution_col"]])
        st.dataframe(
            contrib_df.sort_values(T["contribution_col"], ascending=False),
            # The contribution right after the name: as the last of five
            # columns it was outside the picture on every screen.
            column_order=[T["feature_col"], T["contribution_col"], T["value_col"], T["std_value_col"], T["weight_col"]],
            width="stretch",
            hide_index=True
        )

        st.subheader(T["feature_importance"], anchor=False)
        rf_importances = rf_model.named_steps["clf"].feature_importances_
        imp_df = pd.DataFrame({
            T["feature_col"]: [feature_label(name) for name in feature_names],
            T["importance_col"]: [round(float(i), 4) for i in rf_importances]
        }).sort_values(T["importance_col"], ascending=False)
        st.dataframe(imp_df, width="stretch", hide_index=True)

        # Words the TF-IDF/Naive Bayes model learned directly from the
        # training text - not from the hand-curated keyword lists above.
        # "+" / "−" carry the meaning, the colour only repeats it.
        st.subheader(T["learned_words"], anchor=False)
        st.caption(T["learned_words_legend"])
        vectorizer = tfidf_model.named_steps["tfidf"]
        nb = tfidf_model.named_steps["clf"]
        vocab = np.array(vectorizer.get_feature_names_out())
        log_ratio = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
        top_n = min(10, len(vocab))
        top_fraud_idx = np.argsort(log_ratio)[-top_n:][::-1]
        top_safe_idx = np.argsort(log_ratio)[:top_n]

        lw1, lw2 = st.columns(2)
        with lw1:
            st.markdown(f"**{T['learned_fraud_words']}**")
            st.markdown("".join(
                f'<span class="feature-chip chip-fraud"><b class="chip-sign">+</b>{html.escape(str(w))}</span>'
                for w in vocab[top_fraud_idx]
            ), unsafe_allow_html=True)
        with lw2:
            st.markdown(f"**{T['learned_safe_words']}**")
            st.markdown("".join(
                f'<span class="feature-chip chip-safe"><b class="chip-sign">−</b>{html.escape(str(w))}</span>'
                for w in vocab[top_safe_idx]
            ), unsafe_allow_html=True)

        st.subheader(T["vector"], anchor=False)
        display_df = X_input.T.reset_index()
        display_df.columns = [T["feature_col"], T["value_col"]]
        display_df[T["feature_col"]] = display_df[T["feature_col"]].apply(feature_label)
        st.dataframe(display_df, width="stretch", hide_index=True)

        st.subheader(T["text_stats"], anchor=False)
        ts1, ts2, ts3 = st.columns(3)
        ts1.metric(T["char_count"], r["char_count"])
        ts2.metric(T["word_count"], r["word_count_val"])
        ts3.metric(T["link_count"], len(r["domains"]))

        st.subheader(T["report"], anchor=False)
        _lvl = r["risk_class"].removeprefix("risk-")
        _vw, _vs, _, _ = VERDICT_BY_LEVEL[_lvl]
        _adv_key = advice_key(r["prob"], r["threshold"])
        # the same steps as on the page, a single one without a number there too
        _steps = todo_steps(_lvl, _adv_key, r["features"], r["input_text"], r.get("code_notification"),
                            r.get("code_outside_link"))
        _note = ("code_notification_note" if r.get("code_notification")
                 else "code_outside_link_note" if r.get("code_outside_link") else None)
        _advice = "\n".join([T[_adv_key]] + ([T[_note]] if _note else []) + [
            f"{i}. {T[a]}" if len(_steps) > 1 else T[a] for i, a in enumerate(_steps, 1)
        ])
        report = f"""
AI Fraud Detector Report
========================
Date: {local_now().strftime("%Y-%m-%d %H:%M:%S")}
Language: {r["lang"]}

INPUT TEXT:
{r["input_text"]}

ANALYSIS RESULTS:
-----------------
Logistic Regression probability: {risk_percent(r["lr_prob"])}%
Random Forest probability:       {risk_percent(r["rf_prob"])}%
Gradient Boosting probability:   {risk_percent(r["gb_prob"])}%
Text Patterns (TF-IDF) probability: {risk_percent(r["tfidf_prob"])}%
Char n-grams (LR) probability:   {risk_percent(r.get("char_prob", 0.0))}%
Neural network (MLP) probability: {risk_percent(r.get("mlp_prob", 0.0))}%
Plain average of the base models: {risk_percent(r["raw_prob"])}%
Model agreement spread:          {(max(_model_probs(r)) - min(_model_probs(r)))*100:.0f} pts
Rule boost (stacker input):      +{r["boost"]*100:.0f}%
Final fraud risk (stacked, calibrated): {risk_percent(r["prob"])}%
Verdict (as shown):              {T[_vw]} ({"no clear signs of fraud" if _lvl == "low" else VERDICT_SAID[_lvl]})
Risk level:                      {r["risk_label"]}
Decision threshold:              {r["threshold"] * 100:.0f}%
At or above the threshold:       {"yes" if r["pred"] == 1 else "no"}

DETECTED FEATURES ({len(r["explanations"])}):
{chr(10).join("- " + e for e in r["explanations"]) if r["explanations"] else "No strong fraud indicators"}

DETECTED DOMAINS ({len(r["domains"])}):
{chr(10).join("- " + d for d in r["domains"]) if r["domains"] else "No domains"}

TEXT STATS:
Characters: {r["char_count"]}
Words: {r["word_count_val"]}

VERDICT AND ADVICE:
{T[_vw]}. {T[_vs]}
{_advice}
"""
        result_json = json.dumps({
            "timestamp": local_now().strftime("%Y-%m-%d %H:%M:%S"),
            "language": r["lang"],
            "input_text": r["input_text"],
            "probabilities": {
                "logistic_regression": round(r["lr_prob"], 4),
                "random_forest": round(r["rf_prob"], 4),
                "gradient_boosting": round(r["gb_prob"], 4),
                "text_patterns_tfidf": round(r["tfidf_prob"], 4),
                "char_ngrams": round(r.get("char_prob", 0.0), 4),
                "neural_network_mlp": round(r.get("mlp_prob", 0.0), 4),
                "ensemble_raw": round(r["raw_prob"], 4),
                "rule_boost": round(r["boost"], 4),
                "final": round(r["prob"], 4),
            },
            "model_agreement_spread": round(max(_model_probs(r)) - min(_model_probs(r)), 4),
            "threshold": r["threshold"],
            # the verdict the card showed (risk_level); the raw threshold
            # decision is kept as a plain yes/no, not as a verdict word
            "verdict": VERDICT_SAID[_lvl],
            "risk_level_key": _lvl,
            "risk_level": r["risk_label"],
            "at_or_above_threshold": bool(r["pred"] == 1),
            "detected_features": r["explanations"],
            "detected_domains": r["domains"],
        }, ensure_ascii=False, indent=2)

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            T["download"],
            report,
            file_name=f"fraud_analysis_{local_now().strftime('%Y%m%d_%H%M%S')}.txt",
            width="stretch",
            icon=":material/description:",
        )
        dl2.download_button(
            T["download_json"],
            result_json,
            file_name=f"fraud_analysis_{local_now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            width="stretch",
            icon=":material/data_object:",
        )

    # Outside the result guard: "Check something else" clears the result,
    # the verdicts marked wrong stay in this session until downloaded.
    if st.session_state.get("mistakes"):
        st.divider()
        st.download_button(
            T["mistakes_download"].format(n=len(st.session_state["mistakes"])),
            ("﻿" + mistakes.to_csv(st.session_state["mistakes"])).encode("utf-8"),
            file_name=f"ai-fraud-detector-mistakes-{local_now():%Y-%m-%d}.csv",
            mime="text/csv",
            key="mistakes_download",
            icon=":material/download:",
        )
        st.caption(T["mistakes_note"])

# =========================
# ABOUT THE PROJECT / FOR THE JURY (collapsed): what used to be the hero
# (stats, models, badges), the feature list, how-to and the tech stack.
# =========================
with st.expander(T["about_title"], icon=":material/info:"):
    _hero_stats = "".join(
        f'<div class="hero-stat"><span class="hero-stat-ico">{icon(ic)}</span>'
        f'<div><div class="hero-stat-val">{val}</div><div class="hero-stat-label">{label}</div></div></div>'
        for ic, val, label in [
            ("database", len(training_data), T["stat_examples"]),
            ("alert", "24+", T["stat_categories"]),
            ("target", f"{ENSEMBLE_ACCURACY:.0f}%", T["stat_accuracy"]),
            ("globe", 3, T["stat_languages"]),
        ]
    )
    _hero_badges = "".join(
        f'<span class="badge">{icon(ic)}{label}</span>'
        for ic, label in [
            ("cpu", T["badge_ensemble_ml"]),
            ("link", T["badge_domain_analysis"]),
            ("search", T["badge_explainable_ai"]),
            ("report", T["badge_risk_report"]),
        ]
    )
    st.markdown(
        f'<p class="about-lead">{T["subtitle"]}</p>{_hero_badges}'
        f'<div class="hero-panel"><div class="hero-panel-title">{T["hero_panel_title"]}</div>'
        f'<div class="hero-panel-value">{T["hero_panel_value"]}</div>'
        f'<div class="hero-panel-small">{T["hero_panel_desc"]}</div>'
        f'<div class="hero-models"><span>LR</span><span>RF</span><span>GB</span><span>TF-IDF</span><span>CHAR</span><span>MLP</span>'
        f'<span class="hero-models-final">STACK</span></div></div>'
        f'<div class="hero-stats">{_hero_stats}</div>',
        unsafe_allow_html=True,
    )

    _features = "".join(
        f'<div class="feat"><span class="feat-ico">{icon(ic)}</span><span>{label}</span></div>'
        for ic, label in [
            ("text", T["flist_text_analysis"]),
            ("link", T["flist_domain_analysis"]),
            ("cpu", T["flist_ensemble_ml"]),
            ("search", T["flist_explainable_result"]),
            ("highlighter", T["flist_highlighted_words"]),
            ("gauge", T["flist_risk_gauge"]),
            ("table", T["flist_batch_csv"]),
            ("download", T["flist_downloadable_report"]),
            ("alert", T["flist_real_scam_scenarios"]),
            ("zap", T["flist_rule_risk_boost"]),
        ]
    )
    st.markdown(f'{section_title("layers", T["features"])}<div class="feat-grid">{_features}</div>',
                unsafe_allow_html=True)

    st.markdown(f"""
    {section_title("bulb", T["how_to_use"])}
    <div class="howto-steps">
        <div class="howto-step">{T['step1']}</div>
        <div class="howto-step">{T['step2']}</div>
        <div class="howto-step">{T['step3']}</div>
    </div>
    <div class="legend-title">{T['legend_title']}</div>
    <div class="legend-row">
        <span class="legend-chip legend-low">{T['low']}</span>
        <span class="legend-chip legend-mid">{T['mid']}</span>
        <span class="legend-chip legend-high">{T['high']}</span>
        <span class="legend-chip legend-critical">{T['critical']}</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"**{T['dev_stack']}**")
    for item in [T["dev_stack_ensemble"], T["dev_stack_feature_eng"], T["badge_domain_analysis"],
                 T["badge_explainable_ai"], T["dev_stack_risk_boost"], T["dev_stack_scam_scenarios"]]:
        st.markdown(f"• {item}")

st.markdown(
    f'<footer class="footer"><div class="footer-brand">{icon("shield-check")}AI Fraud Detector</div>'
    f'<p class="footer-disclaimer">{T["disclaimer"]}</p>'
    f'<div>{T["footer"]} · {local_now().year}</div></footer>',
    unsafe_allow_html=True,
)
