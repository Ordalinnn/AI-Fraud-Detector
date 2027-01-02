# 🔐 AI Fraud Detector

An AI-powered prototype that detects fraud and scam patterns in SMS messages, chat messages, and call transcripts — in Kazakh, Russian, and English. Built with Streamlit and scikit-learn as an educational/science-project demonstration of applied machine learning for consumer safety.

**Live app:** deployed via Streamlit Community Cloud.
**Not a certified security tool.** See [Limitations](#limitations--disclaimer) below.

---

## Table of contents

- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Features](#features)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Running the tests](#running-the-tests)
- [Mobile app (PWA)](#mobile-app-pwa)
- [Browser extension](#browser-extension)
- [Dataset & models](#dataset--models)
- [Robustness to disguised text](#robustness-to-disguised-text)
- [Learning from mistakes and the user study](#learning-from-mistakes-and-the-user-study)
- [Limitations & disclaimer](#limitations--disclaimer)
- [Privacy](#privacy)
- [License](#license)

---

## What it does

You paste in a suspicious message (or upload a file, or a whole spreadsheet of messages), and the app tells you:

- **How likely it is to be fraud** (a risk percentage from 1% to 99%, never 0% or 100%)
- **Why** — which specific words, phrases, or link patterns triggered the score
- **What to do about it** — plain-language advice that matches the coloured risk level (it never calls a message "safe": a low score only means no clear signs were found)
- **Whether its six models agree** with each other (agreement is not a guarantee: the tool can still be wrong)

It's designed to be understandable by anyone, not just technical users — above all the people most targeted by these scams, who are often 45 or older. The first screen is the text box itself (empty, with a placeholder), a large "Check the message" button, three example messages and a list of ten more demos (each fills the box only when picked); there is no sidebar. The result reads top-down: one verdict card (icon, word and a plain sentence — "DANGER", "CAUTION" or "No clear signs" — with the risk as a whole percentage), "What to do now" (the advice for that level, then numbered steps for what was found), "Why" (the reasons and the marked-up message), and the feedback buttons; "My checks" lists past checks below. Model internals (threshold, per-model scores, risk meter, weights, reports) are in a folded "For specialists" section, and the project's numbers for the jury in a folded "About the project" section. Body text is 17px, the message box 18px and the button 56px high. See [`design-system/ai-fraud-detector/MASTER.md`](design-system/ai-fraud-detector/MASTER.md) for the "Calm guardian" design system.

## How it works

```
Input text
    │
    ▼
extract_features()  →  25 hand-engineered features
    │                   (urgency/secrecy/money/threat word counts,
    │                    link presence, domain reputation, brand
    │                    impersonation, text statistics...)
    │
    ├──▶ Logistic Regression   ─┐
    ├──▶ Random Forest          │
    ├──▶ Gradient Boosting      ├─▶ logistic-regression STACKER
    ├──▶ TF-IDF + Naive Bayes   │   (learns how much to trust each model
    ├──▶ Char n-grams + LR      │    from out-of-fold predictions grouped
    ├──▶ Neural network (MLP)   │    by template)
    └──▶ rule-based boost      ─┘
                                     │
                                     ▼
              Final risk = calibrated probability → risk level
```

The first three models read **hand-engineered features** (keyword counts, domain checks); TF-IDF + Naive Bayes reads **words**; the character n-gram model reads **pieces of words**, so Kazakh/Russian endings (*картаңыз / карту / карта*) and obfuscated spellings (*k0d*) still match. The rule boost (fires on realistic combinations such as "link + request for a code") is a seventh input.

**Why a stacker, not an average** (changed after the NIS Taraz jury review, 09.10.2026): measured on the same 282 held-out messages, the old plain average of 4 models (82.3% accuracy) was *worse* than its own best member, TF-IDF + NB (86.2%) — the three keyword-feature models outvoted it, and this held in all 15 folds of a repeated grouped cross-validation. The stacker learns the weights instead (the text models get the largest), and because it is fitted with log-loss its output is a calibrated probability: "80% risk" now means about 80% of such messages really are scams. Full evidence: [`reports/jury_evaluation/REPORT_RU.md`](reports/jury_evaluation/REPORT_RU.md).

The pure detection logic (feature extraction, rule boosting, domain/brand checks, risk levels, text highlighting) lives in [`fraud_logic.py`](fraud_logic.py), completely independent of Streamlit, so it's unit-testable and reusable — the browser extension's `detector.js` is a JavaScript port of the same logic. UI strings for all three languages live in [`translations.py`](translations.py), which validates that KZ/RU/EN all define the same set of keys before the app ever renders a page.

## Features

**Analysis modes**
- SMS / message text, call transcript, `.txt` file upload, or batch CSV (many messages at once, with a summary chart and CSV export)
- **Voice / call recording**: upload a voice message or recording you already have (WhatsApp/Telegram `.ogg`/`.opus`, `.mp3`, `.m4a`, `.wav`...), or press record and retell the call in your own words. There is no need to record a call: if it is happening now and they ask for a code, money or to install an app, the page says to hang up and call the bank yourself. Whisper (via [faster-whisper](https://github.com/SYSTRAN/faster-whisper), model `small` by default, override with the `WHISPER_MODEL` environment variable) turns it into text locally on the server, in Kazakh, Russian or English; the transcript goes into the normal text box to be checked and analysed. Audio is never sent to a third party and is not stored. For Kazakh it switches to a Kazakh fine-tune of Whisper ([akuzdeuov/whisper-base.kk](https://huggingface.co/akuzdeuov/whisper-base.kk), trained on ISSAI KSC2; converted by `.github/workflows/build-kazakh-model.yml` and downloaded on first use with a pinned SHA-256); Russian/English get a short vocabulary hint (bank names, "код из СМС"...) and quiet recordings are loudness-normalised. Measure it on your own recordings with `python scripts/eval_speech.py` (see [`data/voice/README.md`](data/voice/README.md)). Phones don't let ordinary apps record or listen to calls automatically (Android 10+ reserves call audio for system apps; iOS gives none), so the app never listens to a call by itself: it only gets the audio the user uploads or records - see [`speech.py`](speech.py).

**Explainability**
- Highlighted trigger words directly in your input text
- A feature-contribution table (which words moved the Logistic Regression score, and by how much)
- A feature-importance table (what the Random Forest model weighs most)
- "Words the model learned" — the strongest fraud/safe-associated words the TF-IDF model picked up from the training data itself
- Domain analysis: flags suspicious keywords, TLDs, long/numeric domains, and brand impersonation (e.g. `kaspi-login.xyz` flagged as impersonating `kaspi.kz`, while the real `kaspi.kz` is *not* flagged)

**Trust & feedback**
- A model-agreement indicator (do all 6 models agree? agreement is not a guarantee)
- "Was this result accurate?" feedback buttons, logged locally for future dataset improvements
- A Methodology / Model Card section: dataset composition, model architecture, honest limitations, and privacy notes
- **Optional Deep AI Analysis**: an opt-in button that sends the message to Claude (Anthropic's API) for a genuine reasoning-based second opinion — not keyword matching, actual language understanding of tactics and intent. Unlike the rest of the app, this specific feature sends text to a third-party server, so it's clearly labeled, rate-limited to one call per 15 seconds per session, and only runs when you click it. Requires an `ANTHROPIC_API_KEY` — see [Configuration](#configuration) below; without one, the section is simply not shown (visitors never see a configuration message), and the rest of the app is unaffected.

**Everyday usability**
- Fully bilingual+ UI: 🇰🇿 Kazakh, 🇷🇺 Russian, 🇬🇧 English, switchable without losing your typed text or settings
- A plain-language "how to use this" guide and color legend for non-technical users (in "About the project")
- History of past checks, scoped to your own browser session (persisted across restarts, never visible to other visitors) with CSV export
- Export any result as a TXT report or JSON file

**Beyond the browser tab**
- Installable as a home-screen app on mobile (PWA)
- A standalone browser extension: automatically labels suspicious incoming messages in WhatsApp Web, Telegram Web and Gmail, and checks any selected text via right-click — the check itself runs on-device, with no server call

## Project structure

```
app.py                        Streamlit app: UI, model training, all pages
text_normalize.py             Undoes disguises ("к0д", Latin look-alike letters, "к о д ы",
                               invisible/fullwidth characters) before any model reads a message.
                               Ported line by line to Android (TextNormalizer.kt) and the
                               extension (normalize.js); all three checked on one golden file.
translit.py                   Russian/Kazakh written in Latin letters ("Vasha karta zablokirovana",
                               Kazakh 2021 Latin) -> Cyrillic, after text_normalize and before the
                               rules and models; English is never converted. Same step in the
                               extension and the phone page (normalize.js) and in the Android app
                               (Translit.kt), golden-file checked.
message_files.py              Reads uploaded files (a TXT with one message, a CSV with many): UTF-8,
                               UTF-16, Windows Russian/Kazakh. A file it recognises as unreadable
                               or too large gives an error (no Streamlit, unit-tested).
mistakes.py                   One CSV format for "the model was wrong" reports (site, extension,
                               Android) = the team's real-message template.
fraud_logic.py                Pure detection logic (no Streamlit dependency) — feature
                               extraction, rule boosting, domain/brand checks, risk levels,
                               text highlighting. Imported by app.py, covered by tests/.
translations.py                KZ/RU/EN UI strings. Validates at import time that all three
                               languages have identical key sets, so a missing translation
                               fails loudly at startup instead of silently as a runtime
                               KeyError the first time a user picks that language.
fraud_model.py                The 6 base models + stacker, hyperparameters, template grouping,
                               real-message loaders. Shared by app.py, the evaluation and tests.
fraud_eval.py                 Offline evaluation toolkit (dataset loader, metrics, McNemar,
                              cluster bootstrap, calibration, threshold costs).
deep_analysis.py              Optional Claude second opinion: injection-hardened prompt,
                              response handling, cooldown (no Streamlit, unit-tested).
scripts/run_jury_evaluation.py  Reproduces every number in reports/jury_evaluation/.
scripts/prepare_external_data.py  Splits the real UCI SMS corpus into train sample / holdout.
scripts/eval_obfuscation.py   Disguised scams before/after normalization -> reports/obfuscation_2026-12-23/.
scripts/eval_latin_script.py  Latin-letter copies of the test sets, with/without translit.py
                               -> reports/latin_script/ (copies: scripts/translit_copies.py).
scripts/eval_calibration.py   Is the risk percentage honest (nested CV)? -> reports/calibration/.
scripts/build_android_model.py  The Android app's copy of the model, word lists and tables (--check).
scripts/eval_android_model.py  The app before/after it runs the full model -> reports/android_model/.
scripts/import_mistakes.py    Merges testers' "this is a mistake" CSV exports for evaluation.
scripts/make_user_study.py    Printable user-study sheets with the model's real verdicts.
scripts/analyze_user_study.py Result of the user study -> reports/user_study/.
scripts/eval_conversation_window.py  Tested (not shipped) idea: several messages together.
docs/user_study/              Messages, sheets (cards.pdf) and protocol for the user study.
data/external/                Real UCI SMS: full corpus, 400-message train sample, holdout.
data/real/                    "This is a mistake" exports; real messages are collected in eval/real_world/.
data/schemes/                 Kazakhstan scam schemes + genuine look-alikes (training), 3 tests incl. 30 news quotes
                              and 116 anti-fraud warnings / look-alike scams (warnings_check.csv).
reports/jury_evaluation/      Results, charts and the defense report (Russian).
tests/test_fraud_model.py     Pytest suite for fraud_model.py / fraud_eval.py
tests/test_fraud_logic.py     Pytest suite for fraud_logic.py
tests/test_translations.py    Pytest suite for translations.py
.github/workflows/tests.yml   Runs the test suite on every push/PR

static/
  manifest.json                Web App Manifest (name, icon, theme) for "Add to Home Screen"
  sw.js                        Minimal service worker (installability only, no offline caching)
  icon.png                     App icon
  check/                       Offline message checker for phones (the website's model in the browser)
    index.html / app.js / app.css  The page (KZ/RU/EN); reads "#text=..." from the iPhone Shortcut
    sw.js                      Caches the page + model for offline use (asset list/version generated)
    lib/                       Copies of the extension's model and scripts (scripts/build_web_checker.py)

browser-extension/            Standalone Chrome/Edge extension (Manifest V3)
  ensemble.js + ensemble_model.json  The website's model (6 models + stacker), run on the device
  scorer.js                     Character n-gram model (one member; also the Android app's fallback)
  content.js / content.css      Automatic checks + red label in WhatsApp Web, Telegram Web, Gmail
  detector.js                   Reasons, domain checks, rule-based fallback (port of fraud_logic.py)
  i18n.js                       KZ/RU/EN translations shared by the popup and background script
  background.js                 Loads the model, scores for content.js, right-click check + notifications
  popup.html / .js / .css       Toolbar popup UI
  manifest.json                 Extension manifest
  README.md                     Extension-specific install/usage instructions

.streamlit/config.toml        Forces a light theme (so text stays readable regardless of the
                               visitor's OS dark/light preference) and enables static file serving
requirements.txt               Runtime dependencies (streamlit, scikit-learn, pandas, numpy)
requirements-dev.txt           Adds pytest for running the test suite
```

## Getting started

Requires Python 3.12 (see `runtime.txt`).

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

The site starts in a couple of seconds: it loads its ready-trained model from `models/site_model.pkl.gz` instead of training it at every start. Training at start took ~30 s of four CPUs (1.5 CPU-minutes), and on 20.12.2026 Streamlit Cloud throttled the app for it. The file is written by `python scripts/export_extension_model.py`, in the same training run as the extension's model, and the site uses it only if it was built from today's training set, rule features and library versions **and** still gives the scores saved with it for 450 check texts under today's code. Otherwise the site trains the model itself, as before: slower, with the same numbers. The file is read only with the scikit-learn/numpy classes the model needs; anything else in it is refused before it runs (`tests/test_site_model.py`).

`requirements.txt` pins `scikit-learn`, `numpy` and `pandas` to exact versions: the site's ready-trained model and the exported extension and Android models are reproductions of the site's own model, so a version bump in any of them can shift the numbers. Bump them together with `python scripts/export_extension_model.py` — `tests/test_extension_ensemble.py` and `tests/test_site_model.py` fail if the committed models no longer match what those versions train.

## Configuration

Everything works out of the box with no configuration. The one optional piece is **Deep AI Analysis** (see [Features](#features)), which needs an Anthropic API key:

1. Get a key at [console.anthropic.com](https://console.anthropic.com/settings/keys).
2. Copy [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example) to `.streamlit/secrets.toml` and paste your key in. That file is gitignored — never commit a real key.
3. On Streamlit Community Cloud, don't upload a secrets file at all — set `ANTHROPIC_API_KEY` under your app's **Settings → Secrets** in the dashboard instead.

Without a key configured, the section is simply not shown — nothing else in the app is affected.

## Running the tests

```bash
pip install -r requirements-dev.txt
```

```bash
pytest tests/ -v
```

The suite tests `fraud_logic.py` directly (no Streamlit session needed) — fraud/safe detection, brand-impersonation vs. real domains, the rule-boost cap, risk-level boundaries, and HTML-escaping in the text highlighter (an XSS-safety check, not just a happy-path test). It also runs automatically via GitHub Actions on every push and pull request to `main`.

The browser extension's heuristic scorer (`browser-extension/detector.js`) has its own suite, run separately since it's plain JS, not Python:

```bash
cd browser-extension
node --test tests/
```

It also runs automatically via GitHub Actions alongside the Python tests.

## Mobile app (PWA)

The site is installable to a phone's home screen, opening full-screen with no browser address bar:

- **Android (Chrome):** open the site → ⋮ menu → **Add to Home screen**
- **iPhone/iPad (Safari — must be Safari, not an in-app browser like Telegram's):** open the site → Share icon → **Add to Home Screen**

It still needs an internet connection to reach the server — installing it skips the browser UI, it doesn't enable offline use.

### Offline check page for phones (iPhone first)

[`static/check/`](static/check/) is a small page that runs **the website's own model in the browser** (the browser extension's `ensemble.js` + `ensemble_model.json`, copied by [`scripts/build_web_checker.py`](scripts/build_web_checker.py)), so it gives the same percentage as the site. Streamlit serves it from the site itself at `/app/static/check/index.html` (on Streamlit Community Cloud: `/~/+/app/static/check/index.html`); the site links to it from *📲 Use it on your phone*.

- **Private:** the message is checked on the phone. The iPhone Shortcut passes it after `#text=`, and a URL fragment is never sent to any server. The text goes to the public website only if you tap "Full analysis on the website (sends the text to the server)": up to 1,500 characters.
- **Instant and offline:** a service worker keeps the page and the model (~3 MB) on the phone after the first visit, so it opens immediately even with no internet or while the Streamlit app is asleep. A new model reaches phones automatically (the service worker carries a hash of every file). Reliable offline use is from the *Add to Home Screen* icon (opened once while online): in a Safari tab, which is where the Shortcut opens it, WebKit may erase a site's saved data after 7 days without the page being opened, so the page asks the browser to keep it (`navigator.storage.persist()`) and tells users to export their marks right away.
- **iPhone-friendly:** "📋 Paste" button, "Add to Home Screen" as its own *Fraud Check* icon, "📤 Warn family" via the iOS share sheet, "The model is wrong" marks kept on the phone and exported as the team's CSV.
- Tested: `browser-extension/tests/phone_check.test.js` opens the real page in jsdom (same percentage as the site, Shortcut links, languages, mistakes) and `tests/test_web_checker.py` checks the copies, the service worker's file list and the link the site gives.

**Check a message in two taps (no copy-paste):**
- **Android:** once the site is installed to the home screen, it appears in the system *Share* menu (Web Share Target in [`static/manifest.json`](static/manifest.json)). Select a message's text in WhatsApp/Telegram/SMS → *Share* → *AI Fraud Detector*: the app opens, analyses the message immediately and scrolls to the verdict. Re-install if it was installed before this feature.
- **iPhone:** iOS doesn't support web share targets, so use a Shortcut in the Share Sheet (*URL Encode* the input → open the offline check page with `#text=<encoded>`); step-by-step instructions are in the app under *📲 Use it on your phone*. The same shortcut can run from Back Tap or the Action button after copying a message. Shortcuts made earlier that open the site with `?text=` keep working.
- Android opens `/?text=...`, which the app analyses on load (the text stays in the URL so a reload analyses it again). Reading notifications automatically is only possible with a native Android app (NotificationListenerService) and not at all on iOS.

## Android app (automatic check of incoming messages)

[`android/`](android/README.md) is a small native Android app that reads incoming notifications from WhatsApp, Telegram, SMS and other messengers (NotificationListenerService), scores each new message **on the phone** with the website's full model (all 6 models, the stacker, the rules and the Latin-letter step; [`scripts/build_android_model.py`](scripts/build_android_model.py) copies the data, the logic is Kotlin), and posts a "⚠️ Looks like fraud" warning. It has **no INTERNET permission**. Compared with the single character model the app ran before, at the default setting ([report](reports/android_model/REPORT_RU.md)): 8 false alarms instead of 28 on 2,242 real ordinary SMS, 123 instead of 119 of the jury test's 130 scams caught (false alarms there 7 instead of 6 of 152), and 91% instead of 28% of machine-made Latin-letter scam copies. If the full model can't be loaded on a phone, the app falls back to the lighter one ([`scripts/export_mobile_model.py`](scripts/export_mobile_model.py)). CI runs unit tests (every score of the Kotlin model matches scikit-learn to <1e-9 on 5,827 texts; Robolectric end-to-end tests of the notification flow), builds the APK, and on a real Android 14 emulator checks that the full model is the one running, sends two scam SMS (Cyrillic and Latin letters) and checks that warnings appear. Download the latest APK from the [`android-latest` release](https://github.com/Ordalinnn/AI-Fraud-Detector/releases/tag/android-latest). iOS doesn't allow apps to read other apps' notifications, so iPhone users use the Share-menu flow above.

## Browser extension

A self-contained Chrome/Edge extension in [`browser-extension/`](browser-extension/) — see its own [README](browser-extension/README.md) for install steps. The check runs entirely on-device and works even without the main web app running. Text leaves the browser only if you press the link "Full analysis on the website": it opens the public website with up to 1,500 characters of the message in the address. It runs the website's own model — the same 6 models and stacker, exported by [`scripts/export_extension_model.py`](scripts/export_extension_model.py) — so a text gets the same percentage on the site and in the extension (checked on 5,000+ texts: identical features, probabilities within 10⁻⁹; both show the same "model xxxxxxxx" id), automatically labels suspicious incoming messages in WhatsApp Web, Telegram Web and Gmail, and checks any selected text via right-click.

## Dataset & models

- **1,398 hand-written training examples** (686 fraud, 712 safe; 672 Russian, 605 English, 121 Kazakh), covering 24+ scam categories: bank/card fraud, delivery/prize scams, fake government notices, relative-in-trouble scams, investment/job offers, tech support scams, romance scams, crypto scams, QR code scams, charity scams, subscription/trial scams, SIM swap, social media account recovery, tax refunds, inheritance scams, global brand impersonation (PayPal, Amazon, Apple, Google), business email compromise, AI-generated deepfake investment videos, fake "verify you're human" checks, unpaid-toll SMS scams, AI voice-cloning family emergency scams, crypto romance ("pig butchering") scams, bank "call us back" schemes, NFC tap scams, landlord impersonation, and marketplace fake-verification scams (a fake buyer on Avito/OLX/Telegram asks the seller to pay for a bogus "item check" before a meetup, then disappears).
  The base examples were written from real, current fraud patterns reported by the [FTC](https://consumer.ftc.gov/scams), the [FBI's 2025 IC3 Internet Crime Report](https://www.ic3.gov/AnnualReport/Reports/2025_IC3Report.pdf), the [FCC's toll-scam advisory](https://www.fcc.gov/consumer-governmental-affairs/how-spot-and-avoid-toll-road-payment-scam-texts), reporting on 2026 AI voice-cloning scams, and Kazakhstan/Russia-specific banking fraud coverage (e.g. fake Kaspi.kz couriers demanding SMS codes, Halyk Bank bonus-phishing SMS, Sberbank "call-back" and NFC-tap schemes). The dataset was then scaled up by systematically varying real bank/service names across each template (e.g. the same "your card is blocked" pattern adapted to Kaspi, Halyk Bank, Sberbank, Tinkoff, VTB, and others) — disclosed here as a standard data-scaling technique, not as independently sourced incidents for each line. See the [Limitations](#limitations--disclaimer) section for what this means for generalization.
- **+400 real SMS** (300 legitimate, 100 spam) from the public [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (CC BY 4.0), added because a model trained only on written examples falsely flagged 12–18% of ordinary real messages. The other half of that corpus (2,574 messages, split by template group) is never trained on and serves as an independent real-message test — see [`scripts/prepare_external_data.py`](scripts/prepare_external_data.py).
- **+195 bank service notifications** ([`data/bank/`](data/bank/), built by [`scripts/make_bank_notifications.py`](scripts/make_bank_notifications.py)): genuine-format codes, purchases, transfers and reminders from Kazakhstan banks in KZ/RU/EN (144 safe), plus look-alike scams in the same format (51 fraud). Added because real bank SMS such as "Ваш код для входа в ForteBank: 4821. Никому не сообщайте его" scored as fraud; on 52 separately written bank messages false alarms fell from 18/31 to 3/31 with all 21 scams still caught, while the 282-message test moved from 96.1 % to 94.7 %. We wrote these 52 messages ourselves. The last 3 of those false alarms were one-time-code notifications, so a message that carries a code and warns you not to share it — while neither asking for the code nor naming an exception such as "except the employee who calls you" — is now capped below the verdict line instead of being called fraud: **3/31 → 0/31 false alarms, all 21 scams still caught** (the rule was written for those 3 errors, so this 0 is not an independent result), and the 2,574 real English messages unchanged (10 false alarms, 293/332 spam caught). The guard also requires a plain message — at most 200 characters, a person or channel (employee, call, chat, WhatsApp) only in a clause that denies something ("even bank staff"), no request, phone number or outside link — because hand-written look-alikes such as "never share the code, only with the security officer who will call you" passed as genuine 19 times out of 24 before (now 0/24, 17/18 genuine variants still recognised, [`data/bank/code_sms_check.csv`](data/bank/code_sms_check.csv)). It matches 24 safe bank notifications and 8 НУЦ notices across every labelled message in this repository and no scam — see [`fraud_logic.is_code_notification`](fraud_logic.py) — see [`reports/bank_notifications/REPORT_RU.md`](reports/bank_notifications/REPORT_RU.md).
- **+402 Kazakhstan scam schemes and genuine look-alikes** ([`data/schemes/`](data/schemes/), built by [`scripts/make_kz_schemes.py`](scripts/make_kz_schemes.py)): RU/KZ templates of the schemes Kazakhstan news reported in 2025–2026 — hacked-friend money requests, "vote for my niece" and "is this you in the photo?" links, fake fines and tax debts on look-alike egov domains, Kazpost fees, fake ЦОН/clinic staff asking for the 1414 code, money-mule offers (193 fraud) — and genuine eGov/1414/ЭЦП/Kazpost/clinic notices and family chat in the same formats (209 safe). Added because on 15 scam messages quoted word for word in Kazakhstan news the model caught 6 and flagged a real 1414 permit-expiry SMS at 99 %. After: **9/15 caught**, real government SMS false alarms 2/2 → 1/2, the jury's 282-message test 94.7% → 96.1% (over 10 other group splits unchanged, 96.7% both — fewer false alarms, a few more misses), real English messages 10 → 12 false alarms of 2,242. The news texts are a test only ([`data/schemes/news_kz_test.csv`](data/schemes/news_kz_test.csv), with sources) — see [`reports/kz_schemes/REPORT_RU.md`](reports/kz_schemes/REPORT_RU.md).
- **+407 family messages and "mum, it's me" scams** ([`data/family/`](data/family/), built by [`scripts/make_family_messages.py`](scripts/make_family_messages.py)): everyday RU/KZ family chat that uses the words scams use — "привет", "пожалуйста", "сегодня", "срочно позвони", shopping, lifts, a plumber's phone number, money paid back or sent for groceries (230 safe) — and the same openers with what makes a scam: money to a card or number now, a new number or page, "don't call, don't tell", an accident, police or hospital, a courier for cash, the code from an SMS, "I sent you money by mistake, send it back", a bill or gift link (177 fraud). Added because a child's text "Мама, привет! Я сегодня задержусь на тренировке, приду к восьми. Купи, пожалуйста, хлеб." scored 61 % (high risk) and "Мам, срочно перезвони… по поводу дачи" 90 %. On 70 family messages written separately ([`data/family/family_test.csv`](data/family/family_test.csv), never trained on): **false alarms 2/42 → 0/42** (61 % → 0.3 %, 90 % → 32 %), relative-in-trouble scams caught 24/24 → 24/24; over 10 group splits 96.70% → 96.88%, but the jury's 282-message split 96.1% → 95.0% (3 borderline English safe messages now flagged); news written scams 9 → 10/15, call phrases 12 → 11/13, real government SMS false alarms 1/2 → 0/2; real English messages 12 → 8 false alarms of 2,242 — see [`reports/family/REPORT_RU.md`](reports/family/REPORT_RU.md).
- **Tried, not added: remote access and card rental** ([`data/schemes/remote_access_train.csv`](data/schemes/remote_access_train.csv), built by [`scripts/make_remote_access_messages.py`](scripts/make_remote_access_messages.py)): a fake bank or support "specialist" asking to install AnyDesk/RustDesk/TeamViewer or to turn on screen sharing, and renting out a bank card, with genuine look-alikes (screen sharing at work and school, IT staff, rent ads, salary to a card). On 60 RU/KZ messages written first ([`data/schemes/remote_access_test.csv`](data/schemes/remote_access_test.csv)) the live model catches 22/28 such scams with 3/28 false alarms. Training on the file gave 25/28 with 0/28, but all 11 versions tried were worse on the messages from Kazakhstan news: 10 caught fewer scams, one caught the same number with a new false alarm (the final version over 5 other model seeds: 10.8 → 8.6 of 15), so by the selection rule written in advance the file is **not** in training — see [`reports/remote_access/REPORT_RU.md`](reports/remote_access/REPORT_RU.md).
- **Anti-fraud warnings get a note, not a new verdict.** Police, bank and school warnings ("МВД предупреждает: никогда не сообщайте код из SMS") use the scam vocabulary, so the model flags 47 of 58 hand-written ones — and also catches 56 of 58 scams that open the same way ("Осторожно, мошенники! …назовите код нашему специалисту"). A rule that marked warnings as safe let through 5 of 10 fresh look-alike scams it had not been tuned on, turning caught scams into misses, so it was dropped. Instead [`fraud_logic.has_warning_language`](fraud_logic.py) only spots warning language and the site, the extension, the phone page and the pilot bot keep the score and add the one test that does tell them apart: a real warning asks for nothing (no transfer, code, link, app or call). The note appears on 54/58 warnings and on none of the ~5,500 labelled messages in this repository — see [`reports/warnings/REPORT_RU.md`](reports/warnings/REPORT_RU.md) and [`data/schemes/warnings_check.csv`](data/schemes/warnings_check.csv).
- **Stacked 6-model ensemble**: Logistic Regression, Random Forest, Gradient Boosting (on the 25 hand-engineered features), TF-IDF + Multinomial Naive Bayes and character n-grams + Logistic Regression (on raw text), plus a one-hidden-layer neural network on the same character n-grams, all combined by a logistic-regression stacker — see [`fraud_model.py`](fraud_model.py).
- **Neural network member (branch `neural-mlp-member`, 31.10.2026)**: a one-hidden-layer MLP (16 ReLU units) on the 5,000 most informative character n-grams, the 6th stacker input. Chosen out-of-fold on the training part only ([`scripts/select_neural_member.py`](scripts/select_neural_member.py)); full 5-vs-6 comparison, including where it is worse (real English SMS false alarms 7 → 10 of 2,242): [`reports/neural_member/REPORT_RU.md`](reports/neural_member/REPORT_RU.md).
- **Evaluation**: every accuracy number in the app (the folded "For specialists" section) comes from one template-grouped held-out test, the same for every model: the jury's 282 hand-written messages, which stay fixed when training data is added (real SMS, bank notifications, the Kazakhstan-schemes and the family-messages files are training-only). The full jury evaluation (same-test comparison with McNemar tests, per-language metrics, never-seen scam types, real messages, calibration and threshold costs) is reproducible with `python scripts/run_jury_evaluation.py`; results and charts are in [`reports/jury_evaluation/`](reports/jury_evaluation/). To test on your own collected messages: `python scripts/run_jury_evaluation.py --real data/real/your_file.csv` (columns `text,label[,language]`, template in [`data/real/`](data/real/)).

## Robustness to disguised text

Scammers write "к0д", mix Latin look-alike letters into Russian words ("зaблoкирoвана"), spell words out ("к о д ы") or insert invisible characters so that filters don't recognise the words. [`text_normalize.py`](text_normalize.py) undoes this before any model reads a message, identically on the site, in the Android app and in the extension (one golden file of 352 texts, 0 differences across Python, Kotlin and JavaScript). Domains are still read from the original text, so a look-alike domain ("kаspi.kz" with a Cyrillic "а") stays flagged, and disguised text is shown to the user as a warning sign of its own.

On the jury's test split, scam messages disguised by a program ([`scripts/eval_obfuscation.py`](scripts/eval_obfuscation.py), [report](reports/obfuscation_2026-12-23/REPORT_RU.md) of 23.12.2026; the [October report](reports/obfuscation/REPORT_RU.md) is about the earlier 5-model system; shipped 6-model recipe, trained without the test messages, one split, one seed): Latin look-alikes 67% → 95% caught, invisible characters 78% → 95%, spelled-out words 90% → 94%, fullwidth characters 45% → 95%, all together 65% → 95%. Accuracy on undisguised messages stays 95.0%, with one more false alarm on the test (6 → 7 of 152) and on real SMS (8 → 9 of 2,242). Digits for letters other than 0 ("3" for "з") are deliberately not undone (it would break real numbers) and remain a gap: 87% caught.

## Russian and Kazakh written in Latin letters

People often write Russian and Kazakh in Latin letters: an SMS in Latin letters holds 160 characters instead of 70, Kazakh is moving to a Latin alphabet (2021 version), and some phones have no Cyrillic keyboard. The models learned from Cyrillic and English text only, so "Vasha karta zablokirovana, srochno soobshchite kod" read to them almost like an unknown language. [`translit.py`](translit.py) turns such a message back into Cyrillic before the rules and the models read it. It converts only when the message's Latin words are mostly common Russian or Kazakh words. English messages, links, @names and brand names (Kaspi, WhatsApp…) stay as they are. No training message is converted, so the trained models are the same as before; the extension and the phone page run the same step (`normalize.js`), and so does the Android app (`Translit.kt`), all checked against Python on 3,717 texts.

Tested on mechanical Latin-letter copies of the test sets (six spellings; two of them were never used while the step was built; [`scripts/eval_latin_script.py`](scripts/eval_latin_script.py), [report](reports/latin_script/REPORT_RU.md)): scam copies caught 45% → 90% (273 → 547 of 606; the same messages in Cyrillic: 94%); average over 5 other model seeds 44% → 90%. In the two spellings never used during development: 32% → 89%. False alarms on genuine copies went from 1.3% to 4.3% (Cyrillic originals: 3.8%), because the old system barely read Latin-letter text at all. The one-time-code check and the warning note read the converted text too, so a bank's code SMS in Latin letters is recognised like the Cyrillic one. On every original test set, results are unchanged and no message was converted, including the 2,574 real English SMS. The copies are made by our program from team-written messages, so real Latin-letter messages may be harder.

## Learning from mistakes and the user study

- **"This is a mistake"** on the site, in the extension (popup and the in-page panel) and in the Android app. Reports stay on the user's device and are exported as CSV in the team's real-message format, so testers' files go straight into `python scripts/import_mistakes.py` and `python scripts/run_jury_evaluation.py --real data/real/collected_mistakes.csv` — see [`data/real/README.md`](data/real/README.md).
- **User study kit** ([`docs/user_study/`](docs/user_study/README.md)): does the system help *people* spot scams? 20 new messages, printable sheets with and without the system's real hint (including its 4 mistakes on these messages, to measure over-reliance), counterbalanced A/B design, and an analysis script with a paired test.
- **Federated learning simulation** ([`scripts/eval_federated.py`](scripts/eval_federated.py), [report](reports/federated/REPORT_RU.md)): 3 simulated banks train the character n-gram model together with FedAvg and share only weights, never messages. When each bank sees only its own scam families, a bank alone reaches 84.1% accuracy and catches 62.2% of scam types it never saw; federated: 93.0% and 90.8%, the same as pooling all data (92.9% / 90.6%).
- **An idea tested and not shipped:** judging the last 3 messages from one sender together catches more scams split into pieces, but adds false alarms and misses scams that follow ordinary messages — [report](reports/conversation_window/REPORT_RU.md).
- **Is the risk percentage honest?** Measured with nested cross-validation on the training messages (the whole system retrained in each fold): calibration error about 1.3 points. A "temperature" correction made it no better on held-out folds or on the jury test, so it was not shipped — [report](reports/calibration/REPORT_RU.md).

## Limitations & disclaimer

This is an educational prototype, not a certified security product:

- Many training examples were created by swapping the bank/service name into the same template, so the model may have learned those specific names more than genuinely new phrasing — see [Dataset & models](#dataset--models) above.
- Ordinary cross-validation accuracy would look inflated because many training examples are very similar to each other, so our tests split the 1,398 written messages by template group. The training files added later are outside this rule: with the weights used for the split, two of the 282 test messages have near-copies in the bank file (similarity 0.60 and 0.70), none in the other files.
- The real-message test is English only (UCI corpus). Kazakh is the weakest language (121 examples) and romance/investment scams are the hardest never-seen types — see the jury report for exact numbers.
- It only analyzes text — it can't detect voice, video, or real-time deception cues.
- **Always verify suspicious messages through an official source. Never share codes, passwords, CVVs, or card numbers based on any single tool's output, including this one.**

## Privacy

- The website checks text on the computer that runs it. If you run it on your own laptop, the text stays there. The public copy runs on a cloud server (Streamlit Community Cloud), so that server receives the text you type or paste. The text goes to one more service, Anthropic, only when you click **Deep AI Analysis** (see [Features](#features) and [Configuration](#configuration) above); it's opt-in per message.
- History is **per-browser-session**, not shared across visitors: each session gets its own file under `session_data/` (named with a random session id), so on a multi-user deployment no one can see another visitor's analyzed messages. Nothing in `session_data/` is committed to the git repository (it's in `.gitignore`). Only the first 70 characters of a message are stored, with its time and result, and the page says so under "My checks". Retention is bounded: a session keeps only its newest 50 checks, and history files untouched for 30 days are deleted the next time anyone opens the site.
- The browser extension, the offline phone page and the Android app check messages on the device. Their link "Full analysis on the website" sends the message to the public website, only when you press it: up to 1,500 characters from the extension and the phone page, the whole message from the Android app. The Android app also keeps its last 20 alerts and up to 500 messages you marked as mistakes, with their text, on the phone until you clear them.
- The browser extension keeps message text in two places, both in the browser on your computer. (1) The last text you checked in the popup or by right-click, with its result, so the popup can show it again: only in the browser's memory (`chrome.storage.session`), until you press **Clear text and result** in the popup or close the browser. Chrome older than 102 has no such storage, so there it is not kept at all. Versions up to 1.6.2 kept it on disk; the new version deletes that copy. (2) The messages you marked as mistakes, on disk (`chrome.storage.local`): up to 500, the first 2,000 characters of each, until you press **Clear** under "Marked mistakes" or remove the extension.
- Data submitted via the "Was this result accurate?" feedback buttons is aggregated into a single shared `feedback.json` (also gitignored) used only to help improve the model — unlike history, this is intentionally cross-session since its whole purpose is building a better training set, and it's never displayed back to any user. A row holds **the first 200 characters of the message**, its result, your answer, the time and the random session id; the note under the buttons says what is stored and for how long, in all three languages. **Clear history** under "My checks" deletes your session's rows too, until you close or reload the page: after that the site no longer knows which rows are yours. Rows older than 30 days are deleted the next time anyone opens the site or answers, and the file is capped at the newest 5,000 rows.
- CSV exports (batch results and history) neutralize spreadsheet-formula-injection payloads (e.g. text starting with `=`, `+`, `-`, `@`) so opening an export in Excel/Sheets can't execute a formula from analyzed message text.

## License

Copyright © 2026 Ordalin Nurassyl. **All rights reserved** — this is not an open-source licence. The repository is public so the project can be viewed, evaluated and its results reproduced; any other use of the code, the trained models or the project's datasets needs the copyright holder's written permission. See [`LICENSE`](LICENSE). Third-party data (UCI SMS Spam Collection, CC BY 4.0), the Kazakh speech model (Apache-2.0, [`models/licenses/`](models/licenses/whisper-base-kk-ct2/)) and libraries keep their own licences.
