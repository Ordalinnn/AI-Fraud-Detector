# Offline demo on the jury laptop

The jury table may have no Wi-Fi. Prepare the laptop the day before, while it
still has internet. Then prove that the demo works with the network blocked.

## What works offline

| Part | Offline? | Needs |
|---|---|---|
| Text check (site, KZ/RU/EN), risk %, highlighted reasons | yes | nothing to download: `models/site_model.pkl.gz` is in the repo |
| Phone check page `static/check`, browser extension popup, Android app | yes | already offline by design |
| Voice ru/en (Whisper `small`) | yes, after caching | ~486 MB from the Hugging Face Hub (`Systran/faster-whisper-small`) |
| Voice kk (Kazakh fine-tune) | yes, after caching | ~65 MB from this project's GitHub release, SHA-256 checked |
| Deep AI Analysis (Claude API) | **no** | internet + API key. Say "online-only" and skip it |
| Extension inside WhatsApp Web / Telegram Web | **no** | those sites need internet. Show the popup or the phone page instead |

## Steps (with internet, the day before)

1. Use **Python 3.12** (`runtime.txt`), the version the project is tested with.
2. Install the dependencies:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Cache the models:
   ```bash
   python scripts/prepare_offline_demo.py --dry-run   # shows what is missing and its size
   python scripts/prepare_offline_demo.py             # downloads into the caches the app uses
   ```
   - On a weak laptop, use the smaller ru/en model. Set the variable **both now and when you start the app**: `set WHISPER_MODEL=base` on Windows, `export WHISPER_MODEL=base` on macOS/Linux.
   - Kazakh voice always uses the Kazakh fine-tune.
4. Prove that it works offline:
   ```bash
   python scripts/offline_selfcheck.py
   ```
   - The check blocks every non-loopback connection and DNS lookup and sets `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`.
   - Then it scores five demo messages with the real model and loads each cached voice model in a child process.
   - The voice models are run on a **one-second test tone, not on speech**. `OK` means "the model loads and the pipeline runs". It says nothing about how well speech is recognised.
   - `RESULT: PASS` means the text demo needed no network.
   - Every voice line must say `OK`. `NOT CACHED` means: run step 3 again. `CRASH` means: see "If voice crashes" below.
5. Turn Wi-Fi **off** and run the self-check once more. Then start the app the way you will at the table:
   ```bash
   streamlit run app.py --server.headless true
   ```
   - Open http://localhost:8501. Streamlit's usage statistics are already off in `.streamlit/config.toml`.
   - Try one message per language and one voice recording per language.

## Copy to another laptop

The voice models can travel inside the project folder, for example on a USB
stick. The other laptop then downloads no models.

1. On this laptop, copy the models from the caches into `models/voice/` (568 MB: Whisper `small` 486 MB, Kazakh 81 MB):
   ```bash
   python scripts/prepare_offline_demo.py --bundle
   ```
2. Put the licence files next to the Kazakh model. It is under Apache-2.0, so the licence text and the notice must travel with every copy; `--bundle` does not copy them:
   ```bash
   cp models/licenses/whisper-base-kk-ct2/* models/voice/whisper-base-kk-ct2/      # Windows cmd: copy, with \ instead of /
   ```
3. Copy the whole project folder, **without** `.venv` and `.venv312`: they do not work after copying to another computer. The rest is about 0.6 GB.
4. On the other laptop, install Python 3.12 and the libraries (step 2 of "Steps" above). This needs internet once.
5. Run `python scripts/offline_selfcheck.py` there. Both voice lines must say `OK` and `loaded from project folder`. `FAIL ... damaged copy` means: copy that model folder again.

`models/voice/` is not in git (GitHub refuses files over 100 MB), so `git clone` does not bring the models. When the folder is missing or incomplete, the app uses the caches as before.

## If voice crashes

Symptom: the process dies with exit code `0xc0000005` as soon as a Whisper model is loaded.

- **Cause:** an old Microsoft C++ runtime on the laptop, not the Python version. On the test machine `C:\Windows\System32\msvcp140.dll` was version 14.28. CTranslate2 4.9.4 crashed with it on Python 3.12.10 **and** 3.14.4, and worked on both once a newer copy (14.51, shipped inside scikit-learn) was loaded first.
- **In the code:** `speech.load_model` now imports scikit-learn first on Windows, so the newer copy is used.
- **On the laptop:** if it still crashes, install the current "Microsoft Visual C++ Redistributable (x64)" from Microsoft. We did not do this on the test machine.

## What was checked on 22.12.2026

Windows 10, Python 3.12.10, network blocked by the self-check:

| Part | Result |
|---|---|
| Text model, 5 demo messages (ru, kk, en) | OK, all five verdicts right, no network attempt by the text pipeline |
| Kazakh voice model | OK after the fix above; before it, `CRASH`. The self-check ran it on a test tone |
| Kazakh voice model on speech | One 7-second **synthetic** clip: the Windows Russian voice reading a Kazakh sentence. The key words came through ("банктен", "қызметте", "смс кодты айтыңыз"), the greeting was garbled. This is not an accuracy measurement |
| Russian/English voice (Whisper `small`), checked 23.12.2026 | OK with empty caches, both models loaded from `models/voice/`. Four **synthetic** phrases (ru and en, one scam and one safe each) got the right verdict, no network attempt. This is not an accuracy measurement |
| The project folder on a second laptop | **Not checked** |
| Real human recordings, any language | **Not checked**: there are none in `data/voice/` |
| Wi-Fi physically off, voice through the site's own screen | **Not checked** |

## At the table

- Start the app **before** the jury arrives. The first voice request loads the model, which takes several seconds.
- Keep a short list of demo messages in a text file and paste from it. Typing live is slow and error-prone.
- If voice fails, use the text box. If the laptop fails, the phone check page (`static/check`) and the Android APK work with no network at all.
