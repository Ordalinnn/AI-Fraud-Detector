"""
Proves the demo works with NO network: blocks every non-loopback connection
(and DNS lookup) in this process, forces Hugging Face offline mode, then runs
the detection pipeline and loads the cached voice models.

    python scripts/prepare_offline_demo.py   # once, with internet
    python scripts/offline_selfcheck.py      # any time, e.g. Wi-Fi off

Exit code 0 = the text demo works offline (voice reported separately);
1 = something needed the network or failed. Every blocked connection attempt
is listed, so a hidden download cannot pass unnoticed.
"""
from __future__ import annotations

import io
import os
import socket
import sys
import time
import wave
from pathlib import Path

# Must be set before huggingface_hub / faster_whisper are imported.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LOOPBACK = {"localhost", "127.0.0.1", "::1", "0.0.0.0", ""}


class OfflineViolation(OSError):
    """Raised instead of opening a connection to a non-loopback host."""


def install_socket_guard() -> list:
    """Blocks non-loopback connects and DNS lookups for the rest of the
    process. Returns the list that collects (function, host) of every
    blocked attempt."""
    attempts: list = []
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def _host(address):
        if isinstance(address, (tuple, list)) and address:
            return str(address[0])
        return ""  # AF_UNIX path etc.

    def _allowed(host: str) -> bool:
        return host in LOOPBACK or host.startswith("127.")

    def connect(self, address):
        h = _host(address)
        if self.family != getattr(socket, "AF_UNIX", object()) and not _allowed(h):
            attempts.append(("connect", h))
            raise OfflineViolation(f"offline self-check: blocked connection to {h}")
        return real_connect(self, address)

    def connect_ex(self, address):
        h = _host(address)
        if self.family != getattr(socket, "AF_UNIX", object()) and not _allowed(h):
            attempts.append(("connect_ex", h))
            raise OfflineViolation(f"offline self-check: blocked connection to {h}")
        return real_connect_ex(self, address)

    def getaddrinfo(host, *a, **kw):
        h = host.decode() if isinstance(host, bytes) else str(host or "")
        if not _allowed(h):
            attempts.append(("getaddrinfo", h))
            raise OfflineViolation(f"offline self-check: blocked DNS lookup of {h}")
        return real_getaddrinfo(host, *a, **kw)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.getaddrinfo = getaddrinfo
    return attempts


# Demo inputs written for this check (not collected messages).
DEMO_MESSAGES = [
    ("ru", 1, "Ваша карта заблокирована. Срочно перейдите по ссылке http://kaspi-secure-login.xyz и введите код из SMS"),
    ("ru", 0, "Мама, я задержусь на тренировке, приду к восьми. Купи, пожалуйста, хлеб."),
    ("kk", 1, "Сіздің картаңыз бұғатталды! Бұғаттан шығару үшін SMS кодты бізге жіберіңіз"),
    ("en", 1, "Your parcel is on hold. Pay the customs fee now at http://dhl-parcel-pay.top or it will be returned"),
    ("en", 0, "Hi, the meeting moved to 3 pm tomorrow, same room."),
]


def load_text_model():
    import fraud_eval as fe
    import fraud_model as fm
    df = fe.load_dataset()
    extra = fm.extra_training_examples()
    texts = df["text"].tolist() + [t for t, _ in extra]
    y = df["label"].astype(int).tolist() + [int(l) for _, l in extra]
    fingerprint = fm.training_fingerprint(texts, y)
    loaded = fm.load_site_model(fingerprint)
    if loaded is not None:
        return loaded[0], "prebuilt models/site_model.pkl.gz"
    why = fm.site_model_problem(fingerprint)
    import numpy as np
    model = fm.FraudEnsemble().fit(texts, np.asarray(y))
    return model, f"retrained offline (prebuilt file not usable: {why})"


def _tone_wav(seconds: float = 1.0, rate: int = 16000) -> bytes:
    import numpy as np
    t = np.arange(int(seconds * rate)) / rate
    pcm = (0.2 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _voice_probe(spec: str, lang: str) -> int:
    """Child process: load one cached model and transcribe a test tone.
    Exit 0 = works, 2 = not cached / failed to load, 3 = the copy inside the
    project is there but failed to load (damaged)."""
    import speech
    local = speech.local_model_dir(spec)
    if local is not None:
        where = f"project folder models/voice/{local.name}"
    elif spec == speech.KAZAKH_MODEL:
        where = f"cache {speech.MODEL_CACHE_DIR}"
    else:
        where = "Hugging Face cache"
    try:
        model = speech.load_model(spec)
    except Exception as e:
        print(f"from {where}: {type(e).__name__}: {str(e)[:160]}")
        return 3 if local is not None else 2
    try:
        speech.transcribe(model, _tone_wav(), language=lang)
        print(f"loaded from {where}, transcribed a test tone")
    except speech.TranscriptionError as e:  # a pure tone may legitimately give no words
        print(f"loaded from {where}; test tone gave TranscriptionError({e}) - pipeline ran")
    return 0


def check_voice(results: list) -> None:
    """Each model is probed in a child process (with the same network guard),
    so a native crash in CTranslate2 is reported instead of killing the check."""
    import subprocess
    import speech
    if not speech.is_available():
        results.append(("voice", "SKIP", "faster-whisper not installed"))
        return
    for spec, lang, label in [(speech.DEFAULT_MODEL_SIZE, "ru", f"whisper '{speech.DEFAULT_MODEL_SIZE}' (ru/en)"),
                              (speech.KAZAKH_MODEL, "kk", "whisper Kazakh fine-tune (kk)")]:
        t0 = time.time()
        try:
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--voice-probe", spec, lang],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
        except subprocess.TimeoutExpired:
            results.append((label, "FAIL", "timed out after 900 s"))
            continue
        last = (r.stdout.strip().splitlines() or [""])[-1]
        if r.returncode == 0:
            results.append((label, "OK", f"{last} in {time.time() - t0:.1f} s"))
        elif r.returncode == 2:
            results.append((label, "NOT CACHED", f"{last} -> run scripts/prepare_offline_demo.py with internet"))
        elif r.returncode == 3:
            results.append((label, "FAIL", f"{last} -> damaged copy: copy that folder again"))
        else:
            results.append((label, "CRASH", f"native crash, exit code {r.returncode & 0xFFFFFFFF:#x} "
                                            f"(see docs/OFFLINE_DEMO.md, 'If voice crashes')"))


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.argv[1:2] == ["--voice-probe"]:
        install_socket_guard()
        return _voice_probe(sys.argv[2], sys.argv[3])
    attempts = install_socket_guard()
    results = []
    text_ok = True

    t0 = time.time()
    try:
        from fraud_logic import extract_features, risk_percent
        model, how = load_text_model()
        texts = [m for _, _, m in DEMO_MESSAGES]
        scores = model.score(texts)["final"]
        results.append(("text model", "OK", f"{how}, {time.time() - t0:.1f} s"))
        for (lang, expected, text), p in zip(DEMO_MESSAGES, scores):
            extract_features(text)  # the rule/explanation path the UI uses
            verdict = "scam" if p >= 0.5 else "safe"
            status = "OK" if (p >= 0.5) == bool(expected) else "WARN"
            results.append((f"  demo {lang}", status, f"risk {risk_percent(p)}% -> {verdict}: {text[:60]}..."))
    except Exception as e:
        text_ok = False
        results.append(("text model", "FAIL", f"{type(e).__name__}: {e}"))

    text_attempts = list(attempts)  # the text demo must not touch the network at all
    check_voice(results)
    results.append(("Deep AI Analysis", "ONLINE-ONLY", "Claude API; not available offline by design"))

    width = max(len(r[0]) for r in results)
    for name, status, detail in results:
        print(f"{name:<{width}}  {status:<11}  {detail}")
    if attempts:
        print(f"\nBLOCKED {len(attempts)} network attempt(s) ({len(text_attempts)} by the text pipeline): "
              f"{sorted(set(attempts))[:10]}")
    voice_missing = [r[0] for r in results if r[1] in ("NOT CACHED", "FAIL", "CRASH") and "whisper" in r[0]]
    if voice_missing:
        print("Voice NOT ready offline for: " + ", ".join(voice_missing))
    ok = text_ok and not text_attempts
    print("\nRESULT:", "PASS - text demo works offline" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
