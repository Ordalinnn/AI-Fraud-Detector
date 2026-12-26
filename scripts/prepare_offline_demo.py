"""
Caches everything the demo needs, so it runs on a laptop with no internet
(INFOMATRIX jury table, a classroom without Wi-Fi).

    python scripts/prepare_offline_demo.py               # cache everything
    python scripts/prepare_offline_demo.py --dry-run     # only show what/size
    python scripts/prepare_offline_demo.py --max-mb 300  # skip bigger downloads
    python scripts/prepare_offline_demo.py --bundle      # + copy into the project
    python scripts/offline_selfcheck.py                  # then prove it works offline

What the demo needs and where it comes from (the same sources the app uses -
nothing new is downloaded from anywhere else):

  text model    models/site_model.pkl.gz - already in the repository, no
                download. If it does not match the installed library
                versions, the app retrains it (~30 s) - also offline.
  voice ru/en   faster-whisper "<WHISPER_MODEL>" (default "small"), from the
                Hugging Face Hub repo faster-whisper itself uses
                (Systran/faster-whisper-<size>), into the HF cache
                (~/.cache/huggingface/hub, or $HF_HOME).
  voice kk      the Kazakh fine-tune (speech.KAZAKH_MODEL_URL, this
                project's GitHub release), checked against the pinned
                SHA-256 and unpacked into speech.MODEL_CACHE_DIR.

--bundle also copies the voice models from those caches into models/voice/
(not in git), where speech.py looks first. The project folder can then be
copied to another computer and voice works there with no model download.

Not cacheable: "Deep AI Analysis" (Claude API) is online-only by design; the
app hides/fails it gracefully and everything else keeps working.

The script calls speech.ensure_kazakh_model() / faster_whisper itself, so the
files land exactly where the app looks for them.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import speech  # noqa: E402


def _mb(n_bytes: int | None) -> str:
    return "unknown size" if n_bytes is None else f"{n_bytes / 1e6:.0f} MB"


def whisper_repo(size: str) -> str:
    """The Hub repo faster-whisper downloads for a size name."""
    try:
        from faster_whisper.utils import _MODELS  # size name -> repo id
        return _MODELS.get(size, size)
    except Exception:
        return size if "/" in size else f"Systran/faster-whisper-{size}"


def whisper_size_bytes(size: str) -> int | None:
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(whisper_repo(size), files_metadata=True)
        return sum(int(s.size or 0) for s in info.siblings)
    except Exception:
        return None


def whisper_cached(size: str) -> bool:
    try:
        from faster_whisper import download_model
        download_model(size, local_files_only=True)
        return True
    except Exception:
        return False


def _download_whisper(size: str) -> None:
    from faster_whisper import download_model
    download_model(size)  # the same call WhisperModel(size) makes, into the HF cache


def kazakh_size_bytes() -> int | None:
    try:
        req = urllib.request.Request(speech.KAZAKH_MODEL_URL, method="HEAD")
        with urllib.request.urlopen(req, timeout=20) as r:  # noqa: S310 - fixed https URL
            n = r.headers.get("Content-Length")
            return int(n) if n else None
    except Exception:
        return None


def kazakh_cached() -> bool:
    return (Path(speech.MODEL_CACHE_DIR) / speech.KAZAKH_MODEL_DIR / "model.bin").exists()


def cached_model_folder(spec: str) -> Path:
    """The folder of an already cached model (never the project's own copy)."""
    if spec == speech.KAZAKH_MODEL:
        return speech.ensure_kazakh_model(speech.MODEL_CACHE_DIR)
    from faster_whisper import download_model
    return Path(download_model(spec, local_files_only=True))


def bundle_model(spec: str, source: Path) -> Path:
    """Copies a cached model into models/voice/. The copy gets its real name
    only when every file is there, so an interrupted one is never used."""
    target = speech.local_model_path(spec)
    if target is None:
        raise ValueError(f"'{spec}' is a path or repo id; only plain size names can be bundled")
    if speech.is_complete_model(target):
        return target
    partial = target.with_name(target.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)  # left by an interrupted copy
    partial.mkdir(parents=True)
    for pattern in ("*.json", "vocabulary.txt", "model.bin"):
        for src in sorted(source.glob(pattern)):
            shutil.copyfile(src, partial / src.name)  # follows the HF cache's links: real files
            if (partial / src.name).stat().st_size != src.stat().st_size:
                raise OSError(f"{src.name} was not copied completely")
    if not speech.is_complete_model(partial):
        raise OSError(f"the cached model in {source} is incomplete")
    if target.exists():
        shutil.rmtree(target)  # an incomplete model, replaced by the full copy
    partial.rename(target)
    return target


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--whisper-size", action="append", default=None,
                    help=f"Whisper size(s) for ru/en voice (default: $WHISPER_MODEL or "
                         f"'{speech.DEFAULT_MODEL_SIZE}'). Repeat to cache several.")
    ap.add_argument("--no-kazakh", action="store_true", help="skip the Kazakh voice model")
    ap.add_argument("--no-voice", action="store_true", help="skip all voice models (text-only demo)")
    ap.add_argument("--max-mb", type=float, default=None,
                    help="skip any download bigger than this (or of unknown size)")
    ap.add_argument("--dry-run", action="store_true", help="show what would be downloaded, download nothing")
    ap.add_argument("--bundle", action="store_true",
                    help="also copy the voice models into models/voice/, to move the project to another computer")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ok = True
    site = ROOT / "models" / "site_model.pkl.gz"
    print(f"[text ] {site.relative_to(ROOT)}: {'present' if site.exists() else 'MISSING (app will retrain offline)'}")

    if args.no_voice:
        print("[voice] skipped (--no-voice)")
        return 0
    if not speech.is_available():
        print("[voice] faster-whisper is not installed: pip install -r requirements.txt")
        return 1

    jobs = []
    for size in args.whisper_size or [speech.DEFAULT_MODEL_SIZE]:
        jobs.append((size, f"whisper '{size}' (ru/en) from {whisper_repo(size)}",
                     lambda s=size: whisper_cached(s), lambda s=size: whisper_size_bytes(s),
                     lambda s=size: _download_whisper(s)))
    if not args.no_kazakh:
        jobs.append((speech.KAZAKH_MODEL, "whisper Kazakh fine-tune (kk) from the project's GitHub release",
                     kazakh_cached, kazakh_size_bytes, speech.ensure_kazakh_model))

    for spec, name, is_cached, size_of, fetch in jobs:
        local = speech.local_model_dir(spec)
        if local is not None:
            print(f"[voice] {name}: already in the project folder, models/voice/{local.name}")
            continue
        if is_cached():
            print(f"[voice] {name}: already cached")
        else:
            n = size_of()
            print(f"[voice] {name}: not cached, {_mb(n)}")
            if args.dry_run:
                continue
            if args.max_mb is not None and (n is None or n > args.max_mb * 1e6):
                print(f"        skipped: larger than --max-mb {args.max_mb:g} (or size unknown)")
                ok = False
                continue
            try:
                fetch()  # downloads into the cache the app uses (loading is checked by offline_selfcheck.py)
                print("        cached")
            except Exception as e:  # network down, checksum mismatch...
                print(f"        FAILED: {type(e).__name__}: {e}")
                ok = False
                continue
        if args.bundle and not args.dry_run:
            try:
                target = bundle_model(spec, cached_model_folder(spec))
                print(f"        copied into the project folder, models/voice/{target.name}")
            except Exception as e:  # disk full, incomplete cache...
                print(f"        COPY FAILED: {type(e).__name__}: {e}")
                ok = False

    if args.bundle and speech.LOCAL_MODELS_DIR.is_dir():
        total = sum(p.stat().st_size for p in speech.LOCAL_MODELS_DIR.rglob("*") if p.is_file())
        print(f"\nmodels/voice: {_mb(total)}. To move the demo, see 'Copy to another laptop' in docs/OFFLINE_DEMO.md")
    print("\nNext: python scripts/offline_selfcheck.py   (runs with the network blocked)")
    if os.environ.get("WHISPER_MODEL"):
        print(f"Note: WHISPER_MODEL={os.environ['WHISPER_MODEL']} - set the same value when you run the app.")
    return 0 if ok or args.dry_run else 1


if __name__ == "__main__":
    raise SystemExit(main())
