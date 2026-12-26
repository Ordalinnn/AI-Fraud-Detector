"""
Voice models inside the project folder (models/voice/): speech.py uses a
complete copy first and otherwise behaves as if the folder did not exist.
Tiny dummy files only - no real model, no download.
"""
import importlib.util
from pathlib import Path

import pytest

import speech

_spec = importlib.util.spec_from_file_location(
    "prepare_offline_demo", Path(__file__).resolve().parent.parent / "scripts" / "prepare_offline_demo.py")
prepare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prepare)

FILES = ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")


def make_model(folder, files=FILES):
    folder.mkdir(parents=True)
    for name in files:
        (folder / name).write_bytes(b"dummy")
    return folder


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    """(project models folder, cache folder), the cache holding a Kazakh model."""
    local, cache = tmp_path / "project" / "models" / "voice", tmp_path / "cache"
    monkeypatch.setattr(speech, "LOCAL_MODELS_DIR", local)
    monkeypatch.setattr(speech, "MODEL_CACHE_DIR", cache)

    def no_download(*a, **k):
        raise AssertionError("tried to download")
    monkeypatch.setattr(speech.urllib.request, "urlretrieve", no_download)
    make_model(cache / speech.KAZAKH_MODEL_DIR)
    return local, cache


def test_complete_local_folder_wins_over_the_cache(dirs):
    local, _ = dirs
    small = make_model(local / "whisper-small")
    kazakh = make_model(local / "whisper-base-kk-ct2", ("model.bin", "config.json", "tokenizer.json", "vocabulary.json"))
    assert speech.resolve_model("small") == str(small)
    assert speech.resolve_model(speech.KAZAKH_MODEL) == str(kazakh)
    assert speech.resolve_model("base") == "base"  # another size is not affected


@pytest.mark.parametrize("bad", FILES)
@pytest.mark.parametrize("how", ["missing", "empty"])
def test_incomplete_local_folder_is_ignored(dirs, bad, how):
    local, cache = dirs
    for name in ("whisper-small", "whisper-base-kk-ct2"):
        make_model(local / name)
        (local / name / bad).unlink() if how == "missing" else (local / name / bad).write_bytes(b"")
    assert speech.resolve_model("small") == "small"
    assert speech.resolve_model(speech.KAZAKH_MODEL) == str(cache / "whisper-base-kk-ct2")


def test_without_the_folder_nothing_changes(dirs, tmp_path):
    local, cache = dirs
    assert not local.exists()
    own = make_model(tmp_path / "my-model")
    for spec in ("small", "large-v3", "Systran/faster-whisper-base", str(own)):
        assert speech.resolve_model(spec) == spec
    assert speech.resolve_model(speech.KAZAKH_MODEL) == str(cache / "whisper-base-kk-ct2")
    assert not local.exists()


def test_explicit_cache_dir_skips_the_local_folder(dirs):
    local, cache = dirs
    make_model(local / "whisper-base-kk-ct2")
    assert speech.ensure_kazakh_model(cache) == cache / "whisper-base-kk-ct2"


def test_load_model_passes_the_local_folder_to_whisper(dirs, monkeypatch):
    faster_whisper = pytest.importorskip("faster_whisper")
    local, _ = dirs
    small = make_model(local / "whisper-small")
    monkeypatch.setattr(faster_whisper, "WhisperModel", lambda path, **kwargs: path)
    assert speech.load_model("small") == str(small)
    assert speech.load_model("base") == "base"


def test_interrupted_bundle_copy_is_not_used_and_can_be_repeated(dirs, tmp_path, monkeypatch):
    local, _ = dirs
    source = make_model(tmp_path / "hf" / "snapshot")
    real_copy = prepare.shutil.copyfile

    def dies_on_model(src, dst):
        real_copy(src, dst)
        if Path(src).name == "model.bin":
            raise KeyboardInterrupt
    monkeypatch.setattr(prepare.shutil, "copyfile", dies_on_model)
    with pytest.raises(KeyboardInterrupt):
        prepare.bundle_model("small", source)
    assert speech.resolve_model("small") == "small"

    monkeypatch.setattr(prepare.shutil, "copyfile", real_copy)
    target = prepare.bundle_model("small", source)
    assert speech.resolve_model("small") == str(target) == str(local / "whisper-small")
    assert [p.name for p in local.iterdir()] == ["whisper-small"]  # no leftovers
    assert sorted(p.name for p in source.iterdir()) == sorted(FILES)  # copied, not moved
