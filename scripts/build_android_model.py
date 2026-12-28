"""
Writes everything the Android app needs to run the website's full model on
the phone, so the app and the site give the same probability for the same
message:

    python scripts/build_android_model.py          # write
    python scripts/build_android_model.py --check  # fail if out of date (tests)

android/app/src/main/assets/
  ensemble_model.bin   browser-extension/ensemble_model.json
                       (scripts/export_extension_model.py), the same numbers
                       in a form a phone reads fast, see pack()
  translit.json        tables and word lists of translit.py
  rules.json           word lists, brands and domains of fraud_logic.py, and
                       the greetings and function words that
                       browser-extension/scorer.js never shows as suspicious
android/app/src/test/resources/
  rules_golden.json    what fraud_logic's code-SMS and warning checks say
                       about the texts of browser-extension/tests/
                       ensemble_golden.json and the two check files
                       (data/bank/code_sms_check.csv,
                       data/schemes/warnings_check.csv); RulesTest.kt must
                       agree on every one

Run it after scripts/export_extension_model.py and after any change in
fraud_logic.py, translit.py or that list in scorer.js. The Kotlin code
(EnsembleScorer.kt, FraudRules.kt, Translit.kt) is a port of the logic; only
the data comes from here. The older, lighter model (char_model.tsv,
scripts/export_mobile_model.py) stays in the app as a fallback.
"""
from __future__ import annotations

import base64
import csv
import json
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import fraud_logic as fl  # noqa: E402
import write_translit_js  # noqa: E402

EXT = ROOT / "browser-extension"
ASSETS = ROOT / "android" / "app" / "src" / "main" / "assets"
TEST_RES = ROOT / "android" / "app" / "src" / "test" / "resources"
MODEL_SRC = EXT / "ensemble_model.json"
GOLDEN_SRC = EXT / "tests" / "ensemble_golden.json"
CHECK_FILES = [ROOT / "data" / "bank" / "code_sms_check.csv", ROOT / "data" / "schemes" / "warnings_check.csv"]


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"


def pack(model: dict) -> bytes:
    """The extension's model as the app reads it (ModelFile.kt):

        4 bytes  length of the header (little-endian, like all numbers here)
        header   JSON: everything short, and under "lists" the type, place
                 (from the end of the header) and length of every long list
        lists    their raw bytes, one after another

    The app reads a list in one piece. Going through the 4.9 MB of JSON
    character by character took it 11 seconds on the CI emulator."""
    assert model["format"] == "fraud_ensemble_v1", model["format"]
    lists, body = {}, bytearray()

    def add(name: str, kind: str, raw: bytes, count: int):
        lists[name] = [kind, len(body), count]
        body.extend(raw)

    def f64(name, xs):
        add(name, "f64", struct.pack(f"<{len(xs)}d", *xs), len(xs))

    def i32(name, xs):
        add(name, "i32", struct.pack(f"<{len(xs)}i", *xs), len(xs))

    for name in ("rf", "gb"):  # all trees in the same lists, tree k starts at root[k]
        nodes = {k: [] for k in ("root", "feature", "threshold", "left", "right", "value")}
        for tree in model[name]["trees"]:
            base = len(nodes["feature"])
            nodes["root"].append(base)
            for k in ("feature", "threshold", "value"):
                nodes[k] += tree[k]
            for k in ("left", "right"):
                nodes[k] += [n if n < 0 else base + n for n in tree[k]]
        for k, xs in nodes.items():
            (f64 if k in ("threshold", "value") else i32)(f"{name}.{k}", xs)

    place = {}
    for name in ("tfidf", "char"):
        vocab = model[name]["vocab"]
        # in the order Java compares strings (UTF-16): the app finds an n-gram by binary search
        grams = sorted(vocab, key=lambda g: g.encode("utf-16-be"))
        assert all(g and "\n" not in g for g in grams)
        raw = "\n".join(grams).encode("utf-8")
        add(f"{name}.ngrams", "utf8", raw, len(raw))
        f64(f"{name}.idf", [vocab[g][0] for g in grams])
        f64(f"{name}.weight", [vocab[g][1] for g in grams])
        place = {g: i for i, g in enumerate(grams)}
    mlp = model["mlp"]
    i32("mlp.ngrams", [place[g] for g in mlp["ngrams"]])  # as places in char.ngrams
    w1 = base64.b64decode(mlp["w1_int8"])
    add("mlp.w1", "i8", w1, len(w1))

    header = {k: v for k, v in model.items() if not isinstance(v, dict)}
    for name, part in model.items():
        if isinstance(part, dict):
            header[name] = {k: v for k, v in part.items() if k not in ("trees", "vocab", "ngrams", "w1_int8")}
    head = json.dumps({**header, "lists": lists}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(head)) + head + bytes(body)


def read_header(path: Path = ASSETS / "ensemble_model.bin") -> dict:
    data = path.read_bytes()
    return json.loads(data[4:4 + struct.unpack("<I", data[:4])[0]])


def common_words() -> list[str]:
    """COMMON_WORDS of the extension's scorer.js, the only copy written by
    hand: string literals joined with "+" and split at spaces."""
    src = (EXT / "scorer.js").read_text(encoding="utf-8")
    block = re.search(r'const COMMON_WORDS = new Set\(\((.*?)\)\.split\(" "\)\);', src, re.S)
    assert block, "COMMON_WORDS not found in browser-extension/scorer.js"
    literals = re.findall(r'"([^"\\]*)"', block.group(1))
    assert re.sub(r'"[^"\\]*"|[\s+]', "", block.group(1)) == "", "COMMON_WORDS is no longer plain strings"
    return list(dict.fromkeys("".join(literals).split()))


def rules() -> dict:
    return {
        "urgent_words": fl.urgent_words, "secret_words": fl.secret_words, "money_words": fl.money_words,
        "loan_words": fl.loan_words, "vote_link_words": fl.vote_link_words, "threat_words": fl.threat_words,
        "identity_words": fl.identity_words, "reward_words": fl.reward_words,
        "pressure_phrases": fl.pressure_phrases, "verification_service_words": fl.verification_service_words,
        "suspicious_domain_words": fl.suspicious_domain_words, "suspicious_zones": fl.suspicious_zones,
        "known_brands": fl.KNOWN_BRANDS, "confusables": fl.CONFUSABLES,
        "official_sms_domains": fl.OFFICIAL_SMS_DOMAINS, "common_words": common_words(),
    }


def check_texts() -> list[str]:
    out = []
    for path in CHECK_FILES:
        with path.open(encoding="utf-8", newline="") as f:
            out += [row["text"] for row in csv.DictReader(f)]
    return out


def rules_golden() -> dict:
    texts = json.loads(GOLDEN_SRC.read_text(encoding="utf-8"))["texts"]
    extra = check_texts()
    return {
        "texts": len(texts),  # of ensemble_golden.json, the indexes below point into it
        "code": [i for i, t in enumerate(texts) if fl.is_code_notification(t)],
        "warning": [i for i, t in enumerate(texts) if fl.has_warning_language(t)],
        "outside_link": [i for i, t in enumerate(texts) if fl.is_code_with_outside_link(t)],
        "extra": [[t, fl.is_code_notification(t), fl.has_warning_language(t), fl.is_code_with_outside_link(t)]
                  for t in extra],
    }


def outputs() -> dict:
    return {
        ASSETS / "ensemble_model.bin": pack(json.loads(MODEL_SRC.read_text(encoding="utf-8"))),
        ASSETS / "translit.json": (write_translit_js.tables_json() + "\n").encode("utf-8"),
        ASSETS / "rules.json": dumps(rules()).encode("utf-8"),
        TEST_RES / "rules_golden.json": dumps(rules_golden()).encode("utf-8"),
    }


def main():
    check = "--check" in sys.argv[1:]
    stale = []
    for path, data in outputs().items():
        rel = path.relative_to(ROOT)
        if path.exists() and path.read_bytes() == data:
            continue
        if check:
            stale.append(str(rel))
        else:
            path.write_bytes(data)
            print(f"{rel}: written ({len(data) / 1e6:.2f} MB)")
    if stale:
        print("out of date: " + ", ".join(stale) + "\nrun: python scripts/build_android_model.py")
        return 1
    if check:
        print("Android model files are up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
