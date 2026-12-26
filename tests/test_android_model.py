"""The Android app runs the same model as the site, with the same rules.

The Kotlin tests (android/app/src/test/) check that the app's code gives
the site's probabilities; these check the files around it: the app's copies
of the model, word lists and tables, and the numbers it shows to people.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "android" / "app" / "src" / "main"
RESULTS = ROOT / "reports" / "android_model" / "results.json"
sys.path.insert(0, str(ROOT / "scripts"))
from build_android_model import common_words, read_header  # noqa: E402


def test_app_files_are_up_to_date():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_android_model.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr + "\nrun: python scripts/build_android_model.py"


def test_report_is_about_the_model_in_the_app():
    report = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert report["training_fingerprint"] == read_header()["training_fingerprint"], "run scripts/eval_android_model.py"
    kt = (APP / "java" / "kz" / "aifrauddetector" / "Sensitivity.kt").read_text(encoding="utf-8")
    in_app = {k: float(v) for k, v in re.findall(r"\b(HIGH|NORMAL|LOW)\(([\d.]+)\)", kt)}
    assert in_app == {"HIGH": report["settings"]["high"], "NORMAL": report["settings"]["normal"],
                      "LOW": report["settings"]["obvious"]}


@pytest.mark.parametrize("values", ["values", "values-kk", "values-en"])
def test_sensitivity_labels_show_the_measured_numbers(values):
    report = json.loads(RESULTS.read_text(encoding="utf-8"))["sets"]
    xml = (APP / "res" / values / "strings.xml").read_text(encoding="utf-8")
    for label, setting in (("sens_normal", "normal"), ("sens_low", "obvious")):
        text = re.search(rf'name="{label}"[^>]*>(.*?)</string>', xml).group(1)
        caught, false_alarms = [int(n) for n in re.findall(r"~(\d+)", text)]
        jury, sms = report["jury"], report["sms"]
        assert caught == round(100 * jury[setting]["B"]["caught"] / jury["scams"]), text
        assert false_alarms == round(1000 * sms[setting]["B"]["false_alarms"] / sms["ordinary"]), text


def test_every_percentage_in_the_app_goes_through_one_rule():
    """fraud_logic.risk_percent on the phone: RiskPercentTest.kt compares the
    results, this checks that no screen, notification or export counts its own
    (they once showed 100 % where the site says 99 %)."""
    code = {p.name: p.read_text(encoding="utf-8") for p in (APP / "java").rglob("*.kt")}
    rule = code.pop("RiskPercent.kt")
    assert "fun riskPercent(probability: Double): Int = Math.rint(probability * 100).toInt().coerceIn(1, 99)" in rule
    rest = "\n".join(code.values())
    assert not re.findall(r".*(?:\* *100(?:\.0)?\b|Math\.round|roundTo(?:Int|Long)).*", rest)

    shown = re.findall(r"\$\{((?:[^{}]|\{[^{}]*\})*)\}%", rest)  # "${...}%" in a text
    # texts of strings.xml with a number and a percent sign, and what the code puts there
    xml = (APP / "res" / "values" / "strings.xml").read_text(encoding="utf-8")
    names = re.findall(r'name="(\w+)"[^>]*>[^<]*%1\$d%%', xml)
    assert set(names) == {"alert_title", "manual_result"}
    for name in names:
        uses = re.findall(rf"R\.string\.{name}\b,?\s*(.*)", rest)
        assert uses, name
        shown += uses
    assert len(shown) == 5 and all(s.startswith("riskPercent(") for s in shown), shown


def test_greetings_are_left_out_of_the_apps_suspicious_words():
    """The app's list is the extension's (EnsembleScorerTest.kt checks that it
    is used); a change in scorer.js alone fails test_app_files_are_up_to_date."""
    words = json.loads((APP / "assets" / "rules.json").read_text(encoding="utf-8"))["common_words"]
    assert words == common_words() and len(words) == len(set(words)) > 200
    assert {"здравствуйте", "привет", "пожалуйста", "это", "из", "сәлеметсіз", "сәлем", "үшін", "hello", "dear", "the"} <= set(words)
    # real warning signs must stay visible
    assert not {"код", "назовите", "срочно", "карта", "кодты", "code", "verify"} & set(words)


def test_every_language_has_every_text():
    names = {d: re.findall(r'<string name="(\w+)"', (APP / "res" / d / "strings.xml").read_text(encoding="utf-8"))
             for d in ("values", "values-kk", "values-en")}
    assert names["values-kk"] == names["values-en"] == [n for n in names["values"] if n != "app_name"]
    code = "\n".join(p.read_text(encoding="utf-8") for p in (APP / "java").rglob("*.kt"))
    assert set(re.findall(r"R\.string\.(\w+)", code)) <= set(names["values"])
