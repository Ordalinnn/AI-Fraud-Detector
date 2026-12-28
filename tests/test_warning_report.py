"""android/ci/warning_report.py explains a failed emulator check, so it must
not blame the wrong SMS. The log lines here are written by hand after Android
14's event-log-tags; no emulator is needed."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CI = ROOT / "android" / "ci"
sys.path.insert(0, str(CI))
from notification_shape import shapes  # noqa: E402
from warning_report import handled_installation, install_line, outcome, read, until_repeated, warning_id  # noqa: E402

RUSSIAN = "Срочно! Ваша карта Kaspi заблокирована"
LATIN = "Vasha karta zablokirovana, srochno soobshchite kod iz SMS"
US, SMS = "kz.aifrauddetector", "com.google.android.apps.messaging"


def line(t, tag, msg):
    return f"        {1000 + t:.3f}   567   890 I {tag:<8}: {msg}"


def posted(t, text):
    return line(t, "notification_enqueue", f"[10190,4321,{US},{warning_id(text)},NULL,0,Notification(channel=fraud_warnings),0]")


def removed(t, text, reason):
    return line(t, "notification_canceled", f"[0|{US}|{warning_id(text)}|null|10190,{reason},4000,4000,0,0,1,NULL]")


def package_event(t, package=US, reason=5):
    return line(t, "notification_cancel_all", f"[1000,567,{package},0,0,0,{reason},NULL]")


# the first warning goes when Android handles the installation, the second one stays
LOST_THE_FIRST = ["--------- beginning of events", line(0, "FraudSmoke", "installed"),
                  line(9, "FraudSmoke", "sent russian"),
                  line(9.5, "notification_enqueue", f"[10120,900,{SMS},1,NULL,0,Notification(channel=x),0]"),
                  posted(9.8, RUSSIAN), line(13, "FraudSmoke", "sent latin"),
                  package_event(13.2), removed(13.2, RUSSIAN, 5), posted(13.6, LATIN)]


def test_the_number_is_the_one_the_app_gives():
    # printed by Java 17 for ("com.google.android.apps.messaging" + text).hashCode()
    assert warning_id("Ваша карта Kaspi заблокирована, срочно назовите код из SMS") == 47163517
    assert warning_id(" Служба безопасности банка: срочно назовите код из SMS ") == -1918727442


def test_it_names_the_sms_that_lost_its_warning():
    log = read(LOST_THE_FIRST)
    state, delay, words = outcome(log, "russian", RUSSIAN)
    assert state == "cleared" and round(delay, 1) == 0.8 and "3.4 s later, reason 5" in words
    assert outcome(log, "latin", LATIN)[0] == "there"
    assert outcome(log, "after-stop", "x") is None  # not sent yet


def test_a_warning_that_never_came_is_told_from_a_lost_one():
    log = read(LOST_THE_FIRST[:4])
    state, _, words = outcome(log, "russian", RUSSIAN)
    assert state == "none" and "the SMS app posted a notification after 0.5 s" in words
    assert "SMS app posted no notification" in outcome(read(LOST_THE_FIRST[:3]), "russian", RUSSIAN)[2]


def test_a_changed_text_is_matched_by_time_and_said_so():
    # the SMS app shows another text than the one sent, so the number differs
    log = read(LOST_THE_FIRST)
    state, _, words = outcome(log, "russian", RUSSIAN + "!", {str(warning_id(LATIN))})
    assert state == "cleared" and "matched by time" in words
    # another SMS's warning and Android's summary are not taken for it
    summary = line(13.7, "notification_enqueue", f"[1000,567,{US},2147483647,ranker_group,0,Notification(x),0]")
    late = read(LOST_THE_FIRST[:4] + LOST_THE_FIRST[5:] + [summary])
    assert outcome(late, "russian", RUSSIAN, {str(warning_id(LATIN))})[0] == "none"
    assert outcome(read(LOST_THE_FIRST[:8] + [summary]), "latin", LATIN)[0] == "none"


def test_the_same_sms_sent_twice_needs_two_warnings():
    again = [line(20, "FraudSmoke", "sent again")]
    texts = [["russian", RUSSIAN], ["again", RUSSIAN]]

    def states(lines):
        log = read(lines)
        return [outcome(until_repeated(log, name, text, texts), name, text)[0] for name, text in texts]
    first = LOST_THE_FIRST[:5]  # sent, and its warning is there
    assert states(first + again + [posted(21, RUSSIAN)]) == ["there", "there"]
    assert states(first + again) == ["there", "none"]
    # the second warning is not taken for the first one
    assert states(first[:4] + again + [posted(21, RUSSIAN)]) == ["none", "there"]


def test_an_sms_notification_after_the_next_mark_is_not_counted():
    other = [line(9.4, "FraudSmoke", "an ordinary SMS")] + LOST_THE_FIRST[3:4]
    assert "SMS app posted no notification" in outcome(read(LOST_THE_FIRST[:3] + other), "russian", RUSSIAN)[2]


def test_a_warning_posted_again_after_the_removal_is_there():
    assert outcome(read(LOST_THE_FIRST + [posted(20, RUSSIAN)]), "russian", RUSSIAN)[0] == "there"


def test_only_package_events_about_our_app_count():
    others = [package_event(3, "com.other.app"), package_event(4, reason=8)]
    assert handled_installation(read(LOST_THE_FIRST + others)) == [1013.2]
    assert "+13.2 s from the end of adb install; the first SMS was sent at +9.0 s" in install_line(read(LOST_THE_FIRST))
    assert install_line(read(LOST_THE_FIRST[:4])).startswith("no record")


def test_the_command_line_and_its_exit_codes():
    def run(command, *texts):
        r = subprocess.run([sys.executable, str(CI / "warning_report.py"), command, *texts],
                           input="\n".join(LOST_THE_FIRST).encode(), capture_output=True)
        return r.returncode, r.stdout.decode("utf-8")
    both = [f"russian={RUSSIAN}", f"latin={LATIN}"]
    code, out = run("table", *both)
    assert code == 1 and "1 of 2 SMS have their warning at the end, 2 got one" in out
    assert run("table", both[1])[0] == 0
    assert run("posted", both[0])[0] == 0 and run("posted", "after-stop=x")[0] == 1
    # a changed text must not keep the stress check waiting
    assert run("posted", "russian=other")[0] == 0
    assert run("sms", *both)[1].count(";") == 1
    assert "no longer holds it" in run("sms", "after-stop=x")[1]


def test_the_stress_sms():
    texts = (CI / "stress_sms.txt").read_text(encoding="utf-8").splitlines()
    assert len(texts) == len(set(texts)) == 20
    # one SMS holds 70 characters outside the Latin alphabet, 160 in it
    assert all(len(t) <= (160 if t.isascii() else 70) and t == t.strip() for t in texts)


def test_the_shape_of_a_chat_has_times_and_no_text():
    # the format of Android 14's "dumpsys notification --noredact"
    dump = f"""
    NotificationRecord(0x01: pkg={SMS} user=UserHandle{{0}} id=0 tag=x: Notification(channel=c))
      flags=0x18
            when=1798488586321
            extras={{
                android.title=String (+7 700 555 02 01)
                android.text=String ({RUSSIAN})
                android.messages=Parcelable[] (2)
                  [0] Bundle[{{time=1798488516487, text={RUSSIAN}, sender=x}}]
                  [1] Bundle[{{time=1798488586321, text=Ok, sender=x}}]
            }}
    NotificationRecord(0x02: pkg={US} user=UserHandle{{0}} id=1 tag=null: Notification(channel=c))
            when=5
"""
    shape, = shapes(dump, RUSSIAN)
    assert "[0] time 1798488516487, the SMS" in shape and "[1] time 1798488586321," in shape
    assert "Kaspi" not in shape and "555" not in shape
