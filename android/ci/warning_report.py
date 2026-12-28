"""What happened to our fraud warnings, from the emulator's own records.

Used by emulator_smoke.sh and warning_stress.sh. It reads the log on stdin:
    adb logcat -d -v epoch -b events,main
In it are Android's notification events, our app's lines and the scripts'
marks ("FraudSmoke: sent latin"), all with the time of the same clock.

    warning_report.py install             when Android handled our installation
    warning_report.py handled             exit code 0 once it has handled it
    warning_report.py sms    NAME=TEXT .. one line: each SMS and its warning
    warning_report.py table  NAME=TEXT .. the same as a table; exit code 1 if
                                          an SMS has no warning in the end
    warning_report.py table-no-wait ..    the same, but Android may remove them
                                          when it handles our installation
    warning_report.py after  MARK         how many warnings came after a mark
    warning_report.py posted NAME=TEXT .. exit code 0 once the last of these SMS
                                          was warned about

Android 14 source, NotificationManagerService.mPackageIntentReceiver: when the
message "a package was installed, updated or stopped" arrives, it removes all
notifications of that package (reason 5), also those posted since. It writes
notification_cancel_all even if there was nothing to remove, so every run
shows how late that message was.
"""
import re
import sys

PKG = "kz.aifrauddetector"
SMS_APP = "com.google.android.apps.messaging"
ANDROIDS_SUMMARY = "2147483647"  # Android's own summary of our warnings
LINE = re.compile(r"^\s*(\d+\.\d+)\s+\d+\s+\d+\s+[VDIWEF]\s+(\S+?)\s*: ?(.*)$")
REASONS = {1: "tapped", 2: "swiped away", 3: "'clear all'", 5: "Android handled an installation, update or stop of our app",
           7: "our notifications were switched off", 8: "our app removed it", 9: "our app removed all",
           10: "a notification listener removed it", 11: "a notification listener removed all",
           12: "its group was removed", 17: "its channel was switched off"}
NO_MARKS = "no mark of a sent SMS in the log: none was sent, or the log no longer holds it"


def read(lines):
    """(time, tag, message) of every line of the log."""
    found = (LINE.match(line) for line in lines)
    return [(float(m[1]), m[2], m[3].strip()) for m in found if m]


def fields(message):
    return message.strip("[]").split(",")


def warning_id(text):
    """The number our app gives the warning: Java's (app + text).hashCode()."""
    h = 0
    units = (SMS_APP + text.strip()).encode("utf-16-be")
    for i in range(0, len(units), 2):
        h = (31 * h + units[i] * 256 + units[i + 1]) & 0xFFFFFFFF
    return h - 2**32 if h >= 2**31 else h


def mark(log, name):
    return next((t for t, tag, msg in log if tag == "FraudSmoke" and msg == name), None)


def next_mark(log, after, start=""):
    return min((t for t, tag, msg in log if tag == "FraudSmoke" and t > after and msg.startswith(start)), default=float("inf"))


def posts(log, package, after, until=float("inf")):
    """(time, notification number) of what the package posted."""
    out = []
    for t, tag, msg in log:
        if tag == "notification_enqueue" and after <= t < until:
            f = fields(msg)
            if len(f) > 3 and f[2] == package:
                out.append((t, f[3]))
    return out


def handled_installation(log):
    """When Android removed all our notifications because of a package event."""
    return [t for t, tag, msg in log if tag == "notification_cancel_all" and f",{PKG}," in msg and fields(msg)[6:7] == ["5"]]


def outcome(log, name, text, others=()):
    """None if the SMS was not sent, else (state, seconds to the warning, words).
    others: the numbers of the warnings about the other SMS."""
    sent = mark(log, f"sent {name}")
    if sent is None:
        return None
    number = str(warning_id(text))
    warned = [t for t, n in posts(log, PKG, sent) if n == number]
    note = ""
    if not warned:
        # the SMS app can show the text a bit differently: then the number differs too
        unknown = [p for p in posts(log, PKG, sent, next_mark(log, sent, "sent ")) if p[1] not in (*others, ANDROIDS_SUMMARY)]
        if unknown:
            number, note = unknown[0][1], " (matched by time: its number is not the expected one)"
            warned = [t for t, n in unknown if n == number]
    if not warned:
        shown = posts(log, SMS_APP, sent, next_mark(log, sent))
        return "none", None, ("NO WARNING was posted; " + (f"the SMS app posted a notification after {shown[0][0] - sent:.1f} s"
                                                            if shown else "the SMS app posted no notification either"))
    delay = warned[0] - sent
    for t, tag, msg in log:
        if tag == "notification_canceled" and t >= warned[-1] and msg.startswith(f"[0|{PKG}|{number}|"):
            reason = int(re.search(r",(\d+)", msg)[1])
            return "cleared" if reason == 5 else "removed", delay, (f"warning after {delay:.1f} s{note}, REMOVED {t - warned[-1]:.1f} s later, reason {reason}"
                                      f" ({REASONS.get(reason, 'see NotificationListenerService.REASON_*')})")
    return "there", delay, f"warning after {delay:.1f} s{note}, still there"


def until_repeated(log, name, text, texts):
    """The log before the same text was sent again: what follows is about that SMS."""
    sent = mark(log, f"sent {name}") or 0
    again = [mark(log, f"sent {n}") or 0 for n, t in texts if t == text]
    end = min((t for t in again if t > sent), default=float("inf"))
    return [line for line in log if line[0] < end]


def install_line(log):
    done = mark(log, "installed")
    times = handled_installation(log)
    if done is None or not times:
        return "no record of when Android handled our installation"
    line = "Android handled our installation (and removed our notifications) " + ", ".join(f"{t - done:+.1f} s" for t in times) + " from the end of adb install"
    first = min((t for t, tag, msg in log if tag == "FraudSmoke" and msg.startswith("sent ")), default=None)
    return line + (f"; the first SMS was sent at {first - done:+.1f} s" if first else "")


def main(argv):
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    sys.stdout.reconfigure(encoding="utf-8")
    command, log = argv[0], read(sys.stdin)
    if command == "install":
        print(install_line(log))
    elif command == "handled":
        return 0 if handled_installation(log) else 1
    elif command == "after":
        print(sum(n != ANDROIDS_SUMMARY for _, n in posts(log, PKG, mark(log, argv[1]) or 0)))
    else:
        texts = [a.split("=", 1) for a in argv[1:]]
        numbers = {str(warning_id(text)) for _, text in texts}
        found = [(name, text, outcome(until_repeated(log, name, text, texts), name, text, numbers)) for name, text in texts]
        found = [f for f in found if f[2]]
        if command == "posted":
            return 0 if found and found[-1][2][0] != "none" else 1
        if command == "sms":
            print("; ".join(f"{name}: {o[2]}" for name, _, o in found) or NO_MARKS)
            return 0
        if not found:
            print(NO_MARKS)
        for name, text, o in found:
            print(f"{name}  {o[2]}  | {text}")
        delays = sorted(o[1] for _, _, o in found if o[1] is not None)
        there = sum(o[0] == "there" for _, _, o in found)
        print(f"{there} of {len(found)} SMS have their warning at the end, {len(delays)} got one"
              + (f"; after {delays[len(delays) // 2]:.1f} s in the middle, {delays[-1]:.1f} s at most" if delays else ""))
        fine = ("there", "cleared") if command == "table-no-wait" else ("there",)
        return 0 if found and all(o[0] in fine for _, _, o in found) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
