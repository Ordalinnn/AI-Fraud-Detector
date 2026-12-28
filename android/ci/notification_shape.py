"""What a chat's notification in the SMS app is made of, without its text.

    adb shell dumpsys notification --noredact | notification_shape.py "text of an SMS"

For warning_stress.sh: how many messages it has, and the time of each one. Our
app tells a text sent again from the same message by that time. A text is shown
as its length, and as "the SMS" if it is the given one.
"""
import re
import sys

SMS_APP = "com.google.android.apps.messaging"


def shapes(dump, sms):
    out = []
    for block in re.split(r"(?m)^\s*(?=NotificationRecord\()", dump)[1:]:
        if f"pkg={SMS_APP}" not in block.split("\n", 1)[0]:
            continue
        found = [f"{key}={m[1]}" for key in ("when", "flags", "mCreationTimeMs", "mUpdateTimeMs")
                 if (m := re.search(rf"(?m)^\s*{key}=(\S*)", block))]
        extras = re.search(r"(?s)extras=\{\r?\n(.*?)\n\s*\}\r?\n", block)
        for line in (extras[1] if extras else "").splitlines():
            line = line.strip()
            if m := re.match(r"\[(\d+)\] (.*)", line):  # an element of the array above
                time = re.search(r"\btime=(\d+)", m[2])
                found.append(f"[{m[1]}] time {time[1] if time else 'not shown'}" + (", the SMS" if sms in m[2] else "") + f", {len(m[2])} characters")
            elif m := re.match(r"(android\.(?:text|bigText|summaryText|subText|infoText|title|messages|messages\.historic|textLines|template|showWhen))=(.*)", line):
                shown = m[2] if m[1] in ("android.template", "android.showWhen", "android.messages", "android.textLines") else f"{len(m[2])} characters"
                found.append(f"{m[1]}: {shown}" + (" = the SMS" if f"({sms})" in m[2] else ""))
        out.append("; ".join(found))
    return out


if __name__ == "__main__":
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    sys.stdout.reconfigure(encoding="utf-8")
    for shape in shapes(sys.stdin.read(), sys.argv[1]):
        if "the SMS" in shape:
            print(shape)
