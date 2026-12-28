#!/usr/bin/env bash
# Does every scam SMS get its warning, and how fast? Run inside an emulator, by
# hand only: Actions -> Android app -> Run workflow -> tick "stress".
# Sends the 20 SMS of stress_sms.txt right after the installation, because the
# warnings that emulator_smoke.sh lost were lost in its first 20 seconds, and
# says what happened to each one. The full model gives every text 0.98 or more.
set -u
APK=${1:-AI-Fraud-Detector.apk}
PKG=kz.aifrauddetector
OUT=emulator-out
mkdir -p "$OUT"
mapfile -t SMS < android/ci/stress_sms.txt

mark() { adb shell log -t FraudSmoke "'$1'"; }
log() { timeout 20 adb logcat -d -v epoch -b events,main; }
report() { python3 android/ci/warning_report.py "$@"; }
listeners() { adb shell dumpsys notification | sed -n '/Live notification listeners/,/Snoozed notification listeners/p'; }
# Our warnings on the screen; 2147483647 is Android's own summary of them
ours() { adb shell dumpsys notification --noredact | grep -o "0|$PKG|[-0-9]*|" | sort -u | grep -vc "|2147483647|"; }

adb logcat -G 8M
adb install -r "$APK" || exit 1
mark installed
adb shell pm grant $PKG android.permission.POST_NOTIFICATIONS
adb shell cmd notification allow_listener $PKG/$PKG.NotificationWatcher
adb shell am start -W -n $PKG/.MainActivity
for i in $(seq 1 30); do
  listeners | grep -q "$PKG" && break
  sleep 1
done

names=()
for i in "${!SMS[@]}"; do
  n=$(printf "%02d" $((i + 1)))
  names+=("$n=${SMS[$i]}")
  mark "sent $n"
  adb emu sms send "70055502$n" "${SMS[$i]}" > /dev/null
  for try in $(seq 1 20); do # at most about 20 s for one SMS
    log | report posted "$n=${SMS[$i]}" && break
    sleep 1
  done
done
sleep 5 # a warning can also be removed after it was posted

log > "$OUT/stress.log"
adb shell dumpsys notification --noredact > "$OUT/notifications.txt"
adb shell dumpsys activity broadcasts history > "$OUT/broadcasts.txt"
report install < "$OUT/stress.log" | sed 's/^/::notice title=stress::/'
report table "${names[@]}" < "$OUT/stress.log" | tee "$OUT/stress.txt"
code=${PIPESTATUS[0]}
level=notice
if [ "$code" -ne 0 ]; then
  level=error
  echo "Events about our app, in seconds after the installation:"
  report events < "$OUT/stress.log" | tail -150
fi
echo "::$level title=stress::$(tail -1 "$OUT/stress.txt")"

# Can Android's message "this package was installed" alone remove the warnings?
# Send a copy of it (root may) while they are on the screen, and count again.
before=$(ours)
mark "copy of the installation message"
adb shell su 0 am broadcast -a android.intent.action.PACKAGE_ADDED -d "package:$PKG"
sleep 3
after=$(ours)
log > "$OUT/stress.log"
echo "::notice title=stress::warnings on the screen before a copy of Android's installation message: $before, after it: $after"
report events < "$OUT/stress.log" | sed -n '/copy of the installation message/,$p' | head -30
exit "$code"
