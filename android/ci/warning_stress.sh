#!/usr/bin/env bash
# Does every scam SMS get its warning, and how fast? Run inside an emulator, by
# hand only: Actions -> Android app -> Run workflow -> tick "stress".
# Sends the 20 SMS of stress_sms.txt right after the installation, because the
# warnings that emulator_smoke.sh lost were lost in its first 20 seconds, and
# says what happened to each one. The full model gives every text 0.98 or more.
# Then the first number sends its SMS once more: a new message needs a warning too.
# Then an ordinary one: the notification comes again with all three messages, and
# there must be no new warning.
#   warning_stress.sh APK [no-wait]   no-wait: do not wait for Android to handle
#                                     our installation, to see what that does
set -u
APK=${1:-AI-Fraud-Detector.apk}
WAIT=${2:-wait}
PKG=kz.aifrauddetector
OUT=emulator-out
mkdir -p "$OUT"
mapfile -t SMS < android/ci/stress_sms.txt
texts=${#SMS[@]}
SMS+=("${SMS[0]}")

mark() { adb shell log -t FraudSmoke "'$1'"; }
log() { timeout 20 adb logcat -d -v epoch -b events,main; }
report() { python3 android/ci/warning_report.py "$@"; }
listeners() { adb shell dumpsys notification | sed -n '/Live notification listeners/,/Snoozed notification listeners/p'; }

# What the SMS app's notification is made of, in numbers and without the text
shape() {
  echo "The SMS app's notifications on the screen after $1:"
  adb shell dumpsys notification --noredact | python3 android/ci/notification_shape.py "${SMS[0]}"
}

adb logcat -G 8M
adb shell setprop log.tag.FraudWatcher DEBUG # the app logs the same for every notification it gets
adb install -r "$APK" || exit 1
mark installed
adb shell pm grant $PKG android.permission.POST_NOTIFICATIONS
adb shell cmd notification allow_listener $PKG/$PKG.NotificationWatcher
adb shell am start -W -n $PKG/.MainActivity
for i in $(seq 1 30); do
  listeners | grep -q "$PKG" && break
  sleep 1
done
[ "$WAIT" = no-wait ] || bash android/ci/wait_installed.sh

names=()
for i in "${!SMS[@]}"; do
  n=$(printf "%02d" $((i + 1)))
  names+=("$n=${SMS[$i]}")
  mark "sent $n"
  adb emu sms send "70055502$(printf "%02d" $((i % texts + 1)))" "${SMS[$i]}" > /dev/null
  for try in $(seq 1 20); do # at most about 20 s for one SMS
    log | report posted "$n=${SMS[$i]}" && break
    sleep 1
  done
  [ $((i % texts)) -eq 0 ] && shape "SMS $n"
done
mark "an ordinary SMS"
adb emu sms send 7005550201 "Привет! Урок математики перенесли на пятницу, не забудь тетрадь" > /dev/null
sleep 10 # a warning can also be removed after it was posted
shape "the ordinary SMS"

log > "$OUT/stress.log"
adb shell dumpsys notification --noredact > "$OUT/notifications.txt"
adb shell dumpsys activity broadcasts history > "$OUT/broadcasts.txt"
report install < "$OUT/stress.log" | sed 's/^/::notice title=stress::/'
echo "Notifications the app got (SMS 1 has ${#SMS[0]} characters):"
awk '/FraudSmoke/ {show = /sent 01|sent 21|ordinary/} show && /FraudSmoke|FraudWatcher/' "$OUT/stress.log" | cut -c1-400
[ "$WAIT" = no-wait ] && table=table-no-wait || table=table
report $table "${names[@]}" < "$OUT/stress.log" | tee "$OUT/stress.txt"
code=${PIPESTATUS[0]}
level=notice
[ "$code" -ne 0 ] && level=error
echo "::$level title=stress::$(tail -1 "$OUT/stress.txt")"

again=$(report after "an ordinary SMS" < "$OUT/stress.log")
if [ "$again" != 0 ]; then
  echo "::error title=stress::an ordinary SMS came, and the app posted $again new warnings"
  code=1
fi
exit "$code"
