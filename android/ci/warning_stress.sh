#!/usr/bin/env bash
# Does every scam SMS get its warning, and how fast? Run inside an emulator, by
# hand only: Actions -> Android app -> Run workflow -> tick "stress".
#   1. an SMS, the same one again (a new message needs a warning too), and an
#      ordinary one: it brings the whole chat again, there must be no warning
#   2. the other SMS of stress_sms.txt, each from its own number
# and says what happened to each one. The full model gives every text 0.98 or more.
#   warning_stress.sh APK [no-wait]   no-wait: do not wait for Android to handle
#                                     our installation, to see what that does
set -u
APK=${1:-AI-Fraud-Detector.apk}
WAIT=${2:-wait}
PKG=kz.aifrauddetector
OUT=emulator-out
mkdir -p "$OUT"
mapfile -t SMS < android/ci/stress_sms.txt

mark() { adb shell log -t FraudSmoke "'$1'"; }
log() { timeout 20 adb logcat -d -v epoch -b events,main; }
report() { python3 android/ci/warning_report.py "$@"; }
listeners() { adb shell dumpsys notification | sed -n '/Live notification listeners/,/Snoozed notification listeners/p'; }
# What the chat with this SMS looks like in the notification, without the text
chat() { adb shell dumpsys notification --noredact | python3 android/ci/notification_shape.py "$1"; }

names=()
send() { # NAME NUMBER TEXT: send it and wait for the warning, at most about 20 s
  names+=("$1=$3")
  mark "sent $1"
  adb emu sms send "$2" "$3" > /dev/null
  for try in $(seq 1 20); do
    log | report posted "${names[@]}" && break
    sleep 1
  done
}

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
[ "$WAIT" = no-wait ] || bash android/ci/wait_installed.sh

code=0
send 01 7005550201 "${SMS[0]}"
echo "The chat after the first SMS:   $(chat "${SMS[0]}")"
sleep 6 # the app takes the same text within 5 s for the same message
send 01-again 7005550201 "${SMS[0]}"
echo "The chat after the same again:  $(chat "${SMS[0]}")"
mark "an ordinary SMS"
adb emu sms send 7005550201 "Привет! Урок математики перенесли на пятницу, не забудь тетрадь" > /dev/null
for try in $(seq 1 20); do
  now=$(chat "${SMS[0]}")
  [[ $now == *"Parcelable[] (3)"* ]] && break
  sleep 1
done
sleep 3
echo "The chat after an ordinary SMS: $now"
again=$(log | report after "an ordinary SMS")
if [[ $now != *"Parcelable[] (3)"* ]]; then
  echo "::warning title=stress::the chat did not come again with the ordinary SMS, so not checked: no new warning then"
elif [ "$again" != 0 ]; then
  echo "::error title=stress::an ordinary SMS came, and the app posted $again new warnings"
  code=1
else
  echo "::notice title=stress::the chat came again with an ordinary SMS: no new warning"
fi

for i in $(seq 1 $((${#SMS[@]} - 1))); do
  n=$(printf "%02d" $((i + 1)))
  send "$n" "70055502$n" "${SMS[$i]}"
done
sleep 5 # a warning can also be removed after it was posted

log > "$OUT/stress.log"
adb shell dumpsys notification --noredact > "$OUT/notifications.txt"
adb shell dumpsys activity broadcasts history > "$OUT/broadcasts.txt"
report install < "$OUT/stress.log" | sed 's/^/::notice title=stress::/'
[ "$WAIT" = no-wait ] && table=table-no-wait || table=table
report $table "${names[@]}" < "$OUT/stress.log" > "$OUT/stress.txt" || code=1
cat "$OUT/stress.txt"
level=notice
[ "$code" -ne 0 ] && level=error
echo "::$level title=stress::$(tail -1 "$OUT/stress.txt")"

# With every SMS Google Messages posts all its chats again. When there are many,
# Android drops a part of them ("Shedding": too many updates at once), also the
# chat with the new message. Then neither the person nor our app sees it before
# the next SMS. Not our app's mistake, so this is shown but not counted.
mark "a crowded screen"
adb emu sms send 7005550202 "${SMS[1]}" > /dev/null
sleep 15
log > "$OUT/crowded.log"
taken=$(sed -n '/FraudSmoke.*a crowded screen/,$p' "$OUT/crowded.log" | grep -c "notification_enqueue.*,com.google.android.apps.messaging,")
echo "::notice title=stress::SMS 02 again, with ${#SMS[@]} chats on the screen: Android took $taken notifications of the SMS app; new warnings: $(report after "a crowded screen" < "$OUT/crowded.log")"
echo "The chat after it: $(chat "${SMS[1]}")"
adb logcat -d -v epoch -b system | grep "Package enqueue rate" | cut -c1-250 | tail -5
grep FraudSmoke "$OUT/crowded.log" | tail -1
exit "$code"
