#!/usr/bin/env bash
# Real-Android smoke test, run inside the CI emulator:
# install the APK, grant notification access, check that the app runs its
# full model there (not the light fallback of Scorer.kt), send a scam SMS in
# Russian and one in Latin letters and check that our app warns about both.
# Then stop the app, as phones do, and check a scam SMS that came meanwhile.
# Then get the notification access the way people who install from a file do.
set -u
APK=${1:-AI-Fraud-Detector.apk}
PKG=kz.aifrauddetector
OUT=emulator-out
mkdir -p "$OUT"

# Warnings were missing in 3 of about 45 runs, and those runs kept no log. So
# the steps are marked in the emulator's own log, and a failed check prints what
# happened to each SMS, and the events about our app, before the emulator is gone.
mark() { adb shell log -t FraudSmoke "'$1'"; }
report() {
  timeout 20 adb logcat -d -v epoch -b events,main |
    python3 android/ci/warning_report.py "$@" "russian=${SCAM:-}" "latin=${LATIN:-}" "after-stop=${LATER:-}"
}
why() {
  local code=$?
  [ $code -eq 0 ] && return
  echo "What happened to our warnings:"
  report table
  echo "Our notification listener: $(timeout 20 adb shell dumpsys notification | sed -n '/Live notification listeners/,/Snoozed notification listeners/p' | grep -c "$PKG") connected"
  echo "Events about our app, in seconds after the installation:"
  report events | tail -60
  echo "Android's messages about our package:"
  timeout 20 adb shell dumpsys activity broadcasts history |
    awk -v pkg="$PKG" '/act=/ {ours = /PACKAGE_(ADDED|REMOVED|REPLACED|RESTARTED)/ && index($0, pkg)} ours && /act=|enqueueClockTime|dispatchTime|enq=/' | cut -c1-250 | head -20
  exit $code
}
trap why EXIT

adb logcat -G 8M # room for all marks and events
adb install -r "$APK"
mark installed
adb shell pm grant $PKG android.permission.POST_NOTIFICATIONS || true
adb shell cmd notification allow_listener $PKG/$PKG.NotificationWatcher
adb shell am start -W -n $PKG/.MainActivity
sleep 6
adb exec-out screencap -p > "$OUT/1_main_screen.png"

# The system binds the listener asynchronously after allow_listener; until
# then the app sees no SMS (this made the check flaky).
for i in $(seq 1 30); do
  adb shell dumpsys notification | sed -n '/Live notification listeners/,/Snoozed notification listeners/p' | grep -q "$PKG" && break
  sleep 1
done

# The app logs which model it loaded. A real Android has its own regex engine
# and memory limit, so only this run shows that the full model works on one.
model=""
for i in $(seq 1 30); do
  model=$(adb logcat -d -s Scorer | grep -o "model: .*" | tail -1 | tr -d '\r')
  [ -n "$model" ] && break
  sleep 1
done

# Different notifications of ours (key = user|package|id|...), in a dump
ours_in() { grep -o "0|$PKG|[-0-9]*|" "$1" | sort -u | wc -l; }

SCAM="Срочно! Ваша карта Kaspi заблокирована. Назовите код из SMS сотруднику службы безопасности или перейдите по ссылке http://kaspi-secure.xyz"
# A scam SMS and an ordinary one, delivered to the emulator's SMS app.
mark "sent russian"
adb emu sms send 7001234567 "$SCAM"
sleep 4
mark "an ordinary SMS"
adb emu sms send 7007654321 "Привет! Урок математики перенесли на пятницу, не забудь тетрадь"
# wait up to 30 s for our warning
for i in $(seq 1 30); do
  adb shell dumpsys notification --noredact | grep -q "pkg=$PKG" && break
  sleep 1
done

# The light model does not catch this one (0.11), the full model does (0.99+).
LATIN="Vasha karta zablokirovana, srochno soobshchite kod iz SMS"
mark "sent latin"
adb emu sms send 7005550101 "$LATIN"
for i in $(seq 1 30); do
  adb shell dumpsys notification --noredact > "$OUT/now.txt"
  seen=$(ours_in "$OUT/now.txt")
  [ "$seen" -ge 2 ] && break
  sleep 1
done
rm -f "$OUT/now.txt"

adb shell cmd statusbar expand-notifications
sleep 3
adb exec-out screencap -p > "$OUT/2_notifications.png"
adb shell cmd statusbar collapse

# Once this dump had none of our warnings, seconds after the loop above and the
# screenshot had shown them. Why is not known, so dump again until they are
# there, and describe the first bad dump in the log.
# Count them here, not in the loop above: Android adds a summary of our warnings
# a moment later, and the check after the stop must not take it for a new one.
bad_dump=""
for try in $(seq 1 10); do
  adb shell dumpsys notification --noredact > "$OUT/notifications.txt"
  status=$?
  ours=$(ours_in "$OUT/notifications.txt")
  [ "$ours" -ge "$seen" ] && break
  if [ -z "$bad_dump" ]; then
    bad_dump="$ours of ours, $(wc -c < "$OUT/notifications.txt") bytes, $(wc -l < "$OUT/notifications.txt") lines, adb exit code $status, last line: $(grep -av '^[[:space:]]*$' "$OUT/notifications.txt" | tail -1 | tr -d '\r' | cut -c1-200)"
  fi
  sleep 1
done
adb logcat -d > "$OUT/logcat.txt"
# Who removed a notification: events.txt gives Android's reason. 5: the package
# was installed or stopped, 8 and 9: our app, 10 and 11: a listener.
adb logcat -d -b events > "$OUT/events.txt"
adb shell dumpsys activity broadcasts > "$OUT/broadcasts.txt"
if [ -n "$bad_dump" ]; then
  echo "::warning title=emulator::our warnings were missing from the notification dump: $seen seen before it, $ours in dump $try; the first dump: $bad_dump"
  { grep -E "notification_cancel|am_kill|am_proc_died" "$OUT/events.txt"; grep "Force stopping" "$OUT/logcat.txt"; } |
    grep -F "$PKG" | tail -9 | cut -c1-300 | sed 's/^/::warning title=who removed them::/'
fi

sms_pkgs=$(grep -oE "pkg=com\.(google\.android\.apps\.messaging|android\.messaging|android\.mms)" "$OUT/notifications.txt" | sort -u | tr '\n' ' ')
echo "::notice title=emulator::SMS app notifications from: ${sms_pkgs:-none}; notifications from our app: $ours"
# On good runs too: how close they came to losing a warning (warning_report.py)
each_sms=$(report sms)
echo "::notice title=emulator::$(report install). $each_sms"
if grep -q "FATAL EXCEPTION" "$OUT/logcat.txt" && grep -A3 "FATAL EXCEPTION" "$OUT/logcat.txt" | grep -q "$PKG"; then
  echo "::error title=emulator::app crashed: $(grep -A6 'FATAL EXCEPTION' "$OUT/logcat.txt" | tr '\n' ' ' | cut -c1-400)"
  exit 1
fi
grep -E " [WE] FraudWatcher" "$OUT/logcat.txt" | head -5 | sed 's/^/::warning title=watcher log::/'
case "$model" in
  "model: full"*) echo "::notice title=emulator::$model"
     # A message that arrives while the model loads waits for it. It took 11 s
     # when the app read the model as JSON (now ModelFile.kt), 2.7 s in a
     # debug build and 0.2 s in a release one.
     ms=$(echo "$model" | grep -oE "[0-9]+ ms" | grep -oE "[0-9]+")
     if [ "${ms:-0}" -gt 1000 ]; then echo "::warning title=emulator::the model took $ms ms to load"; fi ;;
  *) echo "::error title=emulator::the app does not run its full model: ${model:-no log line}"
     grep -A8 "Scorer *:" "$OUT/logcat.txt" | head -12 | sed 's/^/::error title=model log::/'
     exit 1 ;;
esac
if [ -z "$sms_pkgs" ]; then
  echo "::warning title=emulator::the emulator's SMS app posted no notification - can't check the end-to-end path here"
  exit 0
fi
if [ "$ours" -lt "$seen" ]; then
  echo "::error title=emulator::$seen fraud warnings were posted and then disappeared ($ours left). $each_sms"
  exit 1
fi
if [ "$ours" -lt 1 ]; then
  echo "::error title=emulator::scam SMS arrived but there is no fraud warning. $each_sms"
  exit 1
fi
if [ "$ours" -lt 2 ]; then
  if grep -q "Vasha karta" "$OUT/notifications.txt"; then
    # not always the last one: our warning quotes its SMS, so grep finds it there too
    echo "::error title=emulator::two scam SMS arrived but only $ours has a fraud warning. $each_sms"
    exit 1
  fi
  echo "::warning title=emulator::the emulator did not show the SMS in Latin letters - that step was not checked here"
fi
echo "::notice title=emulator::end-to-end OK: scam SMS -> fraud warning ($ours warnings)"

# --- The phone stops the app ---
# Android connects it again later. The SMS that came in between is still in the
# notification shade, and the app must check it there.
adb shell su 0 kill -9 "$(adb shell pidof $PKG | tr -d '\r')"
LATER="Служба безопасности банка: на вас оформляют кредит, срочно назовите код из SMS"
mark "sent after-stop"
adb emu sms send 7005550102 "$LATER"
for i in $(seq 1 60); do
  adb shell dumpsys notification --noredact > "$OUT/now.txt"
  now=$(ours_in "$OUT/now.txt")
  [ "$now" -gt "$ours" ] && break
  sleep 1
done
rm -f "$OUT/now.txt"
if [ "$now" -le "$ours" ]; then
  echo "::error title=emulator::the app was stopped, a scam SMS came, and there was no new warning once it was back. $(report sms)"
  exit 1
fi
echo "::notice title=emulator::the app was stopped, a scam SMS came: it warned once it was back"

# --- For people who install the APK from a file ---
# Android 13+ refuses such an app the notification access until they allow it
# in the app info; the hint on our main screen (restricted_hint) says how.
# Follow that hint in Russian and in Kazakh, tapping by the words on the
# screen. The names it quotes must be the ones Android shows. Getting lost is
# only a warning: a new Android can change its words.
export LC_ALL=C.UTF-8 # grep -i must know Cyrillic: Android shows buttons in capitals
# Android's own screens; since version 15 the refusal belongs to the second app
ANDROID="com.android.settings|com.google.android.permissioncontroller"

# Find where a screen of the app $1 says $2 (x, y). A new screen can take
# seconds to open, and then the thing may be further down.
look_for() {
  local app=$1 try x1 y1 x2 y2
  at=$2
  for try in 1 2 3 4 5 6 7; do
    sleep 1
    adb shell rm -f /sdcard/ui.xml # a failed dump must not leave the old screen
    adb shell uiautomator dump /sdcard/ui.xml > /dev/null 2>&1
    read -r x1 y1 x2 y2 < <(adb shell cat /sdcard/ui.xml | tr '>' '\n' | grep -E "package=\"($app)\"" |
      grep -iE "(text|content-desc)=\"($at)\"" | head -1 |
      grep -oE 'bounds="[^"]*"' | grep -oE '[0-9]+' | tr '\n' ' ')
    if [ -n "$y2" ] && [ $(((y1 + y2) / 2)) -lt 590 ]; then # lower is the navigation bar
      x=$(((x1 + x2) / 2)) y=$(((y1 + y2) / 2))
      return 0
    fi
    if [ -n "$y2" ] || [ $try -ge 3 ]; then adb shell input swipe 160 450 160 200; fi
  done
  return 1
}
tap() { look_for "$1" "$2" && echo "tap '$2'" && adb shell input tap $x $y; }
# clear-task closes Android's settings, which open on top of our screen, and
# opens ours anew, from the top
our_screen() { adb shell am start -W --activity-clear-task -n $PKG/.MainActivity > /dev/null; }
screenshot() { sleep 1; adb exec-out screencap -p > "$OUT/$1.png"; }
# Wait until the access is $1: on or off. Android saves it a bit later. An
# emulator that has stopped answering is neither.
access_is() {
  at="access is $1"
  local try state
  for try in $(seq 1 20); do
    state=$(adb shell "settings get secure enabled_notification_listeners; echo answered")
    case "$1 $state" in
      on*$PKG/*) return 0 ;;
      off*$PKG/*) ;;
      off*answered*) return 0 ;;
    esac
    sleep 1
  done
  return 1
}

# $1: language; $2: folder with our texts in it; then what Android 14 calls
# the switch, "OK" (on 16 "Close"), the three dots and "Allow"
follow_hint() {
  local lang=$1 texts=android/app/src/main/res/$2/strings.xml switch=$3 ok=$4 dots=$5 allow=$6
  ours() { sed -n "s/.*<string name=\"$1\">\(.*\)<\/string>.*/\1/p" $texts; }
  quoted() { ours restricted_hint | grep -oP '«\K[^»]+' | sed -n "$1p"; }
  turn_access_on() { our_screen; tap $PKG "$(ours btn_grant_access)" && tap "$ANDROID" "AI Fraud Detector" && tap "$ANDROID" "$switch"; }
  walk() {
    adb shell cmd notification disallow_listener $PKG/$PKG.NotificationWatcher
    adb shell appops set $PKG ACCESS_RESTRICTED_SETTINGS deny # as after an install from a file
    access_is off && turn_access_on && look_for "$ANDROID" "$(quoted 1)|$(quoted 2)" && tap "$ANDROID" "$ok" && # refused
      our_screen && screenshot 3_hint_$lang &&
      tap $PKG "$(ours btn_app_info)" && tap "$ANDROID" "$dots" && screenshot 4_menu_$lang &&
      tap "$ANDROID" "$(quoted 3)" && turn_access_on && tap "$ANDROID" "$allow" && access_is on
  }

  timeout 60 adb wait-for-device
  for app in $PKG ${ANDROID//|/ }; do adb shell cmd locale set-app-locales $app --locales $lang; done
  if walk || walk; then # a tap can be lost while a screen is still loading
    echo "::notice title=emulator::the hint for an APK installed from a file works ($lang): refused -> App info -> Allow restricted settings -> access is on"
  else
    seen=$(adb shell cat /sdcard/ui.xml | grep -oE '(text|content-desc)="[^"]+"' | cut -d'"' -f2 | tr '\n' '|' | cut -c1-400)
    echo "::warning title=emulator::the hint for an APK installed from a file ($lang): got lost at '$at'; on the screen: $seen"
  fi
}
follow_hint ru values "Доступ к уведомлениям" "ОК|Закрыть" "Ещё" "Разрешить"
follow_hint kk values-kk "Хабарландыруларды пайдалануға рұқсат беру" "Жарайды|Жабу" "Басқа опциялар" "Рұқсат ету"
