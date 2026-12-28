#!/usr/bin/env bash
# After "adb install": wait until Android has told everyone about it. It does so
# seconds later (18 s were seen), and removes our notifications at that moment,
# also those just posted. On a phone people switch the app on long after that.
for i in $(seq 1 60); do
  timeout 20 adb logcat -d -v epoch -b events,main | python3 android/ci/warning_report.py handled && exit
  sleep 1
done
echo "::warning title=emulator::a minute after adb install Android has still not handled our installation: it can remove our warnings later"
