#!/usr/bin/env bash
# The unit tests that compare the app with the website, run on a real Android.
# A phone has its own regex engine, Unicode tables and compiler, so the same
# code could give other numbers there than on the build machine's Java.
#   device_tests.sh pack   after "gradle testDebugUnitTest": makes device-tests.jar
#   device_tests.sh run    with an emulator or a phone attached
set -euo pipefail
cd "$(dirname "$0")/../.."
JAR=device-tests.jar
# all of them, except the one that brings its own simulated Android
TESTS=$(cd android/app/src/test/java && ls kz/aifrauddetector/*Test.kt | grep -v FlowTest | sed 's/\.kt$//' | tr '/\n' '. ')

if [ "$1" = pack ]; then
  library() { find ~/.gradle/caches/modules-2 -name "$1" | head -1; }
  find android/app/build/tmp/kotlin-classes/debug* -name '*.class' ! -name 'FlowTest*' > classes.txt
  "$(ls "$ANDROID_HOME"/build-tools/*/d8 | sort -V | tail -1)" --min-api 26 --output $JAR \
    --lib "$ANDROID_HOME/platforms/android-35/android.jar" \
    "$(library 'kotlin-stdlib-2.0.21.jar')" "$(library 'junit-4.13.2.jar')" "$(library 'hamcrest-core-1.3.jar')" @classes.txt
  ls -la $JAR
else
  T=/data/local/tmp/device-tests # the tests open these files by the same relative paths
  adb shell "rm -rf $T; mkdir -p $T/android/app/src/main $T/android/app/src/test $T/browser-extension/tests $T/data/real"
  adb push $JAR $T/
  adb push android/app/src/main/assets $T/android/app/src/main/
  adb push android/app/src/test/resources $T/android/app/src/test/
  adb push browser-extension/ensemble_model.json $T/browser-extension/
  adb push browser-extension/tests/ensemble_golden.json browser-extension/tests/translit_golden.json $T/browser-extension/tests/
  adb push data/real/team_real_messages_TEMPLATE.csv $T/data/real/
  adb shell "cd $T/android/app && CLASSPATH=$T/$JAR app_process /system/bin org.junit.runner.JUnitCore $TESTS" 2>&1 | tee device-tests.log || true
  if grep -q "^OK (" device-tests.log; then
    echo "::notice title=emulator::the same numbers as on the website: $(grep -oE "^OK \(.*|[0-9]+ messages in .*" device-tests.log | tr '\n' ' ')"
  else
    why=$(grep -A1 "^[0-9]*) " device-tests.log || tail -3 device-tests.log)
    echo "::error title=emulator::the comparison with the website failed on this Android: $(echo "$why" | tr '\n' ' ' | cut -c1-600)"
    exit 1
  fi
fi
