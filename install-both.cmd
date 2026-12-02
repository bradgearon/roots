call build-android.cmd :app:assembleDebug && adb -d install -r "android\app\build\outputs\apk\debug\app-debug.apk"
call build-android.cmd :app:assembleDebug && adb -e install -r "android\app\build\outputs\apk\debug\app-debug.apk"
