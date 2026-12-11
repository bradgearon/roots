# Android X overlay power budget

Status: implemented scheduling changes; physical power measurement pending.

Capture defaults off and existing installs receive one-time pause, preserving stored knowledge. Explicit re-enable persists. Ordinary translation and user-triggered expression remain independent. Disabled capture avoids startup GGUF/English backfill work. Opt-in capture samples at most once per second; automatic snapshot compilation coalesces at 30 seconds; diagnostics stats coalesce at 10 seconds. Explicit Tree operations remain available.

Scroll scans coalesced at 160ms (previously 65ms), settled scan retained; idle recovery 2.5s and cache refresh 500ms. Automatic new translation waits 450ms after actual scroll; visible-only admission; manual immediate. Stale queued/fallback jobs check demand before expensive work; already executing native jobs are not forcibly interrupted. Emotion analysis max 2 parallel, polls 1–1.5s, cancels after movement. Paired route maintenance only starts from confirmed foreground X with desktop translation enabled and stops after 30s outside/screen off; 60s maintenance while active. Existing peer sharing/other independent background services unchanged.

Measure 15-minute same-feed sessions with capture disabled/enabled, translation manual/auto, remote/phone and emotion off/on. Compare Android battery usage, CPU time, wakeups, network bytes, Roots logcat scheduling, actual visible translation latency. Android battery attribution is not a direct measure of absolute energy. No battery saving percentage asserted before device profiling.

Foreground route shutdown uses one fixed grace deadline rather than extending it on unrelated app events. Overlay diagnostic preference writes are sampled at most every two seconds per lane, except changes of consent/mode/foreground. Demand is rechecked before local model load and generation. Pure JVM timing tests cover the idle and capture thresholds.
