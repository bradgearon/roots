# Local Roots Windows runner

The self-hosted Windows runner is an **orchestrator**, not the lifetime owner
of Roots. This workflow runs only on pushes to the configured trusted
feature/lotus-cognitive-state branch or manual dispatch on that branch.
There are no PR, issue-comment, arbitrary command, or external webhook triggers.

## Setup

1. Register the Windows x64 runner with this repository, add the custom label
   roots, and start run.cmd from an ordinary Windows user session. Use a
   dedicated non-admin development account where possible. Repository access
   is read-only in this workflow; no PAT or new secret is required. A public
   repo is not a security boundary for a self-hosted runner: audit the other
   workflow triggers, restrict repository writers, and prefer a private repo
   or isolated machine/account for the runner.
2. Ensure the runner account has U: available, Visual Studio 2022 C++/WDK,
   .NET 9, CUDA/CMake, Rust/cargo-ndk, Android SDK/NDK/JDK/Gradle and the
   existing Six Stars checkout. Set SIX_STARS_ROOT or configure the adjacent
   U:\six-stars-solution-2 checkout. Set AI_ROOT and other runtime environment
   settings persistently for the Windows account, not only in a terminal.
   Provision the firewall using the ordinary launcher once if LAN mode is
   wanted; the deployment launcher never prompts for elevation.
3. Under Settings > Secrets and variables > Actions > Variables, optionally
   set ROOTS_RUNNER_HOME (default U:\roots-runner; must not be U:\roots),
   ROOTS_RUNNER_ANDROID_VULKAN=1, ROOTS_RUNNER_SPEAKER=0 (skip optional speaker
   worker build), ROOTS_RUNNER_LOCAL_ONLY=1 or ROOTS_RUNNER_NODE=1. Node and
   local-only cannot be combined. No drivers are installed, no phone is
   modified, and no signing or admin operation is performed.
4. Merge this change into the configured branch. Its next push requests a
   build automatically. GitHub manual workflow dispatch requires the
   workflow on the default branch; until then use the trusted branch push
   or the local commands below. Do not register the runner to a public
   repository you do not control.

## Lifecycle

The manager maintains two dedicated full source/build slots (a and b).
It fetches the branch tip using the public HTTPS origin, checks the exact
workflow SHA, and refuses stale queued runs. It leaves U:\roots untouched
(except reading Android local.properties to seed an empty slot).

Every new requested revision invokes the existing build entry points
(Whirlwind desktop+Android, native Tree, Surface, Speech, Bluetooth driver
build only, CUDA poetic engine, Android native brain and APK, managed BLE,
Host and Lotus) and the host/contract/transport/Lotus/intelligence/public
Axon checks. Underlying Cargo, MSBuild, Gradle and CMake builds reuse
their slot's incremental caches. It does not implement a separate per-file
dependency graph. An already healthy identical commit skips the build
unless forced. The first two builds require substantial disk space and
time; each slot contains its own native/Android/CUDA build outputs.

Build writes a receipt only after the required commands and output checks
pass. Deploy accepts only the exact successful run/commit. It never stops
the old task during the build. The separate prebuilt launch path executes
launch.cmd --prebuilt without compiling or prompting. Model provisioning
inside the host remains normal, and must complete before readiness.
The Android APK is built, not installed. The separate poetic CUDA engine
is built, not automatically selected for inference.

The managed task uses the current interactive Windows identity, limited
privileges, no execution time limit and bounded automatic failure retries.
Its supervisor starts the launcher suspended, assigns it to a Windows
kill-on-close job object, then resumes it. Stopping the scheduled task
ends only its owned process tree, not arbitrary dotnet or llama processes.
The runner can exit while Roots stays running. The task requires the
user to be logged in; it is not an automatic boot service. The launcher
currently uses forced owned-job termination on stop, not a graceful Ctrl+C.
A manually launched Roots instance is not adopted or terminated; stop it
yourself before the first deployment.

Deploy verifies the local translation health API and that the port owner
is the candidate slot's host. Failed startup stops the candidate and
restores the previous task action; if it was running, it is restarted and
checked. A forced cancellation or power loss during the short cutover can
leave an interrupted state. A task/active-receipt mismatch fails closed;
inspect Task Scheduler and restore the previously successful slot before
building again. Runtime health is a translation-host readiness check, not
a comprehensive GPU, capture, or Android integration test.

The supervisor writes local stdout/stderr in a or b\logs\runner-host.log.
Runtime logs, prompts, device keys, and APKs are not published to GitHub
automatically. Ordinary compiler output is in the workflow log (public if
the repository is public); review it for sensitive local paths or output.
There is no arbitrary shell dispatch, no repository push from the runner,
no automatic driver installation, and no automatic process takeover.

## Local commands

From the merged checkout, in Windows PowerShell:

    $sha = (git rev-parse HEAD).Trim()
    $run = "local-" + [Guid]::NewGuid().ToString("N")
    .\scripts\Invoke-RootsRunner.ps1 -Phase Build -Commit $sha -RunId $run
    .\scripts\Invoke-RootsRunner.ps1 -Phase Deploy -Commit $sha -RunId $run
    .\scripts\Invoke-RootsRunner.ps1 -Phase Status
    .\scripts\Invoke-RootsRunner.ps1 -Phase Restart
    .\scripts\Invoke-RootsRunner.ps1 -Phase Stop
    .\scripts\Invoke-RootsRunner.ps1 -Phase Start

Use the same HomePath on all operations if overridden. The build must match
the remote branch tip and include the prebuilt launcher/supervisor changes.
For the initial test use the configured branch, not an unmerged PR head.
