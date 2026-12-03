# Windows PowerShell 5.1 compatible. Two isolated checkouts; never modifies the
# developer checkout or pushes to GitHub. All execution is a fixed allowlist.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('Build','Deploy','Status','Start','Stop','Restart')][string]$Phase,
    [string]$HomePath = 'U:\roots-runner',
    [string]$Commit = $env:GITHUB_SHA,
    [string]$RunId = "$($env:GITHUB_RUN_ID)-$($env:GITHUB_RUN_ATTEMPT)",
    [switch]$Force
)
$ErrorActionPreference = 'Stop'
$repo = 'https://github.com/bradgearon/roots.git'
$branch = 'feature/lotus-cognitive-state'
$taskName = 'Roots-Runner-Host'
$description = 'Roots runner managed host; do not change the task action manually.'
$homeDir = [IO.Path]::GetFullPath($HomePath).TrimEnd('\')
if ($homeDir -notmatch '^[A-Za-z]:\\[A-Za-z0-9_ .\\-]+$') { throw 'Use a dedicated absolute local runner directory.' }
if ($homeDir -ieq 'U:\roots') { throw 'Runner storage must not be the development checkout.' }
New-Item -ItemType Directory -Force $homeDir | Out-Null
$slots = @((Join-Path $homeDir 'a'),(Join-Path $homeDir 'b'))
$receiptPath = Join-Path $homeDir 'candidate.json'
$activePath = Join-Path $homeDir 'active.json'
$account = [Security.Principal.WindowsIdentity]::GetCurrent()
if ($account.IsSystem -or $account.IsGuest -or $account.Name -match '^(NT AUTHORITY|NT SERVICE)\\') {
    throw 'Run the runner interactively as the dedicated Windows development user, not a system service account.'
}
$env:GIT_TERMINAL_PROMPT = '0'
function Read-State([string]$Path) {
    if (Test-Path -LiteralPath $Path) {
        return (Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json)
    }
    return $null
}
function Write-State([string]$Path,$Value) {
    $tmp = "$Path.$PID.tmp"
    $Value | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $tmp -Encoding UTF8
    if (Test-Path -LiteralPath $Path) { [IO.File]::Replace($tmp,$Path,$null) }
    else { [IO.File]::Move($tmp,$Path) }
}
function Get-ManagedTask {
    $t = Get-ScheduledTask -TaskName $taskName -TaskPath '\' -ErrorAction SilentlyContinue
    if ($t) {
        if ($t.Description -ne $description -or @($t.Actions).Count -ne 1 -or
            $slots -notcontains $t.Actions[0].WorkingDirectory) {
            throw 'The task name is occupied by an unmanaged task or another runner directory.'
        }
        $taskUser = $t.Principal.UserId
        if ($taskUser -match '^S-\d-') { $sid = $taskUser }
        else { $sid = (New-Object Security.Principal.NTAccount($taskUser)).Translate([Security.Principal.SecurityIdentifier]).Value }
        if ($sid -ne $account.User.Value) { throw 'Existing task belongs to a different Windows user.' }
    }
    return $t
}
function Native([string]$Exe,[string[]]$Arguments) {
    Write-Host ">> $Exe $($Arguments -join ' ')"
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with exit code $LASTEXITCODE." }
}
function Git-Value([string]$Slot,[string[]]$Arguments) {
    $value = & git -C $Slot @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Git operation failed: $($Arguments -join ' ')" }
    return (($value | Out-String).Trim())
}
function Assert-Commit {
    if ($Commit -notmatch '^[a-fA-F0-9]{40}$') { throw 'An exact commit SHA is required.' }
    if ($RunId -notmatch '^[a-zA-Z0-9_-]{1,100}$' -or $RunId -eq '-') { throw 'A build run identifier is required.' }
}
function Assert-Outputs([string]$Slot) {
    foreach ($file in @(
        'src\Wds.Roots.Host\bin\Release\net9.0\Wds.Roots.Host.dll',
        'build\desktop-tree\Release\roots_tree.dll',
        'build\desktop-surface\Release\roots-surface.exe',
        'native\whirlwind\target\release\roots-whirlwind.exe',
        'android\.roots-whirlwind\jniLibs\arm64-v8a\libroots_whirlwind.so',
        'android\.roots-brain\jniLibs\arm64-v8a\libroots_plamo.so',
        'android\app\build\outputs\apk\debug\app-debug.apk',
        'src\Wds.Roots.Lotus\bin\Release\net9.0-windows\Wds.Roots.Lotus.exe',
        'build\windows-bluetooth-telephone\roots-bt-telephone.exe'
    )) {
        if (-not (Test-Path -LiteralPath (Join-Path $Slot $file) -PathType Leaf)) { throw "Missing build output: $file" }
    }
    if (-not (Get-ChildItem (Join-Path $Slot 'build\poetic-quest\bin') -Filter llama-server.exe -Recurse -File | Select-Object -First 1)) {
        throw 'Missing CUDA poetic engine executable.'
    }
}
function Test-Health([string]$Slot) {
    try {
        $task = Get-ManagedTask
        if (-not $task -or $task.State -ne 'Running' -or $task.Actions[0].WorkingDirectory -ine $Slot) { return $false }
        $dll = Join-Path $Slot 'src\Wds.Roots.Host\bin\Release\net9.0\Wds.Roots.Host.dll'
        $owners = @(Get-NetTCPConnection -State Listen -LocalPort 8224 -ErrorAction Stop | Select-Object -ExpandProperty OwningProcess -Unique)
        $owned = $false
        foreach ($owner in $owners) {
            $process = Get-CimInstance Win32_Process -Filter "ProcessId=$owner" -ErrorAction Stop
            if ($process.CommandLine -and $process.CommandLine.IndexOf($dll,[StringComparison]::OrdinalIgnoreCase) -ge 0) { $owned = $true }
        }
        if (-not $owned) { return $false }
        $reply = Invoke-RestMethod -Uri 'http://127.0.0.1:8224/api/translation/v1/health' -TimeoutSec 3
        return ($reply.ok -eq $true -and $reply.capability -eq 'translate')
    } catch { return $false }
}
function Wait-Healthy([string]$Slot) {
    $end = [DateTime]::UtcNow.AddMinutes(5)
    do {
        if (Test-Health $Slot) { return }
        Start-Sleep -Seconds 3
    } while ([DateTime]::UtcNow -lt $end)
    throw "Roots did not become healthy in five minutes. Inspect $Slot\logs\runner-host.log locally."
}
function Wait-Stopped {
    $end = [DateTime]::UtcNow.AddSeconds(45)
    do {
        $task = Get-ManagedTask
        $listeners = @(Get-NetTCPConnection -State Listen -LocalPort 8081,8223,8224 -ErrorAction SilentlyContinue)
        if ((!$task -or $task.State -notin @('Running','Queued')) -and !$listeners.Count) { return }
        Start-Sleep -Seconds 1
    } while ([DateTime]::UtcNow -lt $end)
    throw 'A Roots/model port remains occupied or the managed task has not stopped. No unrelated process will be killed.'
}
function Stop-OwnedTask {
    $task = Get-ManagedTask
    if ($task -and $task.State -in @('Running','Queued')) {
        Stop-ScheduledTask -TaskName $taskName -TaskPath '\'
    }
    Wait-Stopped
}
function New-HostAction([string]$Slot) {
    $file = Join-Path $Slot 'scripts\Run-RootsRunnerHost.ps1'
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw 'Missing prebuilt host supervisor.' }
    $arguments = '-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "' + $file + '"'
    if ($env:ROOTS_RUNNER_LOCAL_ONLY -eq '1') { $arguments += ' -LocalOnly' }
    if ($env:ROOTS_RUNNER_NODE -eq '1') { $arguments += ' -Node' }
    if ($env:ROOTS_RUNNER_LOCAL_ONLY -eq '1' -and $env:ROOTS_RUNNER_NODE -eq '1') { throw 'Local-only and node cannot both be enabled.' }
    return (New-ScheduledTaskAction -Execute (Join-Path $PSHOME 'powershell.exe') -Argument $arguments -WorkingDirectory $Slot)
}
function Set-HostTask($Action) {
    if (Get-ManagedTask) {
        Set-ScheduledTask -TaskName $taskName -TaskPath '\' -Action $Action | Out-Null
    } else {
        $principal = New-ScheduledTaskPrincipal -UserId $account.Name -LogonType Interactive -RunLevel Limited
        $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
        Register-ScheduledTask -TaskName $taskName -TaskPath '\' -Action $Action -Principal $principal -Settings $settings -Description $description | Out-Null
    }
}
function Initialize-Compiler {
    if ($env:VSCMD_ARG_TGT_ARCH -eq 'x64') { return }
    $vswhere = Join-Path ([Environment]::GetEnvironmentVariable('ProgramFiles(x86)')) 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (!(Test-Path $vswhere)) { throw 'Visual Studio 2022 build tools not found.' }
    $vs = & $vswhere -latest -version '[17.0,18.0)' -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
    if (!$vs) { throw 'Visual Studio 2022 x64 C++ tools not found.' }
    Import-Module (Join-Path $vs 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
}
function Build-Slot([string]$Slot) {
    if (!(Test-Path (Join-Path $Slot '.git'))) {
        if ((Test-Path $Slot) -and (Get-ChildItem -LiteralPath $Slot -Force | Select-Object -First 1)) { throw 'Refusing to use a nonempty unmanaged slot.' }
        Native git @('clone','--no-checkout','--single-branch','--branch',$branch,$repo,$Slot)
    }
    if ((Git-Value $Slot @('remote','get-url','origin')) -ne $repo) { throw 'Unexpected origin in runner slot.' }
    Native git @('-C',$Slot,'fetch','--no-tags','origin',"refs/heads/$branch")
    $tip = Git-Value $Slot @('rev-parse','FETCH_HEAD')
    if ($tip -ne $Commit) { throw 'This run no longer matches the trusted branch head; run the latest commit instead.' }
    Native git @('-C',$Slot,'checkout','--detach','--force',$Commit)
    if ((Git-Value $Slot @('rev-parse','HEAD')) -ne $Commit) { throw 'Wrong source revision.' }
    # Android Studio path configuration only, not developer credentials or Git config.
    $localProperties = Join-Path $Slot 'android\local.properties'
    $referenceProperties = 'U:\roots\android\local.properties'
    if (!(Test-Path $localProperties) -and (Test-Path $referenceProperties)) {
        Copy-Item -LiteralPath $referenceProperties -Destination $localProperties
    }
    if (!$env:SIX_STARS_ROOT -and (Test-Path 'U:\six-stars-solution-2\src\Wds.SixStars.Api\Wds.SixStars.Api.csproj')) {
        $env:SIX_STARS_ROOT = 'U:\six-stars-solution-2'
    }
    Initialize-Compiler
    Push-Location $Slot
    try {
        # The underlying tools keep their native incremental caches per slot.
        # No clean builds are requested; dependencies can rebuild as necessary.
        # Independent CUDA engine and source live inside this slot too.
        Native '.\build-whirlwind.cmd' @('all')
        Native '.\build-desktop-tree.cmd' @()
        Native '.\build-surface.cmd' @()
        $speechArgs = @()
        if ($env:ROOTS_RUNNER_SPEAKER -ne '0') { $speechArgs = @('--speaker') }
        Native '.\build-speech.cmd' $speechArgs
        Native '.\build-bluetooth-telephone.cmd' @()
        Native '.\build-poetic-quest.cmd' @('-Source',(Join-Path $Slot 'build\poetic-source'),'-Build',(Join-Path $Slot 'build\poetic-quest'))
        $brainArgs = @()
        if ($env:ROOTS_RUNNER_ANDROID_VULKAN -eq '1') { $brainArgs = @('-Vulkan') }
        Native '.\build-brain.cmd' $brainArgs
        Native '.\build-android.cmd' @(':app:assembleDebug','-ProotsUsePrebuiltBrain=true')
        Native 'powershell.exe' @('-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass','-File','scripts\Install-LanguageDetectorModel.ps1')
        Native 'dotnet' @('build','src\Wds.Roots.BleDiscovery','-c','Release')
        Native 'dotnet' @('build','src\Wds.Roots.Host','-c','Release')
        Native 'dotnet' @('build','src\Wds.Roots.Lotus','-c','Release')
        # No model download or live phone interaction in automated tests.
        foreach ($test in @('Roots.HostChecks','Roots.ContractChecks','Roots.TransportChecks','Roots.LotusChecks','Roots.IntelligenceChecks','Roots.PublicAxonChecks')) {
            Native 'dotnet' @('run','--project',"tests\$test",'-c','Release')
        }
        Assert-Outputs $Slot
        if ((Git-Value $Slot @('rev-parse','HEAD')) -ne $Commit -or (Git-Value $Slot @('status','--porcelain','--untracked-files=no'))) {
            throw 'Tracked source changed during build; refusing deployment.'
        }
    } finally { Pop-Location }
}
# The Actions concurrency group serializes runs. The local lock also excludes
# manually invoked build/deploy/control operations.
$lock = [IO.File]::Open((Join-Path $homeDir 'operation.lock'),[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
try {
    switch ($Phase) {
        'Build' {
            Assert-Commit
            Remove-Item -LiteralPath $receiptPath -Force -ErrorAction SilentlyContinue
            $task = Get-ManagedTask
            $active = Read-State $activePath
            $liveSlot = if ($task) { $task.Actions[0].WorkingDirectory } elseif ($active) { $active.slot } else { $null }
            if ($active -and $slots -notcontains $active.slot) { throw 'Invalid active slot receipt.' }
            if ($active -and $task -and $active.slot -ine $liveSlot) {
                throw 'Interrupted deployment: active receipt and task disagree. Inspect task and restore the known-good slot before another build.'
            }
            if (!$Force -and $task -and $active -and $active.commit -eq $Commit -and (Test-Health $liveSlot)) {
                Write-Host 'Requested commit is already running and healthy.'
                Write-State $receiptPath @{run=$RunId;commit=$Commit;slot=$liveSlot;noop=$true}
                break
            }
            $slot = @($slots | Where-Object { $_ -ine $liveSlot })[0]
            Build-Slot $slot
            Write-State $receiptPath @{run=$RunId;commit=$Commit;slot=$slot;noop=$false;builtUtc=[DateTime]::UtcNow.ToString('o')}
            Write-Host "Build and checks succeeded: $Commit in $slot"
        }
        'Deploy' {
            Assert-Commit
            $candidate = Read-State $receiptPath
            if (!$candidate -or $candidate.run -ne $RunId -or $candidate.commit -ne $Commit -or $slots -notcontains $candidate.slot) {
                throw 'No successful matching build receipt. The running instance is unchanged.'
            }
            $slot = $candidate.slot
            if ($candidate.noop) {
                if (!(Test-Health $slot)) { throw 'Previously healthy instance is no longer healthy.' }
                break
            }
            if ((Git-Value $slot @('rev-parse','HEAD')) -ne $Commit -or (Git-Value $slot @('status','--porcelain','--untracked-files=no'))) { throw 'Candidate source changed after build.' }
            Assert-Outputs $slot
            $old = Get-ManagedTask
            $oldAction = if ($old) { $old.Actions[0] } else { $null }
            $wasRunning = $old -and $old.State -eq 'Running'
            if ($oldAction -and $oldAction.WorkingDirectory -ieq $slot) { throw 'Candidate slot is already registered as the active task.' }
            $action = New-HostAction $slot
            Stop-OwnedTask
            try {
                Set-HostTask $action
                Start-ScheduledTask -TaskName $taskName -TaskPath '\'
                Wait-Healthy $slot
                Write-State $activePath @{slot=$slot;commit=$Commit;deployedUtc=[DateTime]::UtcNow.ToString('o')}
                Write-Host "Deployment healthy: $Commit"
            } catch {
                $failure = $_
                Write-Warning 'New instance failed; restoring the previous managed task.'
                Stop-OwnedTask
                if ($oldAction) {
                    Set-HostTask $oldAction
                    if ($wasRunning) {
                        Start-ScheduledTask -TaskName $taskName -TaskPath '\'
                        Wait-Healthy $oldAction.WorkingDirectory
                        Write-Host 'Previous instance restored and healthy.'
                    }
                } elseif (Get-ManagedTask) {
                    Unregister-ScheduledTask -TaskName $taskName -TaskPath '\' -Confirm:$false
                }
                throw $failure
            }
        }
        'Stop' { Stop-OwnedTask; Write-Host 'Managed host stopped.' }
        'Start' {
            $task = Get-ManagedTask
            if (!$task) { throw 'No successful deployment has registered a task.' }
            if ($task.State -ne 'Running') { Start-ScheduledTask -TaskName $taskName -TaskPath '\' }
            Wait-Healthy $task.Actions[0].WorkingDirectory
            Write-Host 'Managed host healthy.'
        }
        'Restart' {
            $task = Get-ManagedTask
            if (!$task) { throw 'No managed host to restart.' }
            Stop-OwnedTask
            Start-ScheduledTask -TaskName $taskName -TaskPath '\'
            Wait-Healthy $task.Actions[0].WorkingDirectory
            Write-Host 'Managed host restarted and healthy.'
        }
        'Status' {
            $task = Get-ManagedTask
            $active = Read-State $activePath
            $healthy = if ($task) { Test-Health $task.Actions[0].WorkingDirectory } else { $false }
            [pscustomobject]@{taskState=if($task){[string]$task.State}else{'NotRegistered'};activeCommit=if($active){$active.commit}else{$null};healthy=$healthy} | ConvertTo-Json
        }
    }
} finally { $lock.Dispose() }
