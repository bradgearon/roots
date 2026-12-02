# Copyright (c) 2026 We Develop Software LLC. All rights reserved.
# Explicit --speaker build or --discover-voices first-use setup.
param([switch]$ModelsOnly)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$build=Join-Path $root 'build\desktop-surface'
. (Join-Path $PSScriptRoot 'Ensure-SpeakerDependencies.ps1')
$mutex=[System.Threading.Mutex]::new($false,'Local\Roots.NativeSpeaker.Setup.v1')
$held=$false
try{
    try{$held=$mutex.WaitOne([TimeSpan]::FromMinutes(20))}
    catch [System.Threading.AbandonedMutexException]{$held=$true}
    if(-not $held){throw 'Another Roots speaker setup is still running.'}
    Initialize-RootsSpeakerDependencies -ModelsOnly
    if($ModelsOnly){return}
    $backend=Get-RootsSpeakerBackend
    $cache=Join-Path $build 'CMakeCache.txt'
    if(-not (Test-Path -LiteralPath $cache -PathType Leaf)){throw 'Run build-surface.cmd first to configure the native Windows project.'}
    $line=Get-Content -LiteralPath $cache | Where-Object {$_ -match '^CMAKE_COMMAND:INTERNAL='} | Select-Object -First 1
    if(-not $line){throw 'CMake command missing from Surface build cache; run build-surface.cmd.'}
    $cmake=$line.Substring('CMAKE_COMMAND:INTERNAL='.Length)
    $sdkNames=@('ROOTS_NEMO_CMAKE_DIR','ROOTS_SHERPA_INCLUDE','ROOTS_SHERPA_LIBRARY')
    $custom=@($sdkNames | Where-Object {[Environment]::GetEnvironmentVariable($_)})
    if($custom.Count -eq 0){
        Initialize-RootsSpeakerDependencies -SdkOnly
    }elseif($custom.Count -ne $sdkNames.Count){
        throw 'Set all three custom speaker SDK paths or none for pinned provisioning.'
    }
    foreach($name in $sdkNames){
        $value=[Environment]::GetEnvironmentVariable($name)
        if(-not $value -or -not (Test-Path -LiteralPath $value)){throw "Missing speaker SDK path: $name"}
    }
    Write-Host "Roots speaker: configuring native C++ worker (NeMo $backend, CAM++ CPU)."
    & $cmake -S (Join-Path $root 'native\desktop-surface') -B $build '-DROOTS_SURFACE_SPEAKER=ON' "-DROOTS_SPEAKER_VARIANT=$backend" "-DNeMoSpeech_DIR=$env:ROOTS_NEMO_CMAKE_DIR" "-DROOTS_SHERPA_INCLUDE=$env:ROOTS_SHERPA_INCLUDE" "-DROOTS_SHERPA_LIBRARY=$env:ROOTS_SHERPA_LIBRARY" "-DROOTS_SPEAKER_DLL_DIRS=$env:ROOTS_SPEAKER_DLL_DIRS"
    if($LASTEXITCODE -ne 0){throw 'Speaker SDK configuration failed.'}
    & $cmake --build $build --config Release --target roots-speaker-worker --parallel
    if($LASTEXITCODE -ne 0){throw 'Native speaker worker build failed.'}
    $worker=Join-Path $build "speaker-$backend\Release\roots-speaker-worker.exe"
    if(-not (Test-Path -LiteralPath $worker -PathType Leaf)){throw "Speaker build did not produce $worker"}
    Write-Host "Roots speaker: native worker ready: $worker"
}finally{
    if($held){$mutex.ReleaseMutex()}
    $mutex.Dispose()
}
