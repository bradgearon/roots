$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
if(-not $env:SIX_STARS_ROOT -or -not (Test-Path (Join-Path $env:SIX_STARS_ROOT 'src\Wds.SixStars.Api\Wds.SixStars.Api.csproj'))){throw 'Set SIX_STARS_ROOT to the existing Six Stars source checkout.'}
$build=Join-Path $root 'build\desktop-surface'
$line=Get-Content (Join-Path $build 'CMakeCache.txt') | Where-Object {$_ -match '^CMAKE_COMMAND:INTERNAL='} | Select-Object -First 1
if(-not $line){throw 'Run build-surface.cmd first.'}
$cmake=$line.Substring('CMAKE_COMMAND:INTERNAL='.Length)
& $cmake --build $build --config Release --target roots-surface-audio --parallel
if($LASTEXITCODE -ne 0){throw 'Speech native build failed.'}
if($env:ROOTS_SPEAKER_BUILD -eq '1'){
    $sdkNames=@('ROOTS_NEMO_CMAKE_DIR','ROOTS_SHERPA_INCLUDE','ROOTS_SHERPA_LIBRARY')
    $custom=@($sdkNames | Where-Object {[Environment]::GetEnvironmentVariable($_)})
    if($custom.Count -eq 0){
        . (Join-Path $PSScriptRoot 'Ensure-SpeakerDependencies.ps1')
        Initialize-RootsSpeakerDependencies
    }elseif($custom.Count -ne $sdkNames.Count){
        throw 'Set all three custom speaker SDK paths or none for automatic pinned provisioning.'
    }
    foreach($name in $sdkNames){
        $value=[Environment]::GetEnvironmentVariable($name)
        if(-not $value -or -not (Test-Path $value)){throw "Configure explicit existing SDK path: $name"}
    }
    & $cmake -S (Join-Path $root 'native\desktop-surface') -B $build '-DROOTS_SURFACE_SPEAKER=ON' "-DNeMoSpeech_DIR=$env:ROOTS_NEMO_CMAKE_DIR" "-DROOTS_SHERPA_INCLUDE=$env:ROOTS_SHERPA_INCLUDE" "-DROOTS_SHERPA_LIBRARY=$env:ROOTS_SHERPA_LIBRARY" "-DROOTS_SPEAKER_DLL_DIRS=$env:ROOTS_SPEAKER_DLL_DIRS"
    if($LASTEXITCODE -ne 0){throw 'Speaker SDK configuration failed.'}
    & $cmake --build $build --config Release --target roots-speaker-worker --parallel
    if($LASTEXITCODE -ne 0){throw 'Native speaker worker build failed.'}
}
& dotnet build (Join-Path $root 'src\Wds.Roots.Speech') -c Release
if($LASTEXITCODE -ne 0){throw 'Speech managed build failed.'}
Write-Host 'Speech build complete. Run launch-speech.cmd --help.'
