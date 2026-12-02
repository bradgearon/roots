$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$sixProject='src\Wds.SixStars.Api\Wds.SixStars.Api.csproj'
if(-not $env:SIX_STARS_ROOT){
    $parent=Split-Path -Parent $root
    $candidates=@(Get-ChildItem -LiteralPath $parent -Directory | Where-Object {
        (Test-Path -LiteralPath (Join-Path $_.FullName $sixProject) -PathType Leaf)
    })
    if($candidates.Count -eq 1){
        $env:SIX_STARS_ROOT=$candidates[0].FullName
        Write-Host "Using adjacent Six Stars source project: $env:SIX_STARS_ROOT"
    }else{throw 'The speech build reuses Wds.SixStars.Api. Set SIX_STARS_ROOT to the existing checkout (none or multiple adjacent projects found).'}
}
if(-not (Test-Path -LiteralPath (Join-Path $env:SIX_STARS_ROOT $sixProject) -PathType Leaf)){throw 'SIX_STARS_ROOT does not contain Wds.SixStars.Api.csproj.'}
$build=Join-Path $root 'build\desktop-surface'
$line=Get-Content (Join-Path $build 'CMakeCache.txt') | Where-Object {$_ -match '^CMAKE_COMMAND:INTERNAL='} | Select-Object -First 1
if(-not $line){throw 'Run build-surface.cmd first.'}
$cmake=$line.Substring('CMAKE_COMMAND:INTERNAL='.Length)
& $cmake --build $build --config Release --target roots-surface-audio --parallel
if($LASTEXITCODE -ne 0){throw 'Speech native build failed.'}
if($env:ROOTS_INWORLD_SKIP_BUILD -ne '1'){
    . (Join-Path $PSScriptRoot 'Ensure-NativeInworld.ps1')
    Initialize-RootsNativeInworld
    & $cmake -S (Join-Path $root 'native\desktop-surface') -B $build "-DROOTS_INWORLD_SDK_ROOT=$env:ROOTS_INWORLD_SDK_ROOT"
    if($LASTEXITCODE -ne 0){throw 'Native Inworld configuration failed.'}
    & $cmake --build $build --config Release --target roots-inworld-worker --parallel
    if($LASTEXITCODE -ne 0){throw 'Native Inworld build failed.'}
    Set-Content -LiteralPath (Join-Path $build 'inworld\Release\backend.txt') -Value $env:ROOTS_INWORLD_DEVICE -Encoding Ascii
}
if($env:ROOTS_SPEAKER_BUILD -eq '1'){
    & (Join-Path $PSScriptRoot 'Ensure-NativeSpeaker.ps1')
    try{ & (Join-Path $PSScriptRoot 'Ensure-VoiceReadingModel.ps1') }
    catch{Write-Warning "Optional voice neural reading setup failed: $($_.Exception.Message)"}
    try{ & (Join-Path $PSScriptRoot 'Ensure-VoiceReadingRuntime.ps1') }
    catch{Write-Warning "Optional voice neural reading runtime setup failed: $($_.Exception.Message)"}
}
& dotnet build (Join-Path $root 'src\Wds.Roots.Speech') -c Release
if($LASTEXITCODE -ne 0){throw 'Speech managed build failed.'}
# Stage the actual selected profile and reference into the application output
# even if the local Six Stars project does not propagate Content items.
$speechDir=Join-Path $root 'src\Wds.Roots.Speech'
$targetDir=(& dotnet msbuild (Join-Path $speechDir 'Wds.Roots.Speech.csproj') -nologo -p:Configuration=Release -getProperty:TargetDir | Out-String).Trim()
if($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath (Join-Path $targetDir 'Wds.Roots.Speech.dll') -PathType Leaf)){throw 'Cannot locate built speech output.'}
$content=Join-Path $env:SIX_STARS_ROOT 'src\Wds.SixStars.Api\Content'
foreach($name in @('elusiaa','benaveil')){
$profile=Join-Path $content "Stars\$name.json"
if(Test-Path -LiteralPath $profile -PathType Leaf){
    $p=Get-Content -LiteralPath $profile -Raw | ConvertFrom-Json
    $stars=Join-Path $targetDir 'Content\Stars'
    New-Item -ItemType Directory -Force -Path $stars | Out-Null
    Copy-Item -LiteralPath $profile -Destination (Join-Path $stars "$name.json") -Force
    $clone=[string]$p.voiceCloneAudioFile
    if($clone -and -not [IO.Path]::IsPathRooted($clone) -and $clone -eq [IO.Path]::GetFileName($clone)){
        $source=Join-Path (Join-Path $content 'VoiceClones') $clone
        if(Test-Path -LiteralPath $source -PathType Leaf){
            $voices=Join-Path $targetDir 'Content\VoiceClones'
            New-Item -ItemType Directory -Force -Path $voices | Out-Null
            Copy-Item -LiteralPath $source -Destination (Join-Path $voices $clone) -Force
        }else{Write-Warning "$name reference is missing: $source. Use a registered voice ID or configure the local WAV."}
    }
}else{Write-Warning "$name profile not found: $profile. Select a registered voice explicitly."}
}
# Use the same backend resolution as the standalone first-use installer.
. (Join-Path $PSScriptRoot 'Ensure-SpeakerDependencies.ps1')
$speakerBackend=Get-RootsSpeakerBackend
$speaker=Join-Path $build "speaker-$speakerBackend\Release\roots-speaker-worker.exe"
if(-not (Test-Path -LiteralPath $speaker -PathType Leaf) -and (-not $env:ROOTS_SPEAKER_WORKER -or -not (Test-Path -LiteralPath $env:ROOTS_SPEAKER_WORKER -PathType Leaf))){
    Write-Host 'Optional speaker worker not built. First normal interpretation launch provisions the pinned native worker automatically; build-speech.cmd --speaker prepares it in advance.'
}
Write-Host 'Speech build complete. Run launch-speech.cmd --help.'
