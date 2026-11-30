$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
if(-not $env:SIX_STARS_ROOT -or -not (Test-Path (Join-Path $env:SIX_STARS_ROOT 'src\Wds.SixStars.Api\Wds.SixStars.Api.csproj'))){throw 'Set SIX_STARS_ROOT to the existing Six Stars source checkout.'}
$build=Join-Path $root 'build\desktop-surface'
$line=Get-Content (Join-Path $build 'CMakeCache.txt') | Where-Object {$_ -match '^CMAKE_COMMAND:INTERNAL='} | Select-Object -First 1
if(-not $line){throw 'Run build-surface.cmd first.'}
$cmake=$line.Substring('CMAKE_COMMAND:INTERNAL='.Length)
& $cmake --build $build --config Release --target roots-surface-audio --parallel
if($LASTEXITCODE -ne 0){throw 'Speech native build failed.'}
& dotnet build (Join-Path $root 'src\Wds.Roots.Speech') -c Release
if($LASTEXITCODE -ne 0){throw 'Speech managed build failed.'}
Write-Host 'Speech build complete. Run launch-speech.cmd --help.'
