[CmdletBinding()]
param([switch]$NoOcr,[switch]$NoDetector)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$cmake=(Get-Command cmake.exe -ErrorAction SilentlyContinue | Select-Object -First 1).Source
if (-not $cmake) {
    $vswhere=Join-Path ([Environment]::GetEnvironmentVariable('ProgramFiles(x86)')) 'Microsoft Visual Studio\Installer\vswhere.exe'
    if(Test-Path $vswhere) {
        $vs=& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.CMake.Project -property installationPath
        if($vs){$cmake=Join-Path ($vs | Select-Object -First 1) 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'}
    }
}
if(-not $cmake -or -not (Test-Path $cmake)){throw 'Install Visual Studio C++ CMake tools and the Windows SDK.'}
$source=Join-Path $root 'native\desktop-surface'
$build=Join-Path $root 'build\desktop-surface'
$ocr=if($NoOcr){'OFF'}else{'ON'}
$detector=''
if(-not $NoOcr -and -not $NoDetector){
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'Ensure-DesktopDetector.ps1')
    if($LASTEXITCODE -eq 0){$detector=Join-Path $env:LOCALAPPDATA 'Roots\surface-detector\ort-1.22.0-dml-1.15.4'}
    else {Write-Warning 'Neural detection unavailable; building with the existing full OCR fallback.'}
}
& $cmake -S $source -B $build -G 'Visual Studio 17 2022' -A x64 "-DROOTS_SURFACE_OCR=$ocr" "-DROOTS_SURFACE_DETECTOR_ROOT=$detector"
if($LASTEXITCODE -ne 0){throw 'Surface configure failed.'}
& $cmake --build $build --config Release --parallel
if($LASTEXITCODE -ne 0){throw 'Surface build failed.'}
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'Build-DesktopTree.ps1')
if($LASTEXITCODE -ne 0){throw 'Private Tree library build failed.'}
& dotnet build (Join-Path $root 'src\Wds.Roots.Experience') -c Release
if($LASTEXITCODE -ne 0){throw 'Experience receiver build failed.'}
# Prepare the existing OCR profile while the user explicitly builds Surface,
# rather than launch a provisioning process during sign-in.
if(-not $NoOcr){
    $oldProfile=$env:ROOTS_OCR_LANG
    try{
        if(-not $env:ROOTS_OCR_LANG){$env:ROOTS_OCR_LANG='jpn+eng'}
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'Ensure-DesktopOcr.ps1')
        if($LASTEXITCODE -ne 0){Write-Warning 'OCR provisioning unavailable; Surface can still use its existing OCR fallback.'}
    }finally{$env:ROOTS_OCR_LANG=$oldProfile}
}
Write-Host 'Surface build complete. Use launch-surface.cmd to watch the foreground desktop.'
