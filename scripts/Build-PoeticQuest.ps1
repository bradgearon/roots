param(
    [string]$Source=(Join-Path $env:LOCALAPPDATA 'Roots\engines\llama-quest-b11960-source'),
    [string]$Build=(Join-Path $env:LOCALAPPDATA 'Roots\engines\llama-quest-b11960-build'),
    [switch]$Cpu,
    [ValidateRange(1,32)][int]$Jobs=4
)
$ErrorActionPreference='Stop'
if(!(Test-Path $Source)){
    New-Item -ItemType Directory -Force (Split-Path $Source -Parent)|Out-Null
    git clone --depth 1 --branch b11960 https://github.com/ggml-org/llama.cpp.git $Source
    if($LASTEXITCODE -ne 0){throw 'Pinned llama.cpp clone failed.'}
}
& (Join-Path $PSScriptRoot 'Apply-PoeticQuest.ps1') -Source $Source
& (Join-Path $PSScriptRoot 'Apply-PoeticKvPages.ps1') -Source $Source
& (Join-Path $PSScriptRoot 'Apply-PoeticGpuPages.ps1') -Source $Source
& (Join-Path $PSScriptRoot 'Apply-PoeticAppend.ps1') -Source $Source
$cuda=if($Cpu){'OFF'}else{'ON'}
cmake -S $Source -B $Build -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_NUMBER=11960 -DGGML_NATIVE=OFF "-DGGML_CUDA=$cuda" -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON
if($LASTEXITCODE -ne 0){throw 'Quest engine configuration failed.'}
cmake --build $Build --config Release --target llama-server --parallel $Jobs
if($LASTEXITCODE -ne 0){throw 'Quest engine build failed.'}
$exe=Get-ChildItem -Path (Join-Path $Build 'bin') -Filter 'llama-server.exe' -Recurse|Select-Object -First 1
if(!$exe){throw 'Build finished without finding llama-server.exe.'}
& $exe.FullName --version
if($LASTEXITCODE -ne 0){throw 'Quest engine version check failed.'}
Write-Host "Select this engine in Poetic Lotus: $($exe.FullName)"
