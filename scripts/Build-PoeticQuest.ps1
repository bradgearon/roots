param(
    [string]$Source=(Join-Path $env:LOCALAPPDATA 'Roots\engines\llama-quest-b11960-source'),
    [string]$Build=(Join-Path $env:LOCALAPPDATA 'Roots\engines\llama-quest-b11960-build'),
    [switch]$Cpu,
    [ValidateSet('Cuda','Vulkan','Cpu')][string]$Backend='Vulkan',
    [switch]$NoDirectStorage,
    [switch]$PatchOnly,
    [ValidateRange(1,32)][int]$Jobs=4
)
$ErrorActionPreference='Stop'
if($Cpu){
    if($PSBoundParameters.ContainsKey('Backend') -and $Backend -ne 'Cpu'){throw 'Use either -Cpu or -Backend Cpu.'}
    $Backend='Cpu'
}
if(!$PSBoundParameters.ContainsKey('Build') -and $Backend -ne 'Cuda'){
    $Build=Join-Path $env:LOCALAPPDATA ('Roots\engines\llama-quest-b11960-'+$Backend.ToLowerInvariant()+'-build')
}
if(!(Test-Path $Source)){
    New-Item -ItemType Directory -Force (Split-Path $Source -Parent)|Out-Null
    git clone --depth 1 --branch b11960 https://github.com/ggml-org/llama.cpp.git $Source
    if($LASTEXITCODE -ne 0){throw 'Pinned llama.cpp clone failed.'}
}
& (Join-Path $PSScriptRoot 'Apply-PoeticQuest.ps1') -Source $Source
& (Join-Path $PSScriptRoot 'Apply-PoeticKvPages.ps1') -Source $Source
& (Join-Path $PSScriptRoot 'Apply-PoeticGpuPages.ps1') -Source $Source
& (Join-Path $PSScriptRoot 'Apply-PoeticAppend.ps1') -Source $Source
# Apply after the Roots K/V and append patches; their ABI is unchanged.
& (Join-Path $PSScriptRoot 'Apply-LlamaDirectStorage.ps1') -SourceDir $Source
& (Join-Path $PSScriptRoot 'Apply-LlamaVulkanBar.ps1') -SourceDir $Source
if($PatchOnly){return}
$cuda=if($Backend -eq 'Cuda'){'ON'}else{'OFF'}
$vulkan=if($Backend -eq 'Vulkan'){'ON'}else{'OFF'}
$dsEnabled=($Backend -eq 'Cuda') -and !$NoDirectStorage -and ($env:OS -eq 'Windows_NT')
# Do not mix backend DLLs in one build tree.
$cache=Join-Path $Build 'CMakeCache.txt'
if(Test-Path $cache){
    $old=Get-Content $cache -Raw
    foreach($key in @('GGML_CUDA','GGML_VULKAN')){
        $expected=if($key -eq 'GGML_CUDA'){$cuda}else{$vulkan}
        $m=[regex]::Match($old,'(?m)^'+$key+':BOOL=(ON|OFF)\r?$')
        if($m.Success -and $m.Groups[1].Value -ne $expected){throw 'Use a different -Build directory for a different GPU backend.'}
    }
}
$sdk=''
if($dsEnabled){
    $sdk=Join-Path (Split-Path $Source -Parent) 'directstorage-sdk-1.3.0'
    if(!(Test-Path "$sdk/native/include/dstorage.h")){
        $temp=Join-Path (Split-Path $Source -Parent) ("directstorage-"+[guid]::NewGuid()+".zip")
        try{
            Invoke-WebRequest -Uri 'https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.directstorage/1.3.0/microsoft.direct3d.directstorage.1.3.0.nupkg' -OutFile $temp
            Expand-Archive $temp $sdk -Force
        }finally{if(Test-Path $temp){Remove-Item $temp -Force}}
    }
    if(!(Test-Path "$sdk/native/include/dstorage.h")){throw 'DirectStorage SDK layout invalid.'}
}
cmake -S $Source -B $Build -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_NUMBER=11960 -DGGML_NATIVE=OFF "-DGGML_CUDA=$cuda" "-DGGML_VULKAN=$vulkan" "-DWDS_DIRECTSTORAGE_SDK=$sdk" -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON
if($LASTEXITCODE -ne 0){throw 'Quest engine configuration failed.'}
cmake --build $Build --config Release --target llama-server --parallel $Jobs
if($LASTEXITCODE -ne 0){throw 'Quest engine build failed.'}
# Multi-config MSVC must select the just-built Release binary, not a
# leftover Debug executable or an arbitrary copy from a recursive scan.
$releaseExe=Join-Path $Build 'bin/Release/llama-server.exe'
$flatExe=Join-Path $Build 'bin/llama-server.exe'
$exe=if(Test-Path $releaseExe){Get-Item $releaseExe}elseif(Test-Path $flatExe){Get-Item $flatExe}else{throw 'Build finished without a Release/flat llama-server.exe.'}
if($dsEnabled){
    foreach($name in @('dstorage.dll','dstoragecore.dll')){
        $dll=Join-Path $sdk "native/bin/x64/$name"
        if(!(Test-Path $dll)){throw "DirectStorage SDK missing $name"}
        Copy-Item $dll $exe.Directory.FullName -Force
    }
    Get-ChildItem $sdk -Recurse -File | Where-Object Name -Match '^(license|notice).*' | ForEach-Object {
        Copy-Item $_.FullName (Join-Path $exe.Directory.FullName ("DirectStorage-"+$_.Name)) -Force
    }
    $help=(& $exe.FullName --help 2>&1 | Out-String)
    if($LASTEXITCODE -ne 0 -or !$help.Contains('wds-directstorage-cuda-v2')){throw 'Built engine did not advertise DirectStorage.'}
}
if($Backend -eq 'Vulkan'){
    if($env:OS -eq 'Windows_NT'){
        $help=(& $exe.FullName --help 2>&1 | Out-String)
        if($LASTEXITCODE -ne 0 -or (!$help.Contains('wds-vulkan-bar-fast-v3') -or !$help.Contains('wds-vulkan-sector-v4'))){throw 'Built engine did not advertise Vulkan BAR.'}
    }
    & $exe.FullName --list-devices
    if($LASTEXITCODE -ne 0){throw 'Vulkan device enumeration failed.'}
}
& $exe.FullName --version
if($LASTEXITCODE -ne 0){throw 'Quest engine version check failed.'}
Write-Host "Select this engine in Poetic Lotus: $($exe.FullName)"
