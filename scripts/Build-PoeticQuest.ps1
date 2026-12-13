param(
    [string]$Source=(Join-Path $env:LOCALAPPDATA 'Roots\engines\llama-quest-b11960-source'),
    [string]$Build=(Join-Path $env:LOCALAPPDATA 'Roots\engines\llama-quest-b11960-build'),
    [switch]$Cpu,
    [ValidateSet('Cuda','Vulkan','Cpu')][string]$Backend='Vulkan',
    [switch]$NoDirectStorage,
    [switch]$PatchOnly,
    [switch]$ShadersOnly,
    [switch]$ResidencyCheck,
    [switch]$UpstreamVulkanShaders,
    [string]$ShaderBuild,
    [string]$ShaderCacheRoot,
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
& (Join-Path $PSScriptRoot 'Apply-LlamaInferenceStream.ps1') -SourceDir $Source
& (Join-Path $PSScriptRoot 'Apply-LlamaVulkanShaderCache.ps1') -SourceDir $Source
if($PatchOnly){return}
if($ShadersOnly -and ($Backend -ne 'Vulkan' -or $UpstreamVulkanShaders)){throw 'ShadersOnly requires the separate Vulkan shader project.'}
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
# Keep Vulkan shader compilation in a separate CMake project. Even
# its C++ byte-array objects are compiled there, not in llama-server.
$shaderDir=''
$shaderCompilerArgs=@()
if($Backend -eq 'Vulkan' -and !$UpstreamVulkanShaders -and $env:OS -eq 'Windows_NT'){
    $shaderProject=Join-Path (Split-Path $PSScriptRoot -Parent) 'native/vulkan-shaders'
    . (Join-Path $PSScriptRoot 'Resolve-VulkanShaderBuild.ps1')
    $shaderPaths=Resolve-VulkanShaderBuild -Project $shaderProject -EngineBuild $Build -ShaderBuild $ShaderBuild -ShaderCacheRoot $ShaderCacheRoot
    $ShaderBuild=$shaderPaths.Build
    $ShaderCacheRoot=$shaderPaths.Cache
    Write-Host "Vulkan shader configure directory: $ShaderBuild"
    Write-Host "Vulkan shared shader cache: $ShaderCacheRoot"
    $shaderArgs=@("-DLLAMA_SOURCE=$Source","-DWDS_SHADER_CACHE_ROOT=$ShaderCacheRoot")
    # Reuse an existing engine's generator, toolset and shader settings.
    if(Test-Path $cache){
        $engineCache=Get-Content $cache -Raw
        foreach($pair in @(@('CMAKE_GENERATOR','-G'),@('CMAKE_GENERATOR_PLATFORM','-A'),@('CMAKE_GENERATOR_TOOLSET','-T'))){
            $m=[regex]::Match($engineCache,'(?m)^'+$pair[0]+':[^=]+=(.+)\r?$')
            if($m.Success -and $m.Groups[1].Value.Trim()){$shaderArgs+=@($pair[1],$m.Groups[1].Value.Trim())}
        }
        foreach($key in @('Vulkan_GLSLC_EXECUTABLE','GGML_VULKAN_SHADER_DEBUG_INFO')){
            $m=[regex]::Match($engineCache,'(?m)^'+$key+':[^=]+=(.+)\r?$')
            if($m.Success -and $m.Groups[1].Value.Trim() -notmatch '-NOTFOUND$'){
                $shaderArgs+=("-D"+$key+"="+$m.Groups[1].Value.Trim())
            }
        }
    }
    cmake -S $shaderProject -B $ShaderBuild @shaderArgs
    if($LASTEXITCODE -ne 0){throw 'Separate Vulkan shader configuration failed.'}
    cmake --build $ShaderBuild --config Release --target roots-vulkan-shaders --parallel $Jobs
    if($LASTEXITCODE -ne 0){throw 'Separate Vulkan shader archive build failed.'}
    $shaderDir=(Get-Content (Join-Path $ShaderBuild 'selected-cache.txt') -Raw).Trim()
    $glslc=(Get-Content (Join-Path $ShaderBuild 'selected-glslc.txt') -Raw).Trim()
    if(!(Test-Path (Join-Path $shaderDir 'complete.txt'))){throw 'Separate shader archive is incomplete.'}
    $shaderCompilerArgs=@("-DVulkan_GLSLC_EXECUTABLE=$glslc")
    Write-Host "Vulkan shader archive: $shaderDir"
    if($ShadersOnly){return}
}elseif($ShadersOnly){
    throw 'The Roots separate shader archive currently supports native Windows Release builds.'
}
cmake -S $Source -B $Build "-DWDS_VULKAN_SHADER_CACHE_DIR=$shaderDir" @shaderCompilerArgs -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_NUMBER=11960 -DGGML_NATIVE=OFF "-DGGML_CUDA=$cuda" "-DGGML_VULKAN=$vulkan" "-DWDS_DIRECTSTORAGE_SDK=$sdk" -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON
if($LASTEXITCODE -ne 0){throw 'Quest engine configuration failed.'}
if($Backend -eq 'Vulkan' -and $env:OS -eq 'Windows_NT'){
    # Explicitly build the backend even when llama-server loads it dynamically.
    cmake --build $Build --config Release --target ggml-vulkan --parallel $Jobs
    if($LASTEXITCODE -ne 0){throw 'Vulkan backend build failed.'}
}
cmake --build $Build --config Release --target llama-server --parallel $Jobs
if($LASTEXITCODE -ne 0){throw 'Quest engine build failed.'}
if($ResidencyCheck){
    if($Backend -ne 'Vulkan' -or $env:OS -ne 'Windows_NT'){throw 'ResidencyCheck requires Windows Vulkan.'}
    cmake --build $Build --config Release --target roots-vulkan-residency-check --parallel $Jobs
    if($LASTEXITCODE -ne 0){throw 'Vulkan residency check build failed.'}
    $check=Join-Path $Build 'bin/Release/roots-vulkan-residency-check.exe'
    if(!(Test-Path $check)){$check=Join-Path $Build 'bin/roots-vulkan-residency-check.exe'}
    if(!(Test-Path $check)){throw 'Residency check executable missing.'}
    $check=(Resolve-Path $check).Path
    Push-Location (Split-Path $check -Parent)
    try{
        # Windows PowerShell 5.1 turns native stderr into error records.
        # Capture streams separately and judge the process by its exit code
        # and capabilities, not routine Vulkan diagnostic stderr.
        $probeDir=Join-Path ([IO.Path]::GetTempPath()) ('roots-vulkan-probe-'+[guid]::NewGuid())
        New-Item -ItemType Directory -Path $probeDir -Force | Out-Null
        try{
            $stdout=Join-Path $probeDir 'stdout.txt'
            $stderr=Join-Path $probeDir 'stderr.txt'
            $probe=Start-Process -FilePath $check -ArgumentList '--pool-capabilities' -WorkingDirectory (Split-Path $check -Parent) -RedirectStandardOutput $stdout -RedirectStandardError $stderr -NoNewWindow -Wait -PassThru
            $probeExit=$probe.ExitCode
            $capabilities=(Get-Content -LiteralPath $stdout -Raw)+[Environment]::NewLine+(Get-Content -LiteralPath $stderr -Raw)
        }finally{Remove-Item -LiteralPath $probeDir -Recurse -Force}
        Write-Host $capabilities
        if($probeExit -ne 0 -or $capabilities -notmatch '\bbackend_v7=1\b' -or
            $capabilities -notmatch '\bgpu_ingress_cache=1\b' -or
            $capabilities -notmatch '\bfast_initial_load=1\b' -or
            $capabilities -notmatch '\bprewarm=1\b'){
            throw 'Built residency executable did not load the required Vulkan pool/cache/prewarm callbacks. See loaded backend path above.'
        }
    }finally{Pop-Location}
}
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
        if($LASTEXITCODE -ne 0 -or (!$help.Contains('wds-vulkan-bar-fast-v3') -or !$help.Contains('wds-vulkan-sector-v4') -or !$help.Contains('wds-vulkan-stream-v5') -or !$help.Contains('wds-vulkan-server-residency-v1') -or !$help.Contains('wds-vulkan-large-request-v1'))){throw 'Built engine did not advertise Vulkan BAR/server residency/large requests.'}
    }
    & $exe.FullName --list-devices
    if($LASTEXITCODE -ne 0){throw 'Vulkan device enumeration failed.'}
}
& $exe.FullName --version
if($LASTEXITCODE -ne 0){throw 'Quest engine version check failed.'}
Write-Host "Select this engine in Poetic Lotus: $($exe.FullName)"
