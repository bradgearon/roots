# Copyright (c) 2026 We Develop Software LLC. All rights reserved.
# Pinned Windows x64 cuDNN runtime for ORT 1.27.0 CUDA 13.
# No global installation, PATH edits or CUDA toolkit upgrades.
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
$version='9.21.1.3'
$sha='a511373690548296fb75897a259f58a44f2419c89e848e5c46030ee0bd369bf4'
$uri="https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64/cudnn-windows-x86_64-$($version)_cuda13-archive.zip"
$base=Join-Path $env:LOCALAPPDATA 'Roots\voice-reading-runtime'
$dest=Join-Path $base "cudnn-$version-cuda13-win-x64"
$required=@('cudnn64_9.dll','cudnn_graph64_9.dll','cudnn_ops64_9.dll','cudnn_adv64_9.dll',
    'cudnn_heuristic64_9.dll','cudnn_engines_precompiled64_9.dll','cudnn_engines_runtime_compiled64_9.dll')
function Confirm-CudnnBin([string]$dir){
    foreach($name in $required){
        if(-not(Test-Path -LiteralPath (Join-Path $dir $name) -PathType Leaf)){
            throw "Incomplete cuDNN 9 runtime: missing $name in $dir"
        }
    }
}
if(-not [string]::IsNullOrWhiteSpace($env:ROOTS_VOICE_READING_CUDNN_BIN)){
    if(-not [IO.Path]::IsPathRooted($env:ROOTS_VOICE_READING_CUDNN_BIN)){throw 'ROOTS_VOICE_READING_CUDNN_BIN must be an absolute directory.'}
    Confirm-CudnnBin $env:ROOTS_VOICE_READING_CUDNN_BIN
    Write-Host 'Roots neural reading: using explicit existing cuDNN runtime.'
    return
}
$mutex=[System.Threading.Mutex]::new($false,'Local\Roots.VoiceReading.Runtime.v1')
$held=$false
try{
    try{$held=$mutex.WaitOne([TimeSpan]::FromMinutes(20))}
    catch [System.Threading.AbandonedMutexException]{$held=$true}
    if(-not $held){throw 'Another Roots voice runtime setup is still running.'}
    if(Test-Path -LiteralPath $dest){
        $marker=Join-Path $dest '.roots-archive-sha256'
        if(-not(Test-Path -LiteralPath $marker -PathType Leaf) -or (Get-Content -LiteralPath $marker -Raw).Trim() -ne $sha){
            throw "Unverified cuDNN runtime at $dest; not replacing it."
        }
        Confirm-CudnnBin (Join-Path $dest 'bin')
        return
    }
    [void](New-Item -ItemType Directory -Force -Path $base)
    $id=[Guid]::NewGuid().ToString('N')
    $archive=Join-Path $base "$id.zip"
    $extract=Join-Path $base "$id-extract"
    $stage=Join-Path $base "$id-stage"
    try{
        Write-Host "Roots neural reading: downloading NVIDIA cuDNN $version for CUDA 13 (394.6 MB)."
        Invoke-WebRequest -UseBasicParsing -Uri $uri -OutFile $archive -TimeoutSec 1800
        if((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $sha){throw 'cuDNN archive SHA256 mismatch.'}
        # NVIDIA ZIP layouts vary (bin or bin\x64). Find the x64 DLL family.
        [void](New-Item -ItemType Directory -Path $extract)
        & tar.exe -xf $archive -C $extract
        if($LASTEXITCODE -ne 0){throw 'cuDNN archive extraction failed.'}
        $dll=@(Get-ChildItem -LiteralPath $extract -Recurse -File -Filter 'cudnn64_9.dll' |
            Where-Object {$_.FullName -notmatch '[\\/](arm64|aarch64)[\\/]'})
        if($dll.Count -ne 1){throw "Expected one x64 cuDNN DLL directory, found $($dll.Count)."}
        Confirm-CudnnBin $dll[0].Directory.FullName
        [void](New-Item -ItemType Directory -Path $stage)
        # Preserve the complete DLL family, including dynamically loaded sublibraries.
        $bin=Join-Path $stage 'bin'
        [void](New-Item -ItemType Directory -Path $bin)
        Get-ChildItem -LiteralPath $dll[0].Directory.FullName -File -Filter '*.dll' |
            Copy-Item -Destination $bin
        $licenses=@(Get-ChildItem -LiteralPath $extract -Recurse -File |
            Where-Object {$_.Name -match '^(LICENSE|EULA)(\..*)?$'})
        if($licenses.Count -eq 0){throw 'NVIDIA archive license not found.'}
        $licenseDir=Join-Path $stage 'licenses'
        [void](New-Item -ItemType Directory -Path $licenseDir)
        $n=0
        foreach($license in $licenses){$n++;Copy-Item -LiteralPath $license.FullName -Destination (Join-Path $licenseDir "$n-$($license.Name)")}
        Confirm-CudnnBin $bin
        Set-Content -LiteralPath (Join-Path $stage '.roots-archive-sha256') -Value $sha -Encoding Ascii
        Move-Item -LiteralPath $stage -Destination $dest
        Write-Host "Roots neural reading: pinned cuDNN runtime ready at $dest."
    }finally{
        if(Test-Path -LiteralPath $archive){Remove-Item -LiteralPath $archive -Force}
        foreach($tmp in @($extract,$stage)){if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp -Recurse -Force}}
    }
}finally{
    if($held){$mutex.ReleaseMutex()}
    $mutex.Dispose()
}
