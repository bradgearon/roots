# Copyright (c) 2026 We Develop Software LLC. All rights reserved.
# Pinned model; never overwrite an altered checkpoint.
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
$dir=Join-Path $env:LOCALAPPDATA 'Roots\models\voice-reading-v1'
$path=Join-Path $dir 'model_fp16.onnx'
$sha='f619ba9f6f4007b9e0c36a8872a443bcfc8169bd54b1c3bfe1e71deff9880b57'
$uri='https://huggingface.co/prithivMLmods/Common-Voice-Gender-Detection-ONNX/resolve/d26451e1fdf1759ac7d2566d4b25304e72b5614a/onnx/model_fp16.onnx'
$mutex=[System.Threading.Mutex]::new($false,'Local\Roots.VoiceReading.Model.v1')
$held=$false
try{
    try{$held=$mutex.WaitOne([TimeSpan]::FromMinutes(20))}
    catch [System.Threading.AbandonedMutexException]{$held=$true}
    if(-not $held){throw 'Voice reading model setup is already running.'}
    if(Test-Path -LiteralPath $path -PathType Leaf){
        if((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $sha){throw "Pinned voice reading model differs: $path. Not replacing it."}
        return
    }
    [void](New-Item -ItemType Directory -Path $dir -Force)
    $temp="$path.$([Guid]::NewGuid().ToString('N')).tmp"
    try{
        Write-Host 'Roots neural reading: downloading pinned FP16 ONNX model (189 MB).'
        Invoke-WebRequest -UseBasicParsing -Uri $uri -OutFile $temp -TimeoutSec 1800
        if((Get-FileHash -LiteralPath $temp -Algorithm SHA256).Hash -ne $sha){throw 'Voice reading SHA256 mismatch.'}
        Move-Item -LiteralPath $temp -Destination $path
    }finally{if(Test-Path -LiteralPath $temp){Remove-Item -LiteralPath $temp -Force}}
}finally{
    if($held){$mutex.ReleaseMutex()}
    $mutex.Dispose()
}
