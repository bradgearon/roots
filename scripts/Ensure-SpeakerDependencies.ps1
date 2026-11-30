# Copyright (c) 2026 We Develop Software LLC. All rights reserved.
# Shared by the explicit speaker build and on-demand voice discovery setup.
# No PATH edits, global installs or model upgrades.
# Same default and override policy as SpeechSetup.SpeakerBackend.
function Get-RootsSpeakerBackend {
    $backend=$env:ROOTS_SPEAKER_BACKEND
    $index=$env:ROOTS_DIAR_GPU
    if([string]::IsNullOrWhiteSpace($index)){$index=$null}else{$index=$index.Trim()}
    if([string]::IsNullOrWhiteSpace($backend)){$backend=if($index -eq '-1'){'cpu'}else{'cuda'}}
    $backend=$backend.Trim().ToLowerInvariant()
    if($null -eq $index){$index=if($backend -eq 'cpu'){'-1'}else{'0'}}
    $gpu=0
    if($backend -notin @('cpu','cuda') -or -not [int]::TryParse($index,[ref]$gpu) -or
       ($backend -eq 'cpu' -and $gpu -ne -1) -or ($backend -eq 'cuda' -and $gpu -lt 0)){
        throw 'Invalid optional speaker backend override. The default is CUDA device 0.'
    }
    return $backend
}
function Initialize-RootsSpeakerDependencies([switch]$ModelsOnly,[switch]$SdkOnly) {
    $ErrorActionPreference='Stop'
    $ProgressPreference='SilentlyContinue'
    $base=Join-Path $env:LOCALAPPDATA 'Roots\speaker-runtime'
    $models=Join-Path $env:LOCALAPPDATA 'Roots\models\speaker-v1'
    [void](New-Item -ItemType Directory -Force -Path $base,$models)
    function Get-VerifiedFile([string]$uri,[string]$sha,[string]$destination){
        if(Test-Path -LiteralPath $destination -PathType Leaf){
            if((Get-FileHash -Algorithm SHA256 -LiteralPath $destination).Hash -ne $sha){throw "Pinned dependency differs: $destination. Not replacing it."}
            return
        }
        $temp="$destination.$([Guid]::NewGuid().ToString('N')).tmp"
        try{
            Write-Host "Roots speaker: downloading $(Split-Path -Leaf $destination)"
            Invoke-WebRequest -UseBasicParsing -Uri $uri -OutFile $temp -TimeoutSec 1800
            if((Get-FileHash -Algorithm SHA256 -LiteralPath $temp).Hash -ne $sha){throw "SHA256 mismatch for $uri"}
            Move-Item -LiteralPath $temp -Destination $destination
        }finally{if(Test-Path -LiteralPath $temp){Remove-Item -LiteralPath $temp -Force}}
    }
    function Get-Sdk([string]$name,[string]$uri,[string]$sha,[string]$extension){
        $dest=Join-Path $base $name
        $marker=Join-Path $dest '.roots-archive-sha256'
        if(Test-Path -LiteralPath $dest){
            if(-not(Test-Path -LiteralPath $marker -PathType Leaf) -or (Get-Content -LiteralPath $marker -Raw).Trim() -ne $sha){
                throw "Unverified or incomplete SDK at $dest; not overwriting it."
            }
            return $dest
        }
        $archive=Join-Path $base ($name+$extension)
        Get-VerifiedFile $uri $sha $archive
        $stage=Join-Path $base ([Guid]::NewGuid().ToString('N'))
        try{
            [void](New-Item -ItemType Directory -Path $stage)
            if($extension -eq '.zip'){Expand-Archive -LiteralPath $archive -DestinationPath $stage}
            else{
                & tar.exe -xjf $archive -C $stage
                if($LASTEXITCODE -ne 0){throw "SDK extraction failed: $archive"}
            }
            Set-Content -LiteralPath (Join-Path $stage '.roots-archive-sha256') -Value $sha -Encoding Ascii
            Move-Item -LiteralPath $stage -Destination $dest
        }finally{if(Test-Path -LiteralPath $stage){Remove-Item -LiteralPath $stage -Recurse -Force}}
        return $dest
    }
    function Find-One([string]$root,[string]$name){
        $files=@(Get-ChildItem -LiteralPath $root -Recurse -File -Filter $name)
        if($files.Count -ne 1){throw "Expected exactly one $name in $root; found $($files.Count)."}
        return $files[0]
    }
    if(-not $ModelsOnly){
        # Same exact NeMo version, CUDA backend by default. The official
        # v0.3.0 Windows x64 CUDA package uses CUDA 13.0. Keep its DLLs
        # isolated from Inworld and all other engines.
        $backend=Get-RootsSpeakerBackend
        if($backend -eq 'cuda'){
            $assetName='nemo-speech-0.3.0-windows-x86_64-cuda.zip'
            $pin=Join-Path $base 'nemo-speech-0.3.0-win-x64-cuda.sha256'
            if(Test-Path -LiteralPath $pin -PathType Leaf){
                $digest=(Get-Content -LiteralPath $pin -Raw).Trim()
            }else{
                # Resolve the publisher's digest for the exact release once,
                # never select latest or overwrite an existing pinned digest.
                $release=Invoke-RestMethod -Uri 'https://api.github.com/repos/NVIDIA/NeMo-Speech.cpp/releases/tags/v0.3.0' -Headers @{'User-Agent'='Roots-native-speaker'}
                if($release.tag_name -ne 'v0.3.0'){throw 'Unexpected NeMo release.'}
                $assets=@($release.assets | Where-Object {$_.name -eq $assetName})
                if($assets.Count -ne 1){throw "Missing exact NeMo CUDA package: $assetName"}
                $publisherDigest=[string]$assets[0].digest
                if($publisherDigest -notmatch '^sha256:[a-fA-F0-9]{64}$'){throw 'Missing publisher SHA256 for pinned NeMo CUDA package.'}
                $digest=$publisherDigest.Substring(7)
                Set-Content -LiteralPath $pin -Value $digest -Encoding Ascii
            }
            if($digest -notmatch '^[a-fA-F0-9]{64}$'){throw 'Invalid cached NeMo CUDA package digest.'}
            $nemo=Get-Sdk 'nemo-speech-0.3.0-win-x64-cuda' "https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.3.0/$assetName" $digest '.zip'
        }else{
            $nemo=Get-Sdk 'nemo-speech-0.3.0-win-x64-cpu' 'https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.3.0/nemo-speech-0.3.0-windows-x86_64-cpu.zip' '4ed9740e361e4653f56c3dce7d1e81883a1c8b831c1bd7d01567fff1130b5b05' '.zip'
        }
        $sherpa=Get-Sdk 'sherpa-onnx-2.0.3-win-x64-md-release-no-tts' 'https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/sherpa-onnx-v2.0.3-win-x64-shared-MD-Release-no-tts-lib.tar.bz2' 'ebf6e870716c0a733b73048acff8efdd7d45febad8c7f06723e028194f09f045' '.tar.bz2'
        $nemoConfig=Find-One $nemo 'NeMoSpeechConfig.cmake'
        # The Windows no-TTS library package is a binary distribution.
        # It need not contain c-api.h. Fetch the self-contained public header
        # from the exact v2.0.3 source commit, not master or another release.
        # Keep it outside the extracted archive so cached SDKs need no changes.
        $sherpaInclude=Join-Path $base 'sherpa-onnx-2.0.3-include'
        $headerDir=Join-Path $sherpaInclude 'sherpa-onnx\c-api'
        [void](New-Item -ItemType Directory -Force -Path $headerDir)
        $headerPath=Join-Path $headerDir 'c-api.h'
        Get-VerifiedFile 'https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/38016c6e0622e90bf417c35e8b47e0eb805af417/sherpa-onnx/c-api/c-api.h' '1f738de63a206328253ff471edda96b011fa1bd6f2a028f82967a7761abc2edd' $headerPath
        $import=Find-One $sherpa 'sherpa-onnx-c-api.lib'
        $null=Find-One $nemo 'nemo_speech_asr_c.dll'
        $null=Find-One $sherpa 'sherpa-onnx-c-api.dll'
        $null=Find-One $sherpa 'onnxruntime.dll'
        $dlls=@(Get-ChildItem -LiteralPath $nemo,$sherpa -Recurse -File -Filter '*.dll')
        foreach($group in ($dlls | Group-Object Name)){
            if($group.Count -gt 1 -and @($group.Group | Get-FileHash -Algorithm SHA256 | Select-Object -ExpandProperty Hash -Unique).Count -gt 1){
                throw "Conflicting SDK DLL: $($group.Name)."
            }
        }
        $env:ROOTS_NEMO_CMAKE_DIR=$nemoConfig.Directory.FullName
        $env:ROOTS_SHERPA_INCLUDE=$sherpaInclude
        $env:ROOTS_SHERPA_LIBRARY=$import.FullName
        $env:ROOTS_SPEAKER_DLL_DIRS=(@($dlls | ForEach-Object {$_.Directory.FullName} | Sort-Object -Unique) -join ';')
    }
    # Official NeMo v0.3.0 model index: pinned Hugging Face revision and digest.
    $diar=Join-Path $models 'Nemotron-3-Diarization.q8_0.gguf'
    $cam=Join-Path $models '3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx'
    if(-not $SdkOnly){
        # Respect explicit local model overrides. Their digest is validated
        # independently by the managed worker; never replace those files.
        if(-not $env:ROOTS_DIAR_MODEL){
            Get-VerifiedFile 'https://huggingface.co/nvidia/Nemotron-3-Diarization/resolve/f667ed73aee57d40cc39428eb768b4fd87a0a29e/Nemotron-3-Diarization.q8_0.gguf' '08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1' $diar
        }
        if(-not $env:ROOTS_CAM_MODEL){
            Get-VerifiedFile 'https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx' '53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b' $cam
        }
        Write-Host 'Roots speaker: pinned model files ready.'
    }
}
