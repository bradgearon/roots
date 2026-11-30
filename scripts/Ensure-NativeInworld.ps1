# Copyright (c) 2026 We Develop Software LLC. All rights reserved.
# Pinned native inference only. No Python, global installs, or PATH edits.
function Initialize-RootsNativeInworld {
    $ErrorActionPreference='Stop'
    $ProgressPreference='SilentlyContinue'
    $version='v0.9.6'
    $revision='488f02f87199e3f24ad195b5b2d4b44705aca545'
    $backend=$env:ROOTS_INWORLD_DEVICE
    if(-not $backend){$backend='cuda'}
    if($backend -notin @('cpu','cuda','vulkan')){throw 'ROOTS_INWORLD_DEVICE must be cpu, cuda or vulkan.'}
    $flavor=if($backend -eq 'cuda'){'cuda13.3'}else{$backend}
    $base=Join-Path $env:LOCALAPPDATA 'Roots\inworld-native'
    $modelDir=Join-Path $env:LOCALAPPDATA 'Roots\models\inworld-realtime-v1'
    $sdk=Join-Path $base "audio.cpp-$version-$flavor"
    [void](New-Item -ItemType Directory -Force -Path $base,$modelDir)
    function Get-PinnedFile([string]$url,[string]$digest,[string]$file){
        if($digest -notmatch '^[a-fA-F0-9]{64}$'){throw "No verified SHA256 available for $url"}
        if(Test-Path -LiteralPath $file -PathType Leaf){
            if((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $digest){throw "Pinned file differs: $file. Not replacing it."}
            return
        }
        $tmp="$file.$([Guid]::NewGuid().ToString('N')).tmp"
        try{
            Write-Host "Roots Inworld: downloading $(Split-Path -Leaf $file)"
            Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $tmp -TimeoutSec 1800
            if((Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash -ne $digest){throw "SHA256 mismatch for $url"}
            Move-Item -LiteralPath $tmp -Destination $file
        }finally{if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp -Force}}
    }
    # First installation resolves publisher-provided digests for the exact
    # release/revision. Persist those digests; later builds never select latest.
    $lock=Join-Path $base "lock-$version-$flavor.json"
    $libName="audio-$version-lib-windows-x64-$flavor.zip"
    $cudaName="audio-$version-cudart-windows-x64-$flavor.zip"
    $modelName='voice-isolator-realtime-f32.gguf'
    if(Test-Path -LiteralPath $lock -PathType Leaf){
        $pins=Get-Content -LiteralPath $lock -Raw | ConvertFrom-Json
        if($pins.version -ne $version -or $pins.flavor -ne $flavor -or $pins.revision -ne $revision){throw 'Inworld native lock differs; not overwriting.'}
    }else{
        $release=Invoke-RestMethod -Uri "https://api.github.com/repos/0xShug0/audio.cpp/releases/tags/$version" -Headers @{'User-Agent'='Roots-native-Inworld'}
        if($release.tag_name -ne $version){throw 'Unexpected audio.cpp release.'}
        function AssetHash([string]$name){
            # PowerShell's automatic $Matches variable is case-insensitive and
            # regex operators can overwrite it. Keep asset selection separate.
            $assets=@($release.assets | Where-Object {$_.name -eq $name})
            if($assets.Count -ne 1){throw "Expected one audio.cpp release asset named $name; found $($assets.Count)."}
            $digest=[string]$assets[0].digest
            if($digest -notmatch '^sha256:[a-fA-F0-9]{64}
        }
        $modelInfo=Invoke-RestMethod -Uri "https://huggingface.co/api/models/Etherll/voice-isolator-GGUF/revision/${revision}?blobs=true"
        # Parenthesize the revision variable when followed by a query string.
        if($modelInfo.sha -ne $revision){throw 'Unexpected Inworld model revision.'}
        $entry=@($modelInfo.siblings | Where-Object {$_.rfilename -eq $modelName})
        if($entry.Count -ne 1 -or $entry[0].lfs.sha256 -notmatch '^[a-fA-F0-9]{64}$'){throw 'Cannot verify pinned Inworld GGUF SHA256.'}
        $pins=[ordered]@{version=$version;flavor=$flavor;revision=$revision;lib=(AssetHash $libName);cuda='';model=$entry[0].lfs.sha256}
        if($backend -eq 'cuda'){$pins.cuda=AssetHash $cudaName}
        $pins | ConvertTo-Json | Set-Content -LiteralPath $lock -Encoding Ascii
    }
    $releaseBase="https://github.com/0xShug0/audio.cpp/releases/download/$version"
    $marker=Join-Path $sdk '.roots-package-lock.json'
    if(Test-Path -LiteralPath $sdk){
        if(-not(Test-Path -LiteralPath $marker -PathType Leaf)){throw "Unverified native Inworld SDK: $sdk"}
        $installed=Get-Content -LiteralPath $marker -Raw | ConvertFrom-Json
        if($installed.lib -ne $pins.lib -or $installed.cuda -ne $pins.cuda){throw 'Inworld SDK lock mismatch; not replacing it.'}
    }else{
        $libZip=Join-Path $base $libName
        Get-PinnedFile "$releaseBase/$libName" $pins.lib $libZip
        $stage=Join-Path $base ([Guid]::NewGuid().ToString('N'))
        try{
            Expand-Archive -LiteralPath $libZip -DestinationPath $stage
            if($backend -eq 'cuda'){
                $cudaZip=Join-Path $base $cudaName
                Get-PinnedFile "$releaseBase/$cudaName" $pins.cuda $cudaZip
                $cudaStage=Join-Path $stage '_cuda'
                Expand-Archive -LiteralPath $cudaZip -DestinationPath $cudaStage
                Get-ChildItem -LiteralPath $cudaStage -Recurse -File -Filter '*.dll' | ForEach-Object {
                    $dest=Join-Path (Join-Path $stage 'libs') $_.Name
                    if(Test-Path -LiteralPath $dest){
                        if((Get-FileHash -LiteralPath $dest).Hash -ne (Get-FileHash -LiteralPath $_.FullName).Hash){throw "Conflicting audio.cpp runtime DLL: $dest"}
                    }else{Copy-Item -LiteralPath $_.FullName -Destination $dest}
                }
                Remove-Item -LiteralPath $cudaStage -Recurse -Force
            }
            Copy-Item -LiteralPath $lock -Destination (Join-Path $stage '.roots-package-lock.json')
            Move-Item -LiteralPath $stage -Destination $sdk
        }finally{if(Test-Path -LiteralPath $stage){Remove-Item -LiteralPath $stage -Recurse -Force}}
    }
    foreach($name in @('include\audiocpp.h','libs\audiocpp.dll','libs\audiocpp.lib')){
        if(-not(Test-Path -LiteralPath (Join-Path $sdk $name) -PathType Leaf)){throw "Missing pinned Inworld SDK file: $name"}
    }
    $model=Join-Path $modelDir $modelName
    Get-PinnedFile "https://huggingface.co/Etherll/voice-isolator-GGUF/resolve/$revision/$modelName" $pins.model $model
    $env:ROOTS_INWORLD_SDK_ROOT=$sdk
    $env:ROOTS_INWORLD_DEVICE=$backend
    Write-Host "Roots Inworld: native audio.cpp $version ($flavor), realtime GGUF ready."
}
){throw "Cannot verify exact audio.cpp release asset $name: missing SHA256 digest."}
            return $digest.Substring(7)
        }
        $modelInfo=Invoke-RestMethod -Uri "https://huggingface.co/api/models/Etherll/voice-isolator-GGUF/revision/${revision}?blobs=true"
        # Parenthesize the revision variable when followed by a query string.
        if($modelInfo.sha -ne $revision){throw 'Unexpected Inworld model revision.'}
        $entry=@($modelInfo.siblings | Where-Object {$_.rfilename -eq $modelName})
        if($entry.Count -ne 1 -or $entry[0].lfs.sha256 -notmatch '^[a-fA-F0-9]{64}$'){throw 'Cannot verify pinned Inworld GGUF SHA256.'}
        $pins=[ordered]@{version=$version;flavor=$flavor;revision=$revision;lib=(AssetHash $libName);cuda='';model=$entry[0].lfs.sha256}
        if($backend -eq 'cuda'){$pins.cuda=AssetHash $cudaName}
        $pins | ConvertTo-Json | Set-Content -LiteralPath $lock -Encoding Ascii
    }
    $releaseBase="https://github.com/0xShug0/audio.cpp/releases/download/$version"
    $marker=Join-Path $sdk '.roots-package-lock.json'
    if(Test-Path -LiteralPath $sdk){
        if(-not(Test-Path -LiteralPath $marker -PathType Leaf)){throw "Unverified native Inworld SDK: $sdk"}
        $installed=Get-Content -LiteralPath $marker -Raw | ConvertFrom-Json
        if($installed.lib -ne $pins.lib -or $installed.cuda -ne $pins.cuda){throw 'Inworld SDK lock mismatch; not replacing it.'}
    }else{
        $libZip=Join-Path $base $libName
        Get-PinnedFile "$releaseBase/$libName" $pins.lib $libZip
        $stage=Join-Path $base ([Guid]::NewGuid().ToString('N'))
        try{
            Expand-Archive -LiteralPath $libZip -DestinationPath $stage
            if($backend -eq 'cuda'){
                $cudaZip=Join-Path $base $cudaName
                Get-PinnedFile "$releaseBase/$cudaName" $pins.cuda $cudaZip
                $cudaStage=Join-Path $stage '_cuda'
                Expand-Archive -LiteralPath $cudaZip -DestinationPath $cudaStage
                Get-ChildItem -LiteralPath $cudaStage -Recurse -File -Filter '*.dll' | ForEach-Object {
                    $dest=Join-Path (Join-Path $stage 'libs') $_.Name
                    if(Test-Path -LiteralPath $dest){
                        if((Get-FileHash -LiteralPath $dest).Hash -ne (Get-FileHash -LiteralPath $_.FullName).Hash){throw "Conflicting audio.cpp runtime DLL: $dest"}
                    }else{Copy-Item -LiteralPath $_.FullName -Destination $dest}
                }
                Remove-Item -LiteralPath $cudaStage -Recurse -Force
            }
            Copy-Item -LiteralPath $lock -Destination (Join-Path $stage '.roots-package-lock.json')
            Move-Item -LiteralPath $stage -Destination $sdk
        }finally{if(Test-Path -LiteralPath $stage){Remove-Item -LiteralPath $stage -Recurse -Force}}
    }
    foreach($name in @('include\audiocpp.h','libs\audiocpp.dll','libs\audiocpp.lib')){
        if(-not(Test-Path -LiteralPath (Join-Path $sdk $name) -PathType Leaf)){throw "Missing pinned Inworld SDK file: $name"}
    }
    $model=Join-Path $modelDir $modelName
    Get-PinnedFile "https://huggingface.co/Etherll/voice-isolator-GGUF/resolve/$revision/$modelName" $pins.model $model
    $env:ROOTS_INWORLD_SDK_ROOT=$sdk
    $env:ROOTS_INWORLD_DEVICE=$backend
    Write-Host "Roots Inworld: native audio.cpp $version ($flavor), realtime GGUF ready."
}
